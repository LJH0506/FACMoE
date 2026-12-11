
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class LinearWithConstraint(nn.Linear):
    def __init__(self, *args, doWeightNorm=True, max_norm=1., **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(LinearWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(LinearWithConstraint, self).forward(x)


class SincConv(nn.Module):
    def __init__(self, n_filt, filt_dim, fs=250, min_freq=4.0, max_freq=40.0, min_band=1.0):
        super(SincConv, self).__init__()
        if filt_dim % 2 == 0:
            filt_dim += 1

        self.n_filt = n_filt
        self.filt_dim = filt_dim
        self.fs = float(fs)
        self.min_freq = float(min_freq)
        self.max_freq = float(max_freq)
        self.min_band = float(min_band)

        band_edges = np.linspace(self.min_freq, self.max_freq, n_filt + 1, dtype=np.float32)
        low_hz = band_edges[:-1]
        band_hz = np.maximum(np.diff(band_edges) - self.min_band, 1e-3)

        self.low_hz_ = nn.Parameter(torch.from_numpy(low_hz))
        self.band_hz_ = nn.Parameter(torch.log(torch.exp(torch.from_numpy(band_hz)) - 1.0))

        self.register_buffer('hamming_window', torch.from_numpy(np.hamming(filt_dim)).float())
        t_right = torch.linspace(1, filt_dim // 2, steps=filt_dim // 2) / self.fs
        self.register_buffer('t_right', t_right.float())

    def forward(self, x):
        low = torch.clamp(self.low_hz_, self.min_freq, self.max_freq - self.min_band)
        high = torch.clamp(low + self.min_band + F.softplus(self.band_hz_), max=self.max_freq)

        low_pass1 = 2 * low[:, None] / self.fs * self.sinc(low, self.t_right)
        low_pass2 = 2 * high[:, None] / self.fs * self.sinc(high, self.t_right)
        band_pass = low_pass2 - low_pass1
        band_pass = band_pass / (band_pass.abs().amax(dim=1, keepdim=True) + 1e-8)
        filters = band_pass * self.hamming_window[None, :]
        filters = filters.view(self.n_filt, 1, 1, self.filt_dim)

        return F.conv2d(x, filters, padding=(0, self.filt_dim // 2))

    def sinc(self, band_hz, t_right):
        band_hz = band_hz[:, None]
        t_right = t_right[None, :]
        y_right = torch.sin(2 * np.pi * band_hz * t_right) / (2 * np.pi * band_hz * t_right)
        y_left = torch.flip(y_right, dims=[1])
        return torch.cat([y_left, torch.ones(band_hz.size(0), 1, device=band_hz.device), y_right], dim=1)



class TemporalBlock(nn.Module):
    def __init__(self, channels, residual=False):
        super().__init__()
        self.residual = residual
        group = channels // 4
        self.splits = [channels - 3 * group, group, group, group]
        self.MixedConv2d = nn.ModuleList([
            nn.Conv2d(n, n, (1, k), padding=(0, k // 2), groups=n, bias=False)
            for n, k in zip(self.splits, (125, 63, 31, 15))
        ])
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        parts = x.split(self.splits, dim=1)
        filtered = torch.cat([conv(p) for conv, p in zip(self.MixedConv2d, parts)], dim=1)
        filtered = self.bn(filtered)
        return x + filtered if self.residual else filtered


class Expert(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.dropout1 = nn.Dropout(0.5)
        self.hidden = LinearWithConstraint(size, 32, max_norm=0.25)
        self.bn = nn.BatchNorm1d(32)
        self.dropout2 = nn.Dropout(0.25)
        self.out = LinearWithConstraint(32, 4, max_norm=0.25)

    def forward(self, x, return_hidden=False):
        hidden = self.bn(self.hidden(self.dropout1(x)))
        logits = self.out(self.dropout2(hidden))
        return (logits, hidden) if return_hidden else logits


def mix(a, b, weight):
    return torch.logsumexp(torch.stack([
        a + weight.log(), b + (1 - weight).log(),
    ], dim=1), dim=1)


def expert_vote(logits, weights):
    return torch.logsumexp(
        F.log_softmax(logits, dim=-1) + (weights.unsqueeze(-1) + 1e-8).log(), dim=1
    )


class ExpertClassifier(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("prototypes", torch.zeros(8, size))
        self.register_buffer("_fusion_weights", torch.full((3,), float("nan")))
        self.experts = nn.ModuleList([Expert(size) for _ in range(8)])
        self.global_head = Expert(size)
        self.soft_experts = nn.ModuleList([Expert(size) for _ in range(4)])
        self.soft_gate = nn.Linear(size, 4)

    def forward(self, x, domain_ids=None):
        if domain_ids is not None:
            # Select the source expert by the known training-domain ID.
            pairs = [expert(x, return_hidden=True) for expert in self.experts]
            logits = torch.stack([p[0] for p in pairs], dim=1)
            hidden = torch.stack([p[1] for p in pairs], dim=1)
            indices = torch.arange(x.size(0), device=x.device)
            domain_ids = domain_ids.to(device=x.device, dtype=torch.long)
            if domain_ids.shape != (x.size(0),) or ((domain_ids < 0) | (domain_ids >= 8)).any():
                raise ValueError("domain_ids must be [batch] with values from 0 to 7")
            global_logits, global_hidden = self.global_head(x, return_hidden=True)
            soft_pairs = [expert(x, return_hidden=True) for expert in self.soft_experts]
            soft_logits = torch.stack([p[0] for p in soft_pairs], dim=1)
            soft_hidden = torch.stack([p[1] for p in soft_pairs], dim=1)
            gate = F.softmax(self.soft_gate(x), dim=1)
            return {
                "domain_logits": logits[indices, domain_ids],
                "global_logits": global_logits,
                "adaptive_log_probs": expert_vote(soft_logits, gate),
                "domain_hidden": hidden[indices, domain_ids],
                "global_hidden": global_hidden,
                "adaptive_hidden": (gate.unsqueeze(-1) * soft_hidden).sum(dim=1),
            }

        if self.training:
            raise ValueError("Training requires the source domain_ids")
        weights = self._fusion_weights
        if not torch.isfinite(weights).all() or ((weights < 0) | (weights > 1)).any():
            raise RuntimeError("Load a checkpoint containing its inference fusion configuration")
        global_probs = F.log_softmax(self.global_head(x), dim=-1)
        scores = F.normalize(x, dim=1) @ F.normalize(self.prototypes, dim=1).t()
        scores, indices = scores.topk(7, dim=1)
        logits = torch.stack([expert(x) for expert in self.experts], dim=1)
        selected = logits.gather(1, indices.unsqueeze(-1).expand(-1, -1, 4))
        hard = expert_vote(selected, F.softmax(scores / 0.15, dim=1))
        logits = torch.stack([expert(x) for expert in self.soft_experts], dim=1)
        soft = expert_vote(logits, F.softmax(self.soft_gate(x), dim=1))
        return mix(mix(global_probs, soft, weights[0]),
                   mix(global_probs, hard, weights[1]), weights[2])


class MODEL(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature1 = nn.Sequential(TemporalBlock(9))
        self.feature2 = nn.Sequential(SincConv(9, 125), nn.BatchNorm2d(9), TemporalBlock(9))
        self.fusion = nn.Sequential(nn.Conv2d(18, 9, 1, bias=False), nn.BatchNorm2d(9))
        self.feature3 = nn.Sequential(
            nn.Conv2d(9, 128, (1, 2), stride=(1, 2)), nn.BatchNorm2d(128),
            TemporalBlock(128, residual=True),
            nn.Conv2d(128, 256, (1, 2), stride=(1, 2)), nn.BatchNorm2d(256),
            nn.Conv2d(256, 512, (22, 1), groups=256), nn.BatchNorm2d(512),
            nn.ReLU(), nn.AvgPool2d((1, 10)),
        )
        self.fc = ExpertClassifier(512 * 25)

    def features(self, x):
        narrow = self.feature1(x[:, :9])
        broad = self.feature2(x[:, 9:10])
        fused = self.fusion(torch.cat((narrow, broad), dim=1))
        return self.feature3(fused).flatten(1)

    def forward(self, x, domain_ids=None):

        return self.fc(self.features(x), domain_ids)

    @torch.no_grad()
    def update_prototypes(self, loader):

        was_training = self.training
        self.eval()
        device = self.fc.prototypes.device
        sums = torch.zeros_like(self.fc.prototypes)
        counts = torch.zeros(8, 1, device=device)
        try:
            for batch in loader:
                x = batch[0].to(device).permute(0, 3, 1, 2)
                domain_ids = batch[2].to(device=device, dtype=torch.long)
                features = F.normalize(self.features(x), dim=1)
                sums.index_add_(0, domain_ids, features)
                counts.index_add_(0, domain_ids, torch.ones(x.size(0), 1, device=device))
            if (counts == 0).any():
                raise ValueError("Prototype update requires samples from all eight source domains")
            self.fc.prototypes.copy_(F.normalize(sums / counts, dim=1))
        finally:
            self.train(was_training)


def branch_contrastive_loss(global_hidden, expert_hidden, labels, temperature=0.07):

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if global_hidden.ndim != 2 or global_hidden.shape != expert_hidden.shape:
        raise ValueError("branch features must have the same [batch, hidden_dim] shape")
    if labels.ndim != 1 or labels.numel() != global_hidden.size(0) or not labels.numel():
        raise ValueError("labels must have shape [batch] for a non-empty batch")


    if global_hidden.dtype in (torch.float16, torch.bfloat16):
        global_hidden = global_hidden.float()
        expert_hidden = expert_hidden.float()
    features = torch.cat((F.normalize(global_hidden, dim=1),
                          F.normalize(expert_hidden, dim=1)), dim=0)
    labels = labels.to(device=features.device, dtype=torch.long)
    joint_labels = torch.cat((2 * labels, 2 * labels + 1))
    _, inverse, counts = torch.unique(joint_labels, return_inverse=True, return_counts=True)
    valid = counts[inverse] > 1
    if not valid.any():
        return features.sum() * 0.0

    features = features[valid].unsqueeze(1)
    joint_labels = joint_labels[valid].contiguous().view(-1, 1)
    batch_size = features.size(0)
    positives = torch.eq(joint_labels, joint_labels.T).float()
    contrast_features = torch.cat(torch.unbind(features, dim=1), dim=0)
    logits = torch.div(
        torch.matmul(contrast_features, contrast_features.T), temperature
    )
    logits_max, _ = torch.max(logits, dim=1, keepdim=True)
    logits = logits - logits_max.detach()
    logits_mask = torch.scatter(
        torch.ones_like(positives),
        1,
        torch.arange(batch_size, device=features.device).view(-1, 1),
        0,
    )
    positives = positives * logits_mask
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
    mean_log_prob_pos = (positives * log_prob).sum(1) / positives.sum(1)
    loss = -(temperature / temperature) * mean_log_prob_pos
    return loss.view(1, batch_size).mean()


def facmoe_loss(outputs, labels, weights, temperature=0.07):

    if len(weights) != 4:
        raise ValueError("Provide four training-loss coefficients")
    ce_d = F.cross_entropy(outputs["domain_logits"], labels)
    ce_g = F.cross_entropy(outputs["global_logits"], labels)
    nll_a = F.nll_loss(outputs["adaptive_log_probs"], labels)
    gd = branch_contrastive_loss(outputs["global_hidden"], outputs["domain_hidden"], labels, temperature)
    ga = branch_contrastive_loss(outputs["global_hidden"], outputs["adaptive_hidden"], labels, temperature)
    bcl = torch.stack([gd, ga]).mean()
    total = weights[0] * ce_d + weights[1] * ce_g + weights[3] * bcl + weights[2] * nll_a
    return {"total": total, "ce_d": ce_d, "ce_g": ce_g, "nll_a": nll_a,
            "gd": gd, "ga": ga, "bcl": bcl}
