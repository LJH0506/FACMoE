
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from model import MODEL


class SubjectOne(Dataset):
    def __init__(self, root):
        self.root = root
        with (root / "dataLabels.csv").open(newline="") as f:
            self.rows = [r for r in csv.DictReader(f) if int(r["subject"]) == 1]
        if len(self.rows) != 576 or len({r["relativeFilePath"] for r in self.rows}) != 576:
            raise ValueError("Expected 576 distinct S1 trials in dataLabels.csv")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with (self.root / row["relativeFilePath"]).open("rb") as f:
            trial = pickle.load(f)
        x, label = trial[0], int(trial[1])
        if x.shape != (22, 1000, 10) or label != int(row["label"]):
            raise ValueError("Unexpected shape or label in " + row["relativeFilePath"])
        return torch.as_tensor(x, dtype=torch.float32), label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(""))
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("s1.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reference", type=Path, help="Original test_predictions.npz for trial-by-trial verification")
    args = parser.parse_args()

    torch.manual_seed(42)
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = True
    model = MODEL()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"), strict=True)
    model.to(args.device).eval()
    dataset = SubjectOne(args.data_dir)
    actual, predicted = [], []
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=32, shuffle=False):
            scores = model(x.permute(0, 3, 1, 2).to(args.device))
            actual.extend(y.tolist())
            predicted.extend(scores.argmax(dim=1).tolist())

    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (actual, predicted), 1)
    print("S1 | seed 42 | {}/{} correct | {:.2%}".format(cm.trace(), cm.sum(), cm.trace()/cm.sum()))
    print(cm)
    if args.reference:
        with np.load(args.reference) as ref:
            np.testing.assert_array_equal([r["relativeFilePath"] for r in dataset.rows], ref["filenames"])
            np.testing.assert_array_equal(actual, ref["actual"])
            np.testing.assert_array_equal(predicted, ref["predicted"])
        print("All 576 trial filenames, labels and predictions match.")


if __name__ == "__main__":
    main()

