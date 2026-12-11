# FACMoE



## Contents

- `model.py`: FACMoE training/inference model.
- `s1.pt`: checkpoint for Subject 1 of BCI Competition IV 2a.
- `test_s1.py`: evaluation of that checkpoint on  Subject 1.

## Training and data preprocessing

For the training framework and data preprocessing scripts, please refer to [SCLDGN](https://github.com/hongyizhi/SCLDGN).



## Subject 1 evaluation


```bash
python test_s1.py --data-dir /path/to/2a/cache --weights s1.pt
```



## Acknowledgements

We sincerely thank the authors of [SCLDGN](https://github.com/hongyizhi/SCLDGN) for making their code publicly available. Their implementation provided the basis for our training and data preprocessing pipeline.



