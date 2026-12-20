# Bonus: do the latent codes help classification and retrieval?

The main study is label-free and says reconstruction error alone cannot show that the codes are useful.
This bonus runs the separate evaluation that claim needs. Labels are used **only** to fit small probes on top
of the frozen encoders from `results/checkpoint_d*.pt`; nothing here changes the main results.

## Data

The supplied CSV is scikit-learn's Digits dataset (the UCI optical recognition set, 1,797 8x8 images). Its
`sample_id` is the original row index, so labels are `load_digits().target[sample_id]`. The script asserts that every
supplied pixel row equals the scikit-learn row before using a label, so the same train / validation / test split
(1,257 / 270 / 270) and the same encoders are used. No new download is needed: the data ships inside scikit-learn.

## Protocol

| Part | Choice |
|---|---|
| Feature sets | trained encoder (d = 2, 8, 16) / random-weight encoder, same architecture, 10 seeds / PCA fitted on train / raw 64 pixels |
| Probes | logistic regression and k-NN on standardised features; C and k chosen on **validation**, test reported once |
| Retrieval | each test image queries the train gallery (Euclidean); precision@5 and @10, relevant = same digit |
| Uncertainty | 95% bootstrap CI over the 270 test images (2,000 resamples); paired bootstrap for autoencoder minus PCA |

## Run (from the repository root)

```bash
pip install -r bonus_classification/requirements.txt     # adds scikit-learn
python bonus_classification/run_probe.py                 # about 20 seconds, writes bonus_classification/results/
```
It needs `results/` from the main run (`python run.py`) first.

## Results (test split)

| Features | d | Recon. test MSE | Logistic acc. | k-NN acc. | P@5 | P@10 |
|---|---:|---:|---:|---:|---:|---:|
| Trained encoder | 2 | 0.0328 | 0.793 | 0.848 | 0.839 | 0.831 |
| PCA | 2 | 0.0525 | 0.593 | 0.619 | 0.561 | 0.563 |
| Random encoder | 2 | n/a | 0.274 | 0.264 | 0.218 | 0.214 |
| Trained encoder | 8 | 0.0128 | 0.919 | 0.941 | 0.921 | 0.902 |
| PCA | 8 | 0.0238 | 0.896 | 0.941 | 0.913 | 0.890 |
| Random encoder | 8 | n/a | 0.680 | 0.748 | 0.668 | 0.625 |
| Trained encoder | 16 | 0.0067 | 0.930 | 0.963 | 0.956 | 0.933 |
| PCA | 16 | 0.0112 | 0.937 | 0.959 | 0.943 | 0.916 |
| Random encoder | 16 | n/a | 0.843 | 0.898 | 0.842 | 0.798 |
| Raw pixels | 64 | n/a | 0.952 | 0.941 | 0.932 | 0.907 |

Majority-class accuracy is 0.085. Random-encoder rows are means over 10 seeds (spread in `probe_results.csv`).

Paired bootstrap, logistic accuracy, autoencoder minus PCA (95% CI):

| d | Difference | 95% CI |
|---|---:|---|
| 2 | +0.200 | [+0.141, +0.256] |
| 8 | +0.022 | [-0.011, +0.056] |
| 16 | -0.007 | [-0.026, +0.015] |

## What this supports

- **Training matters.** At every d the trained encoder is far better than a random-weight encoder with the same
  architecture (d = 8: 0.92 vs 0.68), so the codes learned something about digit identity without ever seeing a label.
- **The advantage is largest when the code is tiny.** At d = 2 the autoencoder beats PCA by 20 points and the gap is
  clearly outside noise (`latent_scatter_d2.png`: several digits form separate clusters). At d = 8 and d = 16 the difference
  from PCA is within the bootstrap interval, so these data do not show an advantage there.
- **Better reconstruction tracked better classification in this run** (accuracy 0.79, 0.92, 0.93 as MSE fell), but with
  the d = 8 to 16 gain small (0.92 to 0.93) and inside the noise of 270 test images. Reconstruction quality is not a guarantee of
  usefulness: PCA reconstructs worse than the autoencoder at d = 16 yet classifies as well.
- **Raw pixels remain a strong baseline** (0.952 logistic). The 16-value code with k-NN (0.963) is nominally higher than
  raw-pixel k-NN (0.941), but no interval was computed for that gap, so I do not claim it.

## Limits

The images are tiny and easy, test has only 270 images (a one-image change moves accuracy by 0.4 points), the
encoders were trained on the same 1,257 train images the probes use, and only two probe types were tried. This
is a check on one frozen setup, not a general claim about autoencoder representations.

Files in `results/`: `probe_results.csv`, `summary.json`, `accuracy_by_features.png`, `latent_scatter_d2.png`,
`confusion_matrices.png`.
