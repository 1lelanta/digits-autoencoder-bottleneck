# Bonus: anomaly detection with reconstruction error

An autoencoder trained on "normal" images should reconstruct them well and unfamiliar images badly, so the per-image
reconstruction MSE can serve as an anomaly score. This bonus tests that idea two ways. Both use the **frozen main
setup** (width 128, Adam lr 0.01, 30 epochs, batch 64, seed 42, lowest-validation checkpoint); nothing is tuned on
anomalies, and the main study is untouched.

## Experiments

**A. Leave-one-digit-out (retrains 30 models).** For each digit c, train on the other nine digits only, pick the
checkpoint on the other nine digits of the validation split, then score the full test split. The anomaly is digit c
(23-30 test images per digit). Labels are used only to say which images are normal and which are the anomaly.
Labels come from scikit-learn's Digits (verified row by row, same as `bonus_classification/`).

**B. Non-digit anomalies (no labels).** The frozen main checkpoints (trained on all digits) score the 270 test digits
(normal) against 270 corrupted copies: uniform noise, pixel-shuffled, inverted, mirrored left-right, 4x4 occluded, blank.

**Metrics.** AUROC and average precision (threshold-free), plus the detection rate at a threshold set on
**validation normal images only** (95th percentile of their errors, aiming for about 5% false alarms). References:
PCA with the same d (reconstruction error) and, for A, distance to the mean normal image. Uncertainty: bootstrap over
test images (500 resamples).

## Run (from the repository root, after `python run.py`)

```bash
pip install -r bonus_anomaly_detection/requirements.txt     # scikit-learn (brings scipy)
python bonus_anomaly_detection/run_anomaly.py               # about 1 minute, writes bonus_anomaly_detection/results/
```

## Results

**A. Macro average over the 10 held-out digits (test)**

| Detector | d | AUROC (95% CI) | Avg. precision | Detected at ~5% false alarms | Actual false-alarm rate |
|---|---:|---|---:|---:|---:|
| Autoencoder | 2 | 0.957 (0.944-0.968) | 0.705 | 0.616 | 0.028 |
| Autoencoder | 8 | 0.950 (0.937-0.961) | 0.750 | 0.757 | 0.058 |
| Autoencoder | 16 | 0.939 (0.924-0.954) | 0.685 | 0.674 | 0.051 |
| PCA | 2 | 0.764 (0.742-0.787) | 0.286 | 0.129 | 0.039 |
| PCA | 8 | 0.877 (0.854-0.899) | 0.475 | 0.329 | 0.029 |
| PCA | 16 | 0.825 (0.798-0.849) | 0.421 | 0.378 | 0.043 |
| Mean-image distance | n/a | 0.630 | 0.189 | n/a | n/a |

Chance AUROC is 0.5; chance average precision is about 0.10 (one digit in ten is the anomaly).
Per-digit values are in `leave_one_digit_out.csv` and `auroc_leave_one_digit_out.png`. At d = 8 the easiest anomaly is
digit 4 (AUROC 0.999) and the hardest is digit 1 (0.805).

**B. AUROC, normal test digits vs corrupted copies (autoencoder d = 2 / 8 / 16; PCA in brackets)**

| Anomaly | d = 2 | d = 8 | d = 16 |
|---|---|---|---|
| uniform noise, pixel-shuffled, inverted | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |
| blank | 1.00 (1.00) | 1.00 (1.00) | 1.00 (0.96) |
| 4x4 occluded | 0.97 (0.89) | 0.96 (0.94) | 0.93 (0.91) |
| mirrored | 0.88 (0.71) | 0.91 (0.84) | 0.92 (0.86) |

## What this supports

- **The idea works, and the autoencoder is a much better detector than PCA of the same size.** Macro AUROC 0.94-0.96
  against 0.76-0.88, with non-overlapping bootstrap intervals, and about double the detection rate at similar false-alarm rates.
- **A bigger code did not make the detector better.** AUROC is flat to slightly lower as d grows (0.957, 0.950, 0.939;
  the intervals overlap), and average precision and detection rate peak at d = 8. A plausible reason is that larger codes
  reconstruct unfamiliar images too well, but I did not test that explanation, and each model has one training seed.
- **Some anomalies are hard.** Held-out 1s (AUROC 0.80 at d = 8) look like strokes the models learned from 4, 7 and 9:
  `anomaly_reconstructions.png` shows d = 8 and d = 16 redrawing a plausible vertical stroke. This is a hypothesis from
  the pictures, not a tested cause. Held-out 4s are easy: they get rebuilt as other digits (often a 9).
- **A threshold set without anomalies kept false alarms near the target (2.8-5.8%), but it still missed 24-38% of held-out
  digits.** Reconstruction error gives a good ranking but a modest detector at a fixed alarm rate.
- **Corruptions are easy, with subtler ones separating the models.** Noise, shuffling, inversion and blank images are
  detected almost perfectly at every d (the decoder never produced an all-black image: MSE 0.057 vs 0.024 for an example
  digit, `non_digit_examples.png`). Mirrored digits are the hardest (0.88-0.92); larger d helps there (0.88 to 0.92) but
  hurts on occlusion (0.97 to 0.93), consistent with bigger codes repairing missing patches more successfully.

## Limits

Each held-out digit has only 23-30 test anomalies, so per-digit AUROCs are noisy; the bootstrap covers test sampling
but not training randomness (one seed per model). The synthetic corruptions are easy by design and say little about
subtle real anomalies. Normal and anomalous classes are all 8x8 digits, a very small, clean domain. "Hardest" and
"easiest" digits in the figures were picked from these results after the fact (descriptive, not a pre-registered test).

Files in `results/`: `leave_one_digit_out.csv`, `non_digit_anomalies.csv`, `summary.json`, `run_log.txt`,
`auroc_leave_one_digit_out.png`, `score_distributions.png`, `anomaly_reconstructions.png`, `non_digit_auroc.png`,
`non_digit_examples.png`.
