# How small can the representation be?  Autoencoders on 8x8 digits

A fully connected autoencoder (PyTorch, CPU) trained on unlabeled 8x8 handwritten digits.
Three bottleneck sizes (d = 2, 8, 16) are compared under identical conditions.

## Repository layout

```
digits-autoencoder-bottleneck/
|-- run.py                  entry point: runs the whole study in order
|-- autoencoder/            the code
|   |-- config.py           fixed protocol constants (seed, epochs, batch, dims, pilot grid)
|   |-- data.py             CSV loading, verification, scaling to [0, 1]
|   |-- model.py            autoencoder, training loop with best-validation checkpoint, PCA reference
|   |-- protocol.py         one function per stage: pilot, freeze, final runs, test, failures, seeds
|   `-- plots.py            all figures (same grayscale range everywhere)
|-- data/digits_autoencoder.csv   expected dataset location
|-- results/                everything the script writes (see below)
|-- report/report.docx      two-page report
|-- slides/slides.pptx      five-slide presentation
|-- requirements.txt
`-- README.md
```

## Setup and run

```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt                        # CPU is sufficient
python run.py          # defaults: --data data/digits_autoencoder.csv --out results
```

The full pipeline (pilot, 3 final models, test evaluation, 10-seed supplement, figures) takes
about 30 seconds on one CPU core.  Random seed: **42** (final models); seeds 0-8 are used only for the
supplementary robustness check.  The script sets `torch.use_deterministic_algorithms(True)` and one
thread; re-running on the same PyTorch build reproduces the numbers below exactly.  A different
PyTorch version may change results in the last digits.

## Protocol (as implemented)

1. **Data check** - asserts 1,797 rows, 64 pixel columns in order, integer pixels 0-16, no missing
   values, unique IDs, split sizes 1,257 / 270 / 270.  Pixels become `float32 / 16`.
2. **Pilot on train + validation only** - 12 configurations (hidden width {32, 64, 128} x Adam learning
   rate {1e-3, 3e-3, 1e-2, 3e-2}); the one with the lowest mean best-validation MSE across d = 2, 8, 16
   is chosen.  Results: `results/pilot_results.csv`.
3. **Freeze** - the chosen setup is written to `results/frozen_config.json` before the test split is
   evaluated: `64 -> 128 -> d -> 128 -> 64`, ReLU, linear code, sigmoid output, Adam, lr 0.01, MSE,
   30 epochs, batch 64, seed 42.
4. **Final runs** - one model per d, trained from scratch, same shuffle policy (generator re-seeded to 42),
   training and validation MSE recorded every epoch, lowest-validation-loss checkpoint kept
   (earliest epoch on ties).
5. **Test evaluation** - MSE over all test images and pixels; same four test IDs for every model
   (two smallest IDs + two worst d = 2 images), same grayscale range 0-1.
6. **Supplementary (not used for any choice)** - 10 seeds with the frozen setup; PCA and train-mean-image baselines.

## Results (seed 42)

| d | Parameters | Selected epoch | Validation MSE | Test MSE | PCA(d) test MSE |
|---|---:|---:|---:|---:|---:|
| 2 | 17,218 | 30 | 0.03589 | 0.03279 | 0.05250 |
| 8 | 18,760 | 29 | 0.01319 | 0.01281 | 0.02380 |
| 16 | 20,816 | 30 | 0.00694 | 0.00673 | 0.01116 |

Predicting the train-mean image gives test MSE 0.07289.

## Files written to `results/`

| File | Content |
|---|---|
| `curves.png`, `training_curves.csv` | Train / validation loss per epoch, selected epoch marked |
| `test_mse_by_dim.png`, `results.json` | Test MSE by d with parameter counts, seed spread, PCA reference |
| `reconstructions.png` | Same four test IDs, original + d = 2 / 8 / 16 reconstructions with per-image MSE |
| `failure_error_maps.png` | Signed error maps for the two worst d = 2 images, all three models |
| `reconstructions_extra.png` | Eight random test IDs (seed 42), same layout |
| `per_image_mse.png`, `per_image_test_mse.csv` | Per-image error distribution and values |
| `seed_robustness.csv`, `pilot_results.csv`, `frozen_config.json`, `run_log.txt` | Supplementary runs, pilot grid, frozen setup, full console log |
| `checkpoint_d{2,8,16}.pt` | Selected weights |
| `data_samples.png` | Ten training images for the data description |

## Sources and disclosure

PyTorch optimization tutorial and the scikit-learn Digits dataset description were the reference
material.  Code, report and slides were prepared with AI assistance (Claude, Anthropic); disclose
this according to the policy announced at release.
