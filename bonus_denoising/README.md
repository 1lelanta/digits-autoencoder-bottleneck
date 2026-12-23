# Denoising Autoencoder: Image Noise Removal

This bonus experiment adds Gaussian-noise removal to the existing handwritten-digit autoencoder project. It is separate from the original experiment and writes no files into `../results/`.

## Method

- Reuse `../data/digits_autoencoder.csv` and its existing `train`, `validation`, and `test` partitions.
- Add zero-mean Gaussian noise with standard deviation `0.15` to normalized pixel values and clip back to `[0, 1]`.
- Train each autoencoder with noisy images as inputs and their corresponding clean images as targets.
- Reuse the existing architecture shape, Adam optimizer, learning rate `0.01`, batch size `64`, 30 epochs, seed `42`, hidden width `128`, and bottleneck sizes `2`, `8`, and `16`.
- Generate a fixed noisy validation split with a dedicated seed. Use its MSE for checkpoint selection; no test image contributes to training or checkpoint selection.
- Generate and evaluate one fixed noisy test split after model selection.

## Run

From the repository root:

```bash
python bonus_denoising/run_denoising.py
```

Optional arguments:

```bash
python bonus_denoising/run_denoising.py --data data/digits_autoencoder.csv --out bonus_denoising/results
```

## Outputs

The script writes to `bonus_denoising/results/`:

- `checkpoint_d2.pt`, `checkpoint_d8.pt`, `checkpoint_d16.pt`
- `evaluation.csv`
- `per_image_test_mse.csv`
- `training_curves.csv`
- `training_curves.png`
- `denoising_examples.png`
- `test_mse_by_dim.png`
- `frozen_config.json`
- `results.json`
- `run_log.txt`

## Findings

For Gaussian noise with `std=0.15`, the fixed noisy test split had MSE `0.0146466643` against the clean test images. The denoising outputs produced test MSE:

| Bottleneck | Selected epoch | Denoised test MSE |
|---:|---:|---:|
| 2 | 28 | 0.0353495777 |
| 8 | 28 | 0.0164827798 |
| 16 | 27 | 0.0119812256 |

The d=16 model improved on the noisy-input baseline and gave the lowest reconstruction MSE. The d=8 model was slightly worse than the baseline by this metric, while d=2 was substantially worse. This run demonstrates that denoising quality improves substantially with larger bottleneck capacity in the tested setup.
