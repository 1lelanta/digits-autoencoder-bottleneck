#!/usr/bin/env python3
"""Train and evaluate denoising autoencoders for d = 2, 8, and 16."""

import copy
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autoencoder.config import BATCH, DIMS, EPOCHS, PIXELS, SEED
from autoencoder.data import load_and_verify, split_arrays
from autoencoder.model import AutoEncoder, n_params, set_seed

HIDDEN = 128
LR = 0.01
NOISE_STD = 0.15


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *args):
        text = " ".join(str(arg) for arg in args)
        print(text)
        self.f.write(text + "\n")
        self.f.flush()


def add_noise(X, std, seed):
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(X.shape, generator=generator)
    return (X + std * noise).clamp(0.0, 1.0)


@torch.no_grad()
def mse(model, noisy, clean):
    model.eval()
    return float(((model(noisy) - clean) ** 2).mean())


def train_one(d, Xtr, Xva, Xva_noisy, seed=SEED):
    set_seed(seed)
    model = AutoEncoder(d, HIDDEN)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    shuffle_rng = torch.Generator().manual_seed(seed)
    train_noise_rng = torch.Generator().manual_seed(seed + 1000)
    Xtr_fixed_noisy = add_noise(Xtr, NOISE_STD, seed + 2000)
    train_curve, val_curve, states = [], [], []

    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(Xtr), generator=shuffle_rng)
        for i in range(0, len(Xtr), BATCH):
            xb = Xtr[order[i:i + BATCH]]
            noise = torch.randn(xb.shape, generator=train_noise_rng)
            xb_noisy = (xb + NOISE_STD * noise).clamp(0.0, 1.0)
            loss = ((model(xb_noisy) - xb) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_curve.append(mse(model, Xtr_fixed_noisy, Xtr))
        val_curve.append(mse(model, Xva_noisy, Xva))
        states.append(copy.deepcopy(model.state_dict()))

    best = int(np.argmin(val_curve))
    best_model = AutoEncoder(d, HIDDEN)
    best_model.load_state_dict(states[best])
    best_model.eval()
    return {
        "d": d,
        "params": n_params(model),
        "train": train_curve,
        "val": val_curve,
        "best_epoch": best + 1,
        "best_val": val_curve[best],
        "model": best_model,
    }


def show(ax, image, cmap="gray", vmin=0.0, vmax=1.0):
    ax.imshow(image.reshape(8, 8), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)


def fig_examples(ids, clean, noisy, reconstructions, out):
    n = len(ids)
    fig, axes = plt.subplots(2 + len(DIMS), n, figsize=(1.55 * n + 0.9, 9.2))
    axes = np.atleast_2d(axes)
    for j, sid in enumerate(ids):
        show(axes[0, j], clean[sid])
        axes[0, j].set_title(f"ID {sid}", fontsize=8.5)
        show(axes[1, j], noisy[sid])
    for i, d in enumerate(DIMS, start=2):
        for j, sid in enumerate(ids):
            show(axes[i, j], reconstructions[d][sid])
            axes[i, j].set_xlabel(
                f"MSE {float(((reconstructions[d][sid] - clean[sid]) ** 2).mean()):.4f}",
                fontsize=8.5,
            )
    for i, name in enumerate(["clean"] + ["noisy"] + [f"d = {d}" for d in DIMS]):
        axes[i, 0].set_ylabel(name, fontsize=10, fontweight="bold")
    fig.suptitle("Denoising examples: clean, noisy, and reconstructed test images", y=1.02, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "denoising_examples.png")
    plt.close(fig)


def fig_curves(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    colors = {2: "#D1495B", 8: "#EDAE49", 16: "#00798C"}
    for ax, d in zip(axes, DIMS):
        run = runs[d]
        epoch = np.arange(1, EPOCHS + 1)
        ax.plot(epoch, run["train"], color=colors[d], lw=2, label="fixed noisy train")
        ax.plot(epoch, run["val"], color=colors[d], lw=2, ls="--", label="fixed noisy validation")
        ax.scatter([run["best_epoch"]], [run["best_val"]], s=60, color="black", zorder=5,
                   label=f"selected: epoch {run['best_epoch']}")
        ax.set_title(f"d = {d}  ({run['params']:,} parameters)")
        ax.set_xlabel("epoch")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("MSE against clean images")
    fig.suptitle("Denoising training and validation loss", y=1.02, fontsize=12)
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def fig_test_mse(noisy_mse, denoised_mse, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(DIMS))
    width = 0.34
    ax.bar(x - width / 2, [noisy_mse] * len(DIMS), width=width, color="#9A9A9A",
           label="noisy input vs clean")
    bars = ax.bar(x + width / 2, [denoised_mse[d] for d in DIMS], width=width,
                  color=["#D1495B", "#EDAE49", "#00798C"], label="denoised output vs clean")
    ax.bar_label(bars, fmt="%.5f", padding=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"d = {d}" for d in DIMS])
    ax.set_ylabel("test MSE")
    ax.set_title("Noisy input baseline and denoising reconstruction MSE")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "test_mse_by_dim.png")
    plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "digits_autoencoder.csv"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Tee(out / "run_log.txt")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 130, "savefig.bbox": "tight", "savefig.facecolor": "white"})

    df, info = load_and_verify(args.data)
    log("data check passed:", json.dumps(info))
    ids_tr, Xtr = split_arrays(df, "train")
    ids_va, Xva = split_arrays(df, "validation")

    Xva_noisy = add_noise(Xva, NOISE_STD, SEED + 3000)
    frozen = {
        "experiment": "denoising autoencoder",
        "noise": {"distribution": "Gaussian", "mean": 0.0, "std": NOISE_STD, "clipping": [0.0, 1.0]},
        "objective": "noisy input -> clean target",
        "architecture": f"64 -> {HIDDEN} -> d -> {HIDDEN} -> 64",
        "hidden_activation": "ReLU",
        "latent_activation": "none (linear code)",
        "output_activation": "Sigmoid",
        "optimizer": "Adam",
        "learning_rate": LR,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "seed": SEED,
        "shuffle": "torch.randperm with a generator seeded 42, re-created for every model",
        "selection": "lowest fixed-noise validation MSE epoch, earliest epoch on ties",
    }
    (out / "frozen_config.json").write_text(json.dumps(frozen, indent=2))

    runs = {}
    curve_rows = []
    start = time.time()
    log("\n== Training denoising autoencoders on train + validation only ==")
    for d in DIMS:
        run = train_one(d, Xtr, Xva, Xva_noisy)
        runs[d] = run
        torch.save(run["model"].state_dict(), out / f"checkpoint_d{d}.pt")
        log(f"d={d:2d} params={run['params']:6d} best_epoch={run['best_epoch']:2d} "
            f"best_val={run['best_val']:.5f}")
        for epoch in range(EPOCHS):
            curve_rows.append({
                "d": d,
                "epoch": epoch + 1,
                "train_mse": run["train"][epoch],
                "val_mse": run["val"][epoch],
            })
    pd.DataFrame(curve_rows).to_csv(out / "training_curves.csv", index=False)
    fig_curves(runs, out)

    ids_te, Xte = split_arrays(df, "test")
    Xte_noisy = add_noise(Xte, NOISE_STD, SEED + 4000)
    noisy_mse = float(((Xte_noisy - Xte) ** 2).mean())

    denoised_mse = {}
    per_image_rows = []
    reconstructions = {}
    with torch.no_grad():
        for d in DIMS:
            recon = runs[d]["model"](Xte_noisy)
            per_image_mse = ((recon - Xte) ** 2).mean(1).numpy()
            denoised_mse[d] = float(per_image_mse.mean())
            reconstructions[d] = {sid: recon[i].numpy() for i, sid in enumerate(ids_te.tolist())}
            for sid, value in zip(ids_te.tolist(), per_image_mse):
                per_image_rows.append({"sample_id": sid, "d": d, "denoised_mse": float(value)})
            log(f"d={d:2d} test noisy-input MSE baseline={noisy_mse:.5f} "
                f"denoised test MSE={denoised_mse[d]:.5f}")

    pd.DataFrame(per_image_rows).to_csv(out / "per_image_test_mse.csv", index=False)
    evaluation_rows = [{
        "d": d,
        "params": runs[d]["params"],
        "best_epoch": runs[d]["best_epoch"],
        "best_validation_mse": runs[d]["best_val"],
        "noisy_input_test_mse": noisy_mse,
        "denoised_test_mse": denoised_mse[d],
    } for d in DIMS]
    pd.DataFrame(evaluation_rows).to_csv(out / "evaluation.csv", index=False)

    clean_by_id = {sid: Xte[i].numpy() for i, sid in enumerate(ids_te.tolist())}
    noisy_by_id = {sid: Xte_noisy[i].numpy() for i, sid in enumerate(ids_te.tolist())}
    example_ids = sorted(ids_te.tolist())[:4]
    fig_examples(example_ids, clean_by_id, noisy_by_id, reconstructions, out)
    fig_test_mse(noisy_mse, denoised_mse, out)

    results = {
        "frozen_config": frozen,
        "data_check": info,
        "noise_std": NOISE_STD,
        "test_noisy_input_mse": noisy_mse,
        "by_dim": {
            str(d): {
                "params": runs[d]["params"],
                "best_epoch": runs[d]["best_epoch"],
                "best_validation_mse": runs[d]["best_val"],
                "test_denoised_mse": denoised_mse[d],
            }
            for d in DIMS
        },
        "example_ids": example_ids,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    log(f"\ndone in {time.time() - start:.0f}s -> {out}/")


if __name__ == "__main__":
    main()
