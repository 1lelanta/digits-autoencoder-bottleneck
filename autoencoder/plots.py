"""All figures. Every reconstruction figure uses the same grayscale range [0, 1]."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import COLORS, DIMS, EPOCHS, PIXELS


def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130,
                         "savefig.bbox": "tight", "savefig.facecolor": "white"})


def fig_samples(df, out):
    """First ten training images (smallest IDs), raw 0-16 scale, for the data description."""
    part = df[df["split"] == "train"].sort_values("sample_id").head(10)
    fig, axes = plt.subplots(2, 5, figsize=(7.5, 3.3))
    for ax, (_, row) in zip(axes.ravel(), part.iterrows()):
        show(ax, row[PIXELS].to_numpy(dtype=float) / 16.0)
        ax.set_title(f"ID {int(row['sample_id'])}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "data_samples.png")
    plt.close(fig)


def fig_curves(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, d in zip(axes, DIMS):
        r = runs[d]
        ep = np.arange(1, EPOCHS + 1)
        ax.plot(ep, r["train"], color=COLORS[d], lw=2, label="train")
        ax.plot(ep, r["val"], color=COLORS[d], lw=2, ls="--", label="validation")
        ax.scatter([r["best_epoch"]], [r["best_val"]], s=60, color="black", zorder=5,
                   label=f"selected: epoch {r['best_epoch']}")
        ax.set_title(f"d = {d}   ({r['params']:,} parameters)")
        ax.set_xlabel("epoch")
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("mean squared error (pixels / 16)")
    fig.suptitle("Training and validation loss, seed 42", y=1.02, fontsize=12)
    fig.savefig(out / "curves.png")
    plt.close(fig)


def fig_test_mse(test_mse, params, extra, pca, out):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    xs = np.arange(len(DIMS))
    bars = ax.bar(xs, [test_mse[d] for d in DIMS], color=[COLORS[d] for d in DIMS], width=0.55,
                  zorder=3, label="seed 42 (reported)")
    for x, d in zip(xs, DIMS):
        top = test_mse[d] if extra is None else max(test_mse[d], extra[extra["d"] == d]["test_mse"].max())
        ax.text(x, max(top, pca[d]) + 0.0018, f"{test_mse[d]:.4f}", ha="center", fontsize=10, fontweight="bold")
        ax.text(x, 0.0015, f"{params[d]:,}\nparams", ha="center", va="bottom", fontsize=8.5,
                color="#1B2A41" if d == 8 else "white", zorder=4)
    if extra is not None:
        rng = np.random.default_rng(0)
        for x, d in zip(xs, DIMS):
            vals = extra[extra["d"] == d]["test_mse"].to_numpy()
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(vals)), vals, s=14, color="black",
                       alpha=0.55, zorder=5, label="other seeds (supplementary)" if d == 2 else None)
    ax.plot(xs, [pca[d] for d in DIMS], "k_", ms=28, mew=2, zorder=6, label="PCA, same d (reference)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"d = {d}" for d in DIMS])
    ax.set_ylabel("test MSE (pixels / 16)")
    ax.set_title("Held-out reconstruction error by bottleneck size")
    ax.legend(frameon=False, fontsize=8.5)
    fig.savefig(out / "test_mse_by_dim.png")
    plt.close(fig)


def show(ax, img, vmin=0, vmax=1, cmap="gray"):
    ax.imshow(img.reshape(8, 8), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)


def fig_recon(ids, tags, X_by_id, recon, per_img, out_path, title):
    """Rows: original and each d.  Same IDs, same grayscale range [0, 1] everywhere."""
    n = len(ids)
    fig, axes = plt.subplots(4, n, figsize=(1.55 * n + 0.9, 6.9))
    axes = np.atleast_2d(axes).reshape(4, n)
    for j, sid in enumerate(ids):
        show(axes[0, j], X_by_id[sid].numpy())
        axes[0, j].set_title(f"ID {sid}\n{tags[j]}", fontsize=8.5)
        for i, d in enumerate(DIMS, start=1):
            show(axes[i, j], recon[d][sid])
            axes[i, j].set_xlabel(f"MSE {per_img[d][sid]:.4f}", fontsize=8.5)
    for i, name in enumerate(["original"] + [f"d = {d}" for d in DIMS]):
        axes[i, 0].set_ylabel(name, fontsize=10, fontweight="bold")
    fig.suptitle(title, y=1.0, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def fig_failure_maps(fail_ids, X_by_id, recon, per_img, out):
    """Signed error (reconstruction - original): blue = lost ink, red = ink that was added."""
    fig, axes = plt.subplots(len(fail_ids), 4, figsize=(8.6, 2.25 * len(fail_ids) + 0.4))
    axes = np.atleast_2d(axes)
    for r, sid in enumerate(fail_ids):
        show(axes[r, 0], X_by_id[sid].numpy())
        axes[r, 0].set_ylabel(f"ID {sid}", fontsize=10, fontweight="bold")
        if r == 0:
            axes[r, 0].set_title("original", fontsize=10)
        for c, d in enumerate(DIMS, start=1):
            diff = recon[d][sid] - X_by_id[sid].numpy()
            show(axes[r, c], diff, vmin=-1, vmax=1, cmap="RdBu_r")
            axes[r, c].set_xlabel(f"MSE {per_img[d][sid]:.4f}", fontsize=9)
            if r == 0:
                axes[r, c].set_title(f"d = {d}", fontsize=10)
    fig.suptitle("Where the error sits (blue: ink lost, red: ink added)", y=1.0, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "failure_error_maps.png")
    plt.close(fig)


def fig_per_image(per_img_arr, out):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    data = [per_img_arr[d] for d in DIMS]
    bp = ax.boxplot(data, widths=0.45, patch_artist=True, showmeans=True, whis=(5, 95),
                    medianprops={"color": "black"},
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"})
    for patch, d in zip(bp["boxes"], DIMS):
        patch.set_facecolor(COLORS[d])
        patch.set_alpha(0.85)
    ax.set_xticklabels([f"d = {d}" for d in DIMS])
    ax.set_ylabel("per-image test MSE")
    ax.set_title("Spread of per-image error (box: IQR, whiskers: 5-95%, diamond: mean)")
    ax.title.set_fontsize(9.5)
    fig.savefig(out / "per_image_mse.png")
    plt.close(fig)
