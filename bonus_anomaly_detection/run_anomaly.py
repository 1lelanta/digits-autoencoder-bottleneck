#!/usr/bin/env python3
"""
BONUS - anomaly detection with the autoencoder's reconstruction error.

Idea: an autoencoder trained only on "normal" images reconstructs them well and unfamiliar images badly,
so the per-image reconstruction MSE is an anomaly score.  Two experiments, both using the FROZEN main setup
(width 128, Adam lr 0.01, 30 epochs, batch 64, seed 42, checkpoint = lowest validation loss); nothing is tuned
on anomalies.

  A. Leave-one-digit-out.  For each digit c: train on the other 9 digits only (train split), select the checkpoint on
     the other 9 digits of the validation split, then score the whole test split.  Anomaly = digit c.
     Labels are used ONLY to define which images count as normal / anomalous.
  B. Non-digit anomalies.  Use the frozen main checkpoints (trained on all digits).  Normal = the 270 test digits;
     anomalies = 270 test digits corrupted in one way (noise, pixel-shuffled, inverted, mirrored, occluded, blank).
     No labels at all.

Metrics: AUROC and average precision (threshold-free); detection rate at a threshold set on validation NORMAL
images only (95th percentile of their errors, so about 5% false alarms).  Reference detectors: PCA with the same d
(reconstruction error) and, for A, distance to the mean normal image.

Run from the repository root (after `python run.py`):   python bonus_anomaly_detection/run_anomaly.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.datasets import load_digits
from sklearn.metrics import average_precision_score, roc_auc_score

from autoencoder.config import COLORS, DIMS, PIXELS, SEED
from autoencoder.model import AutoEncoder, pca_baseline, train_one

OUT = Path(__file__).resolve().parent / "results"
N_BOOT = 500
THR_PCT = 95


# ------------------------------------------------------------------ helpers
def load_labelled(csv_path):
    df = pd.read_csv(csv_path)
    sk = load_digits()
    ids = df["sample_id"].to_numpy()
    assert np.array_equal(sk.data[ids].astype(int), df[PIXELS].to_numpy().astype(int)), "labels do not align"
    y = sk.target[ids]
    parts = {}
    for name in ("train", "validation", "test"):
        m = (df["split"] == name).to_numpy()
        parts[name] = (torch.tensor(df.loc[m, PIXELS].to_numpy(np.float32) / 16.0), y[m], ids[m])
    return parts


@torch.no_grad()
def per_image_mse(model, X):
    model.eval()
    return ((model(X) - X) ** 2).mean(1).numpy()


@torch.no_grad()
def reconstruct(model, X):
    model.eval()
    return model(X).numpy()


def auroc(y, s):
    """Rank-based AUROC (ties get average rank); y is boolean, True = anomaly."""
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130,
                         "savefig.bbox": "tight", "savefig.facecolor": "white"})


def show(ax, img):
    ax.imshow(np.asarray(img).reshape(8, 8), cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)


# ------------------------------------------------------------------ experiment A
def leave_one_digit_out(parts, hidden, lr, log):
    Xtr, ytr, _ = parts["train"]
    Xva, yva, _ = parts["validation"]
    Xte, yte, ids_te = parts["test"]
    rows, scores, thr, models = [], {}, {}, {}
    for c in range(10):
        ntr, nva = ytr != c, yva != c
        Xtr_n, Xva_n = Xtr[ntr], Xva[nva]
        anom = yte == c
        # reference: distance to the mean normal image
        mu = Xtr_n.mean(0, keepdim=True)
        s_mean = ((Xte - mu) ** 2).mean(1).numpy()
        s_mean_va = ((Xva_n - mu) ** 2).mean(1).numpy()
        scores[(c, 0, "MEAN")] = s_mean
        thr[(c, 0, "MEAN")] = np.percentile(s_mean_va, THR_PCT)
        rows.append(dict(digit=c, d=0, method="MEAN", auroc=auroc(anom, s_mean),
                         ap=average_precision_score(anom, s_mean), n_anomalies=int(anom.sum()),
                         tpr=float((s_mean[anom] > thr[(c, 0, "MEAN")]).mean()),
                         fpr=float((s_mean[~anom] > thr[(c, 0, "MEAN")]).mean())))
        for d in DIMS:
            r = train_one(d, hidden, lr, Xtr_n, Xva_n)
            models[(c, d)] = r["model"]
            variants = {"AE": (per_image_mse(r["model"], Xte), per_image_mse(r["model"], Xva_n)),
                        "PCA": (pca_baseline(Xtr_n, Xte, d), pca_baseline(Xtr_n, Xva_n, d))}
            for meth, (s, s_va) in variants.items():
                t = np.percentile(s_va, THR_PCT)
                scores[(c, d, meth)] = s
                thr[(c, d, meth)] = t
                rows.append(dict(digit=c, d=d, method=meth, auroc=auroc(anom, s),
                                 ap=average_precision_score(anom, s), n_anomalies=int(anom.sum()),
                                 tpr=float((s[anom] > t).mean()), fpr=float((s[~anom] > t).mean()),
                                 best_epoch=r["best_epoch"] if meth == "AE" else np.nan))
            log(f"held-out digit {c} ({int(anom.sum())} test anomalies): " + "  ".join(
                f"d={d} AE {rows[-2]['auroc']:.3f}/PCA {rows[-1]['auroc']:.3f}" for d in [d]) if False else
                f"digit {c} ({int(anom.sum())} anomalies) d={d}: AE AUROC {rows[-2]['auroc']:.3f} | "
                f"PCA AUROC {rows[-1]['auroc']:.3f}")
    tab = pd.DataFrame(rows)
    # macro AUROC with a bootstrap CI over test images (resampled jointly for all digits)
    rng = np.random.default_rng(SEED)
    boot = {}
    n = len(yte)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    for meth in ("AE", "PCA"):
        for d in DIMS:
            vals = []
            for b in range(N_BOOT):
                ii = idx[b]
                aucs = []
                for c in range(10):
                    a = (yte[ii] == c)
                    if 0 < a.sum() < n:
                        aucs.append(auroc(a, scores[(c, d, meth)][ii]))
                vals.append(np.mean(aucs))
            boot[(meth, d)] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
    return tab, scores, thr, models, boot, (yte, ids_te, Xte)


# ------------------------------------------------------------------ experiment B
def make_anomalies(Xte, rng):
    n = len(Xte)
    X = Xte.numpy()
    noise = rng.integers(0, 17, size=(n, 64)).astype(np.float32) / 16
    shuffled = np.stack([x[rng.permutation(64)] for x in X])
    inverted = 1.0 - X
    mirrored = X.reshape(n, 8, 8)[:, :, ::-1].reshape(n, 64).copy()
    occluded = X.copy().reshape(n, 8, 8)
    for i in range(n):
        r0, c0 = rng.integers(0, 5, size=2)
        occluded[i, r0:r0 + 4, c0:c0 + 4] = 0.0
    occluded = occluded.reshape(n, 64)
    blank = np.zeros((n, 64), dtype=np.float32)
    return {"uniform noise": noise, "pixel-shuffled": shuffled, "inverted": inverted,
            "mirrored": mirrored, "4x4 occluded": occluded, "blank": blank}


def non_digit_anomalies(parts, hidden, log):
    Xtr = parts["train"][0]
    Xva = parts["validation"][0]
    Xte = parts["test"][0]
    rng = np.random.default_rng(SEED)
    anomalies = make_anomalies(Xte, rng)
    models = {}
    for d in DIMS:
        m = AutoEncoder(d, hidden)
        m.load_state_dict(torch.load(ROOT / "results" / f"checkpoint_d{d}.pt"))
        models[d] = m.eval()
    rows, scores, thr = [], {}, {}
    for d in DIMS:
        for meth in ("AE", "PCA"):
            if meth == "AE":
                f = lambda X: per_image_mse(models[d], torch.as_tensor(X))
            else:
                f = lambda X: pca_baseline(Xtr, torch.as_tensor(X), d)
            s_norm, s_va = f(Xte), f(Xva)
            t = np.percentile(s_va, THR_PCT)
            thr[(d, meth)] = t
            scores[(d, meth, "normal")] = s_norm
            fpr = float((s_norm > t).mean())
            for name, A in anomalies.items():
                s_a = f(A)
                scores[(d, meth, name)] = s_a
                y = np.r_[np.zeros(len(s_norm), bool), np.ones(len(s_a), bool)]
                s = np.r_[s_norm, s_a]
                rows.append(dict(anomaly=name, d=d, method=meth, auroc=auroc(y, s), ap=average_precision_score(y, s),
                                 tpr=float((s_a > t).mean()), fpr=fpr))
        log(f"d={d}: " + ", ".join(f"{r['anomaly']} {r['auroc']:.2f}" for r in rows[-12:-6]))
    return pd.DataFrame(rows), anomalies, models, scores, thr


# ------------------------------------------------------------------ figures
def fig_heatmaps(tab, boot, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.4), sharey=True)
    for ax, meth, title in zip(axes, ("AE", "PCA"), ("Autoencoder", "PCA (same d)")):
        M = np.array([[tab[(tab.digit == c) & (tab.d == d) & (tab.method == meth)].auroc.iloc[0] for d in DIMS]
                      for c in range(10)])
        macro = M.mean(0, keepdims=True)
        A = np.vstack([M, macro])
        im = ax.imshow(A, cmap="RdYlGn", vmin=0.3, vmax=1.0, aspect="auto")
        ax.grid(False)
        for i in range(A.shape[0]):
            for j in range(3):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        fontweight="bold" if i == 10 else "normal")
        ax.axhline(9.5, color="black", lw=1.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"d = {d}" for d in DIMS])
        ax.set_yticks(range(11))
        ax.set_yticklabels([str(c) for c in range(10)] + ["mean"])
        ax.set_title(title)
    axes[0].set_ylabel("held-out digit (the anomaly)")
    fig.colorbar(im, ax=axes, fraction=0.035, pad=0.03, label="test AUROC")
    fig.suptitle("Leave-one-digit-out anomaly detection (AUROC, 0.5 = chance)", y=0.98)
    fig.savefig(out / "auroc_leave_one_digit_out.png")
    plt.close(fig)


def fig_distributions(scores, thr, yte, classes, labels, out):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.8))
    for r, (c, lab) in enumerate(zip(classes, labels)):
        anom = yte == c
        for k, d in enumerate(DIMS):
            ax = axes[r, k]
            s = scores[(c, d, "AE")]
            bins = np.linspace(0, np.percentile(s, 99.5), 28)
            ax.hist(s[~anom], bins=bins, color="#00798C", alpha=0.75, label="normal digits")
            ax.hist(s[anom], bins=bins, color="#D1495B", alpha=0.8, label=f"held-out digit {c}")
            ax.axvline(thr[(c, d, "AE")], color="black", ls="--", lw=1.2, label="threshold (val. 95th pct)")
            ax.set_title(f"digit {c} ({lab}), d = {d}", fontsize=10)
            ax.set_xlabel("per-image reconstruction MSE")
            if k == 0:
                ax.set_ylabel("test images")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[:3], ["normal digits", "held-out digit (anomaly)", "threshold (validation 95th percentile)"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    fig.savefig(out / "score_distributions.png")
    plt.close(fig)


def fig_anomaly_recon(models, parts, classes, labels, out):
    Xte, yte, ids_te = parts["test"]
    fig = plt.figure(figsize=(13, 6.4))
    gs = fig.add_gridspec(4, 9, wspace=0.08, hspace=0.35, width_ratios=[1] * 4 + [0.35] + [1] * 4)
    for blk, (c, lab) in enumerate(zip(classes, labels)):
        sel = np.where(yte == c)[0][:4]
        col0 = 0 if blk == 0 else 5
        fig.text(0.28 + 0.44 * blk, 0.965, f"held-out digit {c} ({lab})", ha="center", fontsize=11, fontweight="bold")
        for j, i in enumerate(sel):
            ax = fig.add_subplot(gs[0, col0 + j])
            show(ax, Xte[i].numpy())
            ax.set_title(f"ID {ids_te[i]}", fontsize=8.5)
            if blk == 0 and j == 0:
                ax.set_ylabel("input", fontsize=10, fontweight="bold")
            for r, d in enumerate(DIMS, start=1):
                ax = fig.add_subplot(gs[r, col0 + j])
                rec = reconstruct(models[(c, d)], Xte[i:i + 1])[0]
                show(ax, rec)
                ax.set_xlabel(f"MSE {((rec - Xte[i].numpy()) ** 2).mean():.3f}", fontsize=8)
                if blk == 0 and j == 0:
                    ax.set_ylabel(f"d = {d}", fontsize=10, fontweight="bold")
    fig.savefig(out / "anomaly_reconstructions.png")
    plt.close(fig)


def fig_ood(tab_b, out):
    types = list(tab_b.anomaly.unique())
    fig, ax = plt.subplots(figsize=(10, 4.3))
    w = 0.26
    for j, d in enumerate(DIMS):
        ae = [tab_b[(tab_b.anomaly == t) & (tab_b.d == d) & (tab_b.method == "AE")].auroc.iloc[0] for t in types]
        pc = [tab_b[(tab_b.anomaly == t) & (tab_b.d == d) & (tab_b.method == "PCA")].auroc.iloc[0] for t in types]
        x = np.arange(len(types)) + (j - 1) * w
        ax.bar(x, ae, w, color=COLORS[d], label=f"autoencoder d = {d}", zorder=3)
        ax.plot(x, pc, "k_", ms=14, mew=2, zorder=5, label="PCA, same d" if j == 0 else None)
        for xi, v in zip(x, ae):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.axhline(0.5, color="gray", ls=":", lw=1.2, label="chance (0.5)")
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels(types)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("AUROC (normal test digits vs anomaly)")
    ax.set_title("Non-digit anomalies, scored by the frozen main autoencoders")
    ax.legend(frameon=False, ncol=5, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(out / "non_digit_auroc.png")
    plt.close(fig)


def fig_ood_examples(Xte, anomalies, models, out):
    base = Xte[0:1].numpy()
    cols = [("normal digit", base)] + [(k, v[0:1]) for k, v in anomalies.items()]
    fig, axes = plt.subplots(2, len(cols), figsize=(1.7 * len(cols), 4.2))
    for j, (name, img) in enumerate(cols):
        show(axes[0, j], img[0])
        axes[0, j].set_title(name, fontsize=9)
        rec = reconstruct(models[8], torch.as_tensor(img))[0]
        show(axes[1, j], rec)
        axes[1, j].set_xlabel(f"MSE {((rec - img[0]) ** 2).mean():.3f}", fontsize=9)
    axes[0, 0].set_ylabel("input", fontweight="bold")
    axes[1, 0].set_ylabel("recon, d = 8", fontweight="bold")
    fig.savefig(out / "non_digit_examples.png")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "run_log.txt", "w")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        logf.write(s + "\n")
        logf.flush()

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    style()
    parts = load_labelled(ROOT / "data" / "digits_autoencoder.csv")
    frozen = json.loads((ROOT / "results" / "frozen_config.json").read_text())
    hidden, lr = frozen["hidden"], frozen["learning_rate"]
    log(f"frozen setup: width {hidden}, lr {lr}, {frozen['epochs']} epochs, batch {frozen['batch_size']}, seed {SEED}")

    log("\n== A. Leave-one-digit-out (retrains 30 models on normal digits only) ==")
    tab, scores, thr, models, boot, (yte, ids_te, Xte) = leave_one_digit_out(parts, hidden, lr, log)
    tab.to_csv(OUT / "leave_one_digit_out.csv", index=False)
    macro = tab[tab.method.isin(["AE", "PCA"])].groupby(["method", "d"])[["auroc", "ap", "tpr", "fpr"]].mean()
    mean_ref = tab[tab.method == "MEAN"][["auroc", "ap", "tpr", "fpr"]].mean()
    log("\nmacro average over the 10 held-out digits:")
    log(macro.round(3).to_string())
    log(f"mean-image distance reference: AUROC {mean_ref.auroc:.3f}  AP {mean_ref.ap:.3f}")
    for k, v in boot.items():
        log(f"bootstrap 95% CI of macro AUROC {k[0]} d={k[1]}: [{v[0]:.3f}, {v[1]:.3f}]")
    ae8 = tab[(tab.method == "AE") & (tab.d == 8)].set_index("digit").auroc
    best, worst = int(ae8.idxmax()), int(ae8.idxmin())
    log(f"\neasiest anomaly at d=8: digit {best} (AUROC {ae8[best]:.3f}); hardest: digit {worst} (AUROC {ae8[worst]:.3f})")

    fig_heatmaps(tab, boot, OUT)
    fig_distributions(scores, thr, yte, [best, worst], ["easiest", "hardest"], OUT)
    fig_anomaly_recon(models, parts, [best, worst], ["easiest", "hardest"], OUT)

    log("\n== B. Non-digit anomalies with the frozen main checkpoints ==")
    tab_b, anomalies, main_models, _, _ = non_digit_anomalies(parts, hidden, log)
    tab_b.to_csv(OUT / "non_digit_anomalies.csv", index=False)
    piv = tab_b.pivot_table(index="anomaly", columns=["method", "d"], values="auroc")
    log(piv.round(3).to_string())
    fig_ood(tab_b, OUT)
    fig_ood_examples(Xte, anomalies, main_models, OUT)

    summary = {"frozen_setup": {"hidden": hidden, "lr": lr, "epochs": frozen["epochs"], "batch": frozen["batch_size"]},
               "threshold": f"{THR_PCT}th percentile of validation normal errors",
               "A_macro": {f"{m}_d{d}": {k: float(macro.loc[(m, d), k]) for k in macro.columns} | {"auroc_ci95": list(boot[(m, d)])}
                           for (m, d) in macro.index},
               "A_mean_image_reference": {k: float(mean_ref[k]) for k in ("auroc", "ap", "tpr", "fpr")},
               "A_easiest_digit_d8": best, "A_hardest_digit_d8": worst,
               "B_auroc": {f"{m}_d{d}": {a: float(piv.loc[a, (m, d)]) for a in piv.index} for (m, d) in piv.columns}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    log("\ndone ->", OUT)


if __name__ == "__main__":
    main()
