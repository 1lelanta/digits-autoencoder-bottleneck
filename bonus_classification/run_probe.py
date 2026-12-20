#!/usr/bin/env python3
"""
BONUS - do the latent codes help classification and retrieval?

The main study is label-free.  Here labels are used ONLY to fit simple probes on top of the
frozen, already-trained encoders (results/checkpoint_d*.pt).  Nothing here changes the main results.

Labels: the supplied CSV is scikit-learn's Digits dataset (UCI optical recognition, 1,797 images).
sample_id is the original row index, so labels = load_digits().target[sample_id]; the script checks that
every supplied pixel row equals the corresponding scikit-learn row before using the labels.

Protocol (same splits as the main study: 1,257 / 270 / 270)
  * features: trained encoder | random-weight encoder (same architecture, 10 seeds) | PCA (train-fit) | raw pixels
  * probes: logistic regression and k-NN; C / k chosen on VALIDATION; test reported once
  * retrieval: test images query the train gallery; precision@5 and @10 (same label = relevant)
  * uncertainty: bootstrap 95% CI over the 270 test images; paired bootstrap for AE vs PCA

Run from the repository root:   python bonus_classification/run_probe.py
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
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, pairwise_distances
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from autoencoder.config import COLORS, DIMS, PIXELS, SEED
from autoencoder.model import AutoEncoder, set_seed

OUT = Path(__file__).resolve().parent / "results"
CS = (0.01, 0.1, 1.0, 10.0, 100.0)
KS = (1, 3, 5, 10, 15)
RANDOM_SEEDS = tuple(range(10))
N_BOOT = 2000


# ------------------------------------------------------------------ data
def load_labelled(csv_path):
    df = pd.read_csv(csv_path)
    sk = load_digits()
    ids = df["sample_id"].to_numpy()
    assert np.array_equal(sk.data[ids].astype(int), df[PIXELS].to_numpy().astype(int)), \
        "supplied pixels do not match scikit-learn Digits at sample_id"
    y = sk.target[ids]
    parts = {}
    for name in ("train", "validation", "test"):
        m = (df["split"] == name).to_numpy()
        parts[name] = (torch.tensor(df.loc[m, PIXELS].to_numpy(np.float32) / 16.0), y[m], ids[m])
    return parts


# ------------------------------------------------------------------ features
def encode(encoder, parts):
    with torch.no_grad():
        return {k: encoder(v[0]).numpy() for k, v in parts.items()}


def trained_encoder(d, hidden):
    m = AutoEncoder(d, hidden)
    m.load_state_dict(torch.load(ROOT / "results" / f"checkpoint_d{d}.pt"))
    return m.encoder.eval()


def random_encoder(d, hidden, seed):
    set_seed(seed)
    return AutoEncoder(d, hidden).encoder.eval()


def pca_features(d, parts):
    p = PCA(n_components=d, svd_solver="full").fit(parts["train"][0].numpy())
    return {k: p.transform(v[0].numpy()) for k, v in parts.items()}


def raw_features(parts):
    return {k: v[0].numpy() for k, v in parts.items()}


# ------------------------------------------------------------------ probes
def evaluate(F, y):
    """Fit probes on train, choose C / k on validation (first best on ties), report test once."""
    sc = StandardScaler().fit(F["train"])
    S = {k: sc.transform(v) for k, v in F.items()}
    out = {}
    best = None
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=5000).fit(S["train"], y["train"])
        va = float((clf.predict(S["validation"]) == y["validation"]).mean())
        if best is None or va > best[0]:
            best = (va, C, clf)
    pred = best[2].predict(S["test"])
    out.update(logreg_val=best[0], logreg_C=best[1], logreg_test=float((pred == y["test"]).mean()), logreg_pred=pred)
    best = None
    for k in KS:
        clf = KNeighborsClassifier(n_neighbors=k).fit(S["train"], y["train"])
        va = float((clf.predict(S["validation"]) == y["validation"]).mean())
        if best is None or va > best[0]:
            best = (va, k, clf)
    pred = best[2].predict(S["test"])
    out.update(knn_val=best[0], knn_k=best[1], knn_test=float((pred == y["test"]).mean()))
    # retrieval: test queries against the train gallery
    D = pairwise_distances(S["test"], S["train"])
    order = np.argsort(D, axis=1)
    rel = y["train"][order] == y["test"][:, None]
    out.update(p_at_5=float(rel[:, :5].mean()), p_at_10=float(rel[:, :10].mean()))
    return out


def boot_ci(correct, rng):
    n = len(correct)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    m = correct[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_boot_diff(c1, c2, rng):
    n = len(c1)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    diff = (c1[idx].astype(float) - c2[idx].astype(float)).mean(1)
    return float(c1.mean() - c2.mean()), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


# ------------------------------------------------------------------ figures
def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130,
                         "savefig.bbox": "tight", "savefig.facecolor": "white"})


def fig_accuracy(tab, raw_acc, chance):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.26
    names = [("AE", "Trained encoder", "#00798C"), ("PCA", "PCA (same d)", "#9AA8B5"),
             ("RAND", "Random encoder", "#EDAE49")]
    for ax, key, title in zip(axes, ("logreg_test", "p_at_10"), ("Logistic-regression test accuracy", "Retrieval precision@10")):
        for j, (code, label, col) in enumerate(names):
            vals = [tab.loc[(tab.features == code) & (tab.d == d), key].iloc[0] for d in DIMS]
            err = [tab.loc[(tab.features == code) & (tab.d == d), key + "_sd"].iloc[0] for d in DIMS]
            ax.bar(np.arange(3) + (j - 1) * width, vals, width, color=col, label=label, yerr=err if code == "RAND" else None,
                   capsize=3, zorder=3)
            for x, v, e in zip(np.arange(3) + (j - 1) * width, vals, err):
                ax.text(x, v + (e if code == "RAND" else 0) + 0.015, f"{v:.2f}", ha="center", fontsize=8,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85}, zorder=6)
        ax.axhline(raw_acc[key], color="black", ls="--", lw=1.2, label="raw 64 pixels")
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"d = {d}" for d in DIMS])
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
    axes[0].axhline(chance, color="#D1495B", ls=":", lw=1.2, label=f"majority class ({chance:.2f})")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(OUT / "accuracy_by_features.png")
    plt.close(fig)


def fig_latents(F2, pca2, y):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, Z, title in zip(axes, (F2, pca2), ("Autoencoder code, d = 2 (test images)", "PCA, d = 2 (test images)")):
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=22, edgecolor="white", lw=0.3, vmin=-0.5, vmax=9.5)
        ax.set_title(title)
        ax.set_xlabel("component 1")
        ax.set_ylabel("component 2")
    cb = fig.colorbar(sc, ax=axes, ticks=range(10), fraction=0.025, pad=0.02)
    cb.set_label("digit")
    fig.savefig(OUT / "latent_scatter_d2.png")
    plt.close(fig)


def fig_confusion(preds, y):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, d in zip(axes, DIMS):
        cm = confusion_matrix(y, preds[d], labels=range(10))
        ax.imshow(cm, cmap="Blues")
        ax.grid(False)
        for i in range(10):
            for j in range(10):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_title(f"d = {d}   accuracy {np.trace(cm) / cm.sum():.3f}")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.savefig(OUT / "confusion_matrices.png")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    rng = np.random.default_rng(SEED)
    parts = load_labelled(ROOT / "data" / "digits_autoencoder.csv")
    y = {k: v[1] for k, v in parts.items()}
    hidden = json.loads((ROOT / "results" / "frozen_config.json").read_text())["hidden"]
    main_res = json.loads((ROOT / "results" / "results.json").read_text())
    print("labels verified against scikit-learn Digits; splits:", {k: len(v[1]) for k, v in parts.items()})

    rows, preds, correct = [], {}, {}
    for d in DIMS:
        # trained encoder
        r = evaluate(encode(trained_encoder(d, hidden), parts), y)
        preds[d] = r.pop("logreg_pred")
        correct[("AE", d)] = preds[d] == y["test"]
        lo, hi = boot_ci(correct[("AE", d)], rng)
        rows.append({"features": "AE", "d": d, **r, "logreg_test_ci_lo": lo, "logreg_test_ci_hi": hi,
                     "recon_test_mse": main_res["by_dim"][str(d)]["test_mse"]})
        # PCA
        r = evaluate(pca_features(d, parts), y)
        pp = r.pop("logreg_pred")
        correct[("PCA", d)] = pp == y["test"]
        lo, hi = boot_ci(correct[("PCA", d)], rng)
        rows.append({"features": "PCA", "d": d, **r, "logreg_test_ci_lo": lo, "logreg_test_ci_hi": hi,
                     "recon_test_mse": main_res["baselines"]["pca_test_mse"][str(d)]})
        # random encoders, 10 seeds
        rs = []
        for s in RANDOM_SEEDS:
            q = evaluate(encode(random_encoder(d, hidden, s), parts), y)
            q.pop("logreg_pred")
            rs.append(q)
        agg = {k: float(np.mean([q[k] for q in rs])) for k in rs[0] if k not in ("logreg_C", "knn_k")}
        sds = {k + "_sd": float(np.std([q[k] for q in rs])) for k in agg}
        rows.append({"features": "RAND", "d": d, **agg, **sds})
    raw = evaluate(raw_features(parts), y)
    raw.pop("logreg_pred")
    rows.append({"features": "RAW", "d": 64, **raw})

    tab = pd.DataFrame(rows)
    for key in ("logreg_test", "p_at_10", "p_at_5", "knn_test"):
        if key + "_sd" not in tab:
            tab[key + "_sd"] = np.nan
    tab.to_csv(OUT / "probe_results.csv", index=False)

    chance = float(np.bincount(y["train"]).max() / len(y["train"]))
    chance_test = float(np.bincount(y["test"])[np.bincount(y["train"]).argmax()] / len(y["test"]))
    raw_row = tab[tab.features == "RAW"].iloc[0]
    fig_accuracy(tab, {"logreg_test": raw_row.logreg_test, "p_at_10": raw_row.p_at_10}, chance_test)
    fig_confusion(preds, y["test"])
    enc2 = encode(trained_encoder(2, hidden), parts)["test"]
    fig_latents(enc2, pca_features(2, parts)["test"], y["test"])

    paired = {}
    for d in DIMS:
        m, lo, hi = paired_boot_diff(correct[("AE", d)], correct[("PCA", d)], rng)
        paired[str(d)] = {"ae_minus_pca_accuracy": m, "ci95": [lo, hi]}
    (OUT / "summary.json").write_text(json.dumps({
        "majority_class_test_accuracy": chance_test, "paired_bootstrap_ae_minus_pca": paired,
        "random_encoder_seeds": len(RANDOM_SEEDS), "bootstrap_resamples": N_BOOT}, indent=2))

    show = tab[["features", "d", "recon_test_mse", "logreg_test", "knn_test", "p_at_5", "p_at_10"]].round(4)
    print(show.to_string(index=False))
    print("\nlogreg 95% bootstrap CI (AE / PCA):")
    for d in DIMS:
        a = tab[(tab.features == "AE") & (tab.d == d)].iloc[0]
        p = tab[(tab.features == "PCA") & (tab.d == d)].iloc[0]
        print(f" d={d}: AE {a.logreg_test:.3f} [{a.logreg_test_ci_lo:.3f}, {a.logreg_test_ci_hi:.3f}]  "
              f"PCA {p.logreg_test:.3f} [{p.logreg_test_ci_lo:.3f}, {p.logreg_test_ci_hi:.3f}]  "
              f"paired diff {paired[str(d)]['ae_minus_pca_accuracy']:+.3f} {paired[str(d)]['ci95']}")
    print(f"majority-class test accuracy: {chance_test:.3f}")


if __name__ == "__main__":
    main()
