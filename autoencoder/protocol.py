"""The study, step by step. Each function does one stage and returns plain data."""
import json

import numpy as np
import pandas as pd
import torch

from .config import (BATCH, DIMS, EPOCHS, EXTRA_SEEDS, PILOT_HIDDEN, PILOT_LR, SEED)
from .model import mse, pca_baseline, train_one


def run_pilot(Xtr, Xva, out, log):
    """Pick ONE hidden width and ONE learning rate using train + validation only."""
    log("\n== Pilot (validation loss only; test split not loaded into any model) ==")
    rows = []
    for hidden in PILOT_HIDDEN:
        for lr in PILOT_LR:
            vals = {d: train_one(d, hidden, lr, Xtr, Xva)["best_val"] for d in DIMS}
            rows.append({"hidden": hidden, "lr": lr, **{f"best_val_d{d}": vals[d] for d in DIMS},
                         "mean_best_val": float(np.mean(list(vals.values())))})
            log(f"hidden={hidden:3d} lr={lr:<6g} " +
                " ".join(f"d{d}={vals[d]:.5f}" for d in DIMS) + f" mean={rows[-1]['mean_best_val']:.5f}")
    pilot = pd.DataFrame(rows).sort_values(["mean_best_val", "hidden", "lr"]).reset_index(drop=True)
    pilot.to_csv(out / "pilot_results.csv", index=False)
    return int(pilot.loc[0, "hidden"]), float(pilot.loc[0, "lr"])


def freeze_config(hidden, lr, out, log):
    """Write the chosen setup to disk BEFORE the test split is evaluated."""
    frozen = {"architecture": f"64 -> {hidden} -> d -> {hidden} -> 64", "hidden": hidden,
              "hidden_activation": "ReLU", "latent_activation": "none (linear code)",
              "output_activation": "Sigmoid", "optimizer": "Adam", "learning_rate": lr,
              "objective": "mean squared error over all pixels (target = normalised input)",
              "epochs": EPOCHS, "batch_size": BATCH, "seed": SEED,
              "shuffle": "torch.randperm with a generator seeded 42, re-created for every model",
              "selection": "lowest validation MSE epoch, earliest epoch on ties",
              "choice_rule": "lowest mean (over d = 2, 8, 16) best-validation MSE in the pilot grid"}
    (out / "frozen_config.json").write_text(json.dumps(frozen, indent=2))
    log("\n== Frozen setup (written before the test split is evaluated) ==")
    log(json.dumps(frozen, indent=2))
    return frozen


def run_final(hidden, lr, Xtr, Xva, out, log):
    """One model per bottleneck size, seed 42, best-validation checkpoint."""
    log("\n== Final runs (seed 42) ==")
    runs = {d: train_one(d, hidden, lr, Xtr, Xva) for d in DIMS}
    curve_rows = []
    for d in DIMS:
        r = runs[d]
        log(f"\n--- d = {d}  ({r['params']:,} parameters) ---")
        log("epoch   train MSE   val MSE")
        for e in range(EPOCHS):
            mark = "  <- selected (lowest validation)" if e + 1 == r["best_epoch"] else ""
            log(f"{e + 1:5d}   {r['train'][e]:.5f}    {r['val'][e]:.5f}{mark}")
        log(f"d={d:2d} params={r['params']:6,d} best_epoch={r['best_epoch']:2d} "
            f"best_val={r['best_val']:.5f} final_val={r['val'][-1]:.5f} final_train={r['train'][-1]:.5f}")
        for e in range(EPOCHS):
            curve_rows.append({"d": d, "epoch": e + 1, "train_mse": r["train"][e], "val_mse": r["val"][e]})
        torch.save(r["model"].state_dict(), out / f"checkpoint_d{d}.pt")
    pd.DataFrame(curve_rows).to_csv(out / "training_curves.csv", index=False)
    return runs


def evaluate_test(runs, Xte, ids_te, log):
    """Test MSE (all images and pixels) plus per-image errors and reconstructions."""
    log("\n== Test evaluation of the frozen checkpoints ==")
    ids = ids_te.tolist()
    per_img, recon, test_mse, params = {}, {}, {}, {}
    with torch.no_grad():
        for d in DIMS:
            R = runs[d]["model"](Xte)
            e = ((R - Xte) ** 2).mean(1).numpy()
            per_img[d] = dict(zip(ids, e.tolist()))
            recon[d] = {sid: R[i].numpy() for i, sid in enumerate(ids)}
            test_mse[d] = float(((R - Xte) ** 2).mean())
            params[d] = runs[d]["params"]
            assert abs(test_mse[d] - e.mean()) < 1e-7
            log(f"d={d:2d} test MSE = {test_mse[d]:.5f}")
    return {"per_img": per_img, "recon": recon, "test_mse": test_mse, "params": params,
            "X_by_id": {sid: Xte[i] for i, sid in enumerate(ids)},
            "per_img_arr": {d: np.array([per_img[d][s] for s in ids]) for d in DIMS}}


def run_baselines(Xtr, Xte, log):
    """Supplementary references, fitted on train only."""
    mean_img = float(((Xte - Xtr.mean(0, keepdim=True)) ** 2).mean())
    pca_pi = {d: pca_baseline(Xtr, Xte, d) for d in DIMS}
    pca = {d: float(pca_pi[d].mean()) for d in DIMS}
    log(f"baseline: predict the train-mean image -> {mean_img:.5f}")
    log("baseline: PCA (train-fit) -> " + ", ".join(f"d={d}: {pca[d]:.5f}" for d in DIMS))
    return mean_img, pca, pca_pi


def pick_fixed_ids(ev, ids_te, log):
    """Two smallest test IDs + the two worst per-image MSE of the d=2 model + 8 random draws."""
    ref_ids = sorted(ids_te.tolist())[:2]
    worst2 = sorted(ev["per_img"][2], key=ev["per_img"][2].get, reverse=True)[:2]
    extra_ids = sorted(np.random.default_rng(SEED).choice(ids_te, size=8, replace=False).tolist())
    log(f"\nfixed reference IDs: {ref_ids}; d=2 worst-two IDs: {worst2}")
    return ref_ids, worst2, extra_ids


def analyse_failures(ev, fixed, ids_te, log):
    """Numbers behind the failure analysis: ink kept, lost-ink share, ranks, overlap, Spearman."""
    X_by_id, recon, arr = ev["X_by_id"], ev["recon"], ev["per_img_arr"]
    ink = np.array([X_by_id[s].sum().item() for s in ids_te.tolist()])
    rank = lambda a: pd.Series(a).rank().to_numpy()
    spearman_ink = float(np.corrcoef(rank(ink), rank(arr[2]))[0, 1])
    failures = {}
    for sid in fixed:
        x = X_by_id[sid].numpy()
        row = {"ink_total": float(x.sum()), "ink_percentile": float((ink < x.sum()).mean() * 100)}
        for d in DIMS:
            diff = recon[d][sid] - x
            sq = diff ** 2
            row[f"mse_d{d}"] = float(sq.mean())
            row[f"lost_ink_share_d{d}"] = float(sq[diff < 0].sum() / sq.sum())
            row[f"ink_ratio_d{d}"] = float(recon[d][sid].sum() / x.sum())
            row[f"error_rank_d{d}"] = int((arr[d] > sq.mean()).sum() + 1)
        failures[str(sid)] = row
    top20 = {d: set(np.array(ids_te)[np.argsort(-arr[d])[:20]].tolist()) for d in DIMS}
    summary = {d: {"mean": float(arr[d].mean()), "median": float(np.median(arr[d])),
                   "p90": float(np.percentile(arr[d], 90)), "max": float(arr[d].max()),
                   "frac_images_improved_vs_d2": (float((arr[d] < arr[2]).mean()) if d != 2 else None)}
               for d in DIMS}
    log("\nper-image test MSE:", json.dumps(summary))
    log("failure cases:", json.dumps(failures, indent=1))
    log(f"Spearman(total ink, per-image MSE of d=2 model) = {spearman_ink:.3f}")
    log(f"overlap of the 20 hardest test images: d2&d8={len(top20[2] & top20[8])}, "
        f"d2&d16={len(top20[2] & top20[16])}, d8&d16={len(top20[8] & top20[16])}")
    return failures, summary, spearman_ink


def seed_check(hidden, lr, Xtr, Xva, Xte, out, log):
    """Supplementary: the frozen setup under other seeds. Changes no choice."""
    log("\n== Supplementary: same frozen setup, other seeds ==")
    rows = []
    for seed in (SEED,) + EXTRA_SEEDS:
        for d in DIMS:
            r = train_one(d, hidden, lr, Xtr, Xva, seed=seed)
            rows.append({"seed": seed, "d": d, "best_epoch": r["best_epoch"],
                         "best_val": r["best_val"], "test_mse": mse(r["model"], Xte)})
    seeds = pd.DataFrame(rows)
    seeds.to_csv(out / "seed_robustness.csv", index=False)
    agg = seeds.groupby("d")["test_mse"].agg(["mean", "std", "min", "max"])
    log(agg.round(5).to_string())
    piv = seeds.pivot(index="seed", columns="d", values="test_mse")
    monotone = int(((piv[2] > piv[8]) & (piv[8] > piv[16])).sum())
    log(f"seeds where test MSE strictly falls 2 -> 8 -> 16: {monotone} / {len(piv)}")
    return seeds, agg, monotone, len(piv)
