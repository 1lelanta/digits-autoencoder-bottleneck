#!/usr/bin/env python3
"""
How small can the representation be?  Fully connected autoencoders on 8x8 digits.

    python run.py

Stages (see protocol.py): data check -> pilot (train + validation only) -> freeze setup ->
final runs d in {2, 8, 16} -> test evaluation -> failure analysis -> supplementary checks.
Code lives in the autoencoder/ package: config.py constants | data.py loading |
model.py network + training | protocol.py the stages | plots.py figures.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from autoencoder import plots
from autoencoder.config import DIMS, SEED
from autoencoder.data import load_and_verify, split_arrays
from autoencoder.protocol import (analyse_failures, evaluate_test, freeze_config, pick_fixed_ids, run_baselines,
                      run_final, run_pilot, seed_check)

REF_TAGS = ["reference (smallest ID)", "reference (2nd smallest ID)", "d=2 worst #1", "d=2 worst #2"]


class Tee:
    """Print to the console and to results/run_log.txt."""

    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s)
        self.f.write(s + "\n")
        self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/digits_autoencoder.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Tee(out / "run_log.txt")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plots.style()
    t0 = time.time()
    log(f"python {sys.version.split()[0]} | torch {torch.__version__} | numpy {np.__version__} "
        f"| pandas {pd.__version__} | matplotlib {matplotlib.__version__}")

    # 0. data (the test split is loaded only after the setup is frozen)
    df, info = load_and_verify(args.data)
    log("data check passed:", json.dumps(info))
    plots.fig_samples(df, out)
    _, Xtr = split_arrays(df, "train")
    _, Xva = split_arrays(df, "validation")

    # 1-2. pilot and freeze
    hidden, lr = run_pilot(Xtr, Xva, out, log)
    frozen = freeze_config(hidden, lr, out, log)

    # 3. final runs
    runs = run_final(hidden, lr, Xtr, Xva, out, log)
    plots.fig_curves(runs, out)

    # 4. test evaluation
    ids_te, Xte = split_arrays(df, "test")
    ev = evaluate_test(runs, Xte, ids_te, log)
    mean_img, pca, pca_pi = run_baselines(Xtr, Xte, log)
    ref_ids, worst2, extra_ids = pick_fixed_ids(ev, ids_te, log)
    fixed = ref_ids + worst2
    plots.fig_recon(fixed, REF_TAGS, ev["X_by_id"], ev["recon"], ev["per_img"], out / "reconstructions.png",
                    "Same four held-out images for every model (grayscale range 0-1)")
    plots.fig_failure_maps(worst2, ev["X_by_id"], ev["recon"], ev["per_img"], out)
    plots.fig_recon(extra_ids, [f"random draw {i + 1}" for i in range(8)], ev["X_by_id"], ev["recon"],
                    ev["per_img"], out / "reconstructions_extra.png", "Eight randomly drawn test images (seed 42)")
    plots.fig_per_image(ev["per_img_arr"], out)
    failures, summary, spearman_ink = analyse_failures(ev, fixed, ids_te, log)
    pd.DataFrame({"sample_id": ids_te, **{f"mse_d{d}": ev["per_img_arr"][d] for d in DIMS},
                  **{f"mse_pca{d}": pca_pi[d] for d in DIMS}}).to_csv(out / "per_image_test_mse.csv", index=False)

    # 5. supplementary seeds
    seeds, agg, monotone, n_seeds = seed_check(hidden, lr, Xtr, Xva, Xte, out, log)
    plots.fig_test_mse(ev["test_mse"], ev["params"], seeds[seeds["seed"] != SEED], pca, out)

    runs_out = {str(d): {"params": ev["params"][d], "best_epoch": runs[d]["best_epoch"],
                         "best_val_mse": runs[d]["best_val"], "final_epoch_val_mse": runs[d]["val"][-1],
                         "final_epoch_train_mse": runs[d]["train"][-1], "test_mse": ev["test_mse"][d]}
                for d in DIMS}
    results = {"frozen_config": frozen, "data_check": info, "by_dim": runs_out,
               "baselines": {"train_mean_image_test_mse": mean_img, "pca_test_mse": {str(d): pca[d] for d in DIMS}},
               "fixed_ids": {"reference": ref_ids, "d2_worst_two": worst2, "extra_random": extra_ids},
               "failure_cases": failures, "per_image_summary": {str(k): v for k, v in summary.items()},
               "spearman_ink_vs_d2_error": spearman_ink,
               "seed_summary": {str(d): agg.loc[d].to_dict() for d in DIMS},
               "seeds_monotone": monotone, "n_seeds": n_seeds}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    log(f"\ndone in {time.time() - t0:.0f}s -> {out}/")


if __name__ == "__main__":
    main()
