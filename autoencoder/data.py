"""Loading and verifying digits_autoencoder.csv."""
import numpy as np
import pandas as pd
import torch

from .config import EXPECTED, PIXELS


def load_and_verify(path):
    """Read the CSV and assert every property the brief promises. Returns (df, info)."""
    df = pd.read_csv(path)
    assert list(df.columns) == ["sample_id", "split"] + PIXELS, "unexpected columns / order" """ checks existence of every column"""
    assert len(df) == sum(EXPECTED.values()), f"expected 1797 rows, got {len(df)}"
    counts = df["split"].value_counts().to_dict()
    assert counts == EXPECTED, f"split counts {counts} != {EXPECTED}"
    assert df["sample_id"].is_unique, "duplicate sample_id"
    assert not df[PIXELS].isna().any().any(), "missing pixel values"
    raw = df[PIXELS].to_numpy()
    assert np.array_equal(raw, np.round(raw)), "pixels must be integers"
    lo, hi = int(raw.min()), int(raw.max())
    assert 0 <= lo and hi <= 16, f"pixel range {lo}..{hi} outside 0..16"
    info = {"rows": len(df), "split_counts": counts, "pixel_min": lo, "pixel_max": hi,
            "n_unique_ids": int(df["sample_id"].nunique())}
    return df, info


def split_arrays(df, name):
    """Return (sample_ids, X) for one split; X is float32 [N, 64] scaled to [0, 1]."""
    part = df[df["split"] == name]
    X = torch.tensor(part[PIXELS].to_numpy(dtype=np.float32) / 16.0)
    return part["sample_id"].to_numpy(), X
