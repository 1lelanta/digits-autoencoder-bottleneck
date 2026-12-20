"""Fixed protocol constants (from the assignment brief) and plotting colours."""

SEED = 42
EPOCHS = 30
BATCH = 64
DIMS = (2, 8, 16)
EXPECTED = {"train": 1257, "validation": 270, "test": 270}
PIXELS = [f"pixel_{i:02d}" for i in range(64)]

# Pilot grid (validation loss only). Hidden width and learning rate are the only knobs.
PILOT_HIDDEN = (32, 64, 128)
PILOT_LR = (1e-3, 3e-3, 1e-2, 3e-2)

# Supplementary seeds (never used for any choice)
EXTRA_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8)

COLORS = {2: "#D1495B", 8: "#EDAE49", 16: "#00798C"}
