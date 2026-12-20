"""Autoencoder, training loop with best-validation checkpointing, and the PCA reference."""
import copy
import random

import numpy as np
import torch
from torch import nn

from .config import BATCH, EPOCHS, SEED


class AutoEncoder(nn.Module):
    """64 -> h -> d  |  d -> h -> 64.  ReLU between layers, linear code, sigmoid output."""

    def __init__(self, d, hidden):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, d))
        self.decoder = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 64),
                                     nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def mse(model, X):
    model.eval()
    return float(((model(X) - X) ** 2).mean())


def train_one(d, hidden, lr, Xtr, Xva, seed=SEED, epochs=EPOCHS, batch=BATCH):
    """Train from scratch; return per-epoch curves and the best-validation checkpoint."""
    set_seed(seed)
    model = AutoEncoder(d, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    shuffle_rng = torch.Generator().manual_seed(seed)  # same shuffle policy for every model
    train_curve, val_curve, states = [], [], []
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(Xtr), generator=shuffle_rng)
        for i in range(0, len(Xtr), batch):
            xb = Xtr[order[i:i + batch]]
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        # Train and validation loss use the same definition: eval-mode MSE over the full split.
        train_curve.append(mse(model, Xtr))
        val_curve.append(mse(model, Xva))
        states.append(copy.deepcopy(model.state_dict()))
    best = int(np.argmin(val_curve))  # np.argmin returns the EARLIEST minimum -> tie rule
    best_model = AutoEncoder(d, hidden)
    best_model.load_state_dict(states[best])
    best_model.eval()
    return {"d": d, "hidden": hidden, "lr": lr, "seed": seed, "params": n_params(model),
            "train": train_curve, "val": val_curve, "best_epoch": best + 1,
            "best_val": val_curve[best], "model": best_model}


def pca_baseline(Xtr, Xte, d):
    """Linear reference fitted on train only: per-image MSE of the top-d principal components."""
    mu = Xtr.mean(0, keepdim=True)
    _, _, Vt = torch.linalg.svd(Xtr - mu, full_matrices=False)
    V = Vt[:d]
    rec = mu + ((Xte - mu) @ V.T) @ V
    return ((rec - Xte) ** 2).mean(1).numpy()
