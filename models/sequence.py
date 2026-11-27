"""M5: small sequence model on the raw first T steps (Task 04, Rasha).

Reads the readings step by step (`features.build.load_prefix`, the same channels as every other model), so it can
use the order of the steps, which the summary features throw away.

Two architectures are searched by Optuna with their settings:
    cnn   two 1D convolutions (same padding) + ReLU, then average- and max-pooling over time, dropout, linear
    gru   one GRU layer; the last hidden state and the mean over time, dropout, linear
Inputs are standardised per channel with the training rows' mean and spread (fitted inside the fold) and may be
downsampled in time (stride). Trained with Adam on the binary cross-entropy for a fixed number of epochs (no early
stopping, so nothing outside the training rows is looked at). Class balance (E8) is one of the searched settings:
none, class weights, or undersampling the majority class; no synthetic samples.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

SEED = 490
BATCH = 64


def suggest(trial, dataset: str) -> dict:
    arch = trial.suggest_categorical("arch", ["cnn", "gru"])
    p = {"arch": arch,
         "stride": trial.suggest_categorical("stride", [1, 2] if dataset == "robomimic" else [2, 4]),
         "hidden": trial.suggest_categorical("hidden", [16, 32, 64]),
         "dropout": trial.suggest_float("dropout", 0.0, 0.5),
         "lr": trial.suggest_float("lr", 1e-3, 1e-2, log=True),
         "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
         "epochs": trial.suggest_categorical("epochs", [15, 30, 60]),
         "balance": trial.suggest_categorical("balance", ["none", "weights", "undersample"])}
    if arch == "cnn":
        p["kernel"] = trial.suggest_categorical("kernel", [3, 5, 7])
    return p


class Net(nn.Module):
    def __init__(self, c_in: int, p: dict):
        super().__init__()
        self.arch, h = p["arch"], p["hidden"]
        if self.arch == "cnn":
            k = p["kernel"]
            self.body = nn.Sequential(nn.Conv1d(c_in, h, k, padding=k // 2), nn.ReLU(),
                                      nn.Conv1d(h, h, k, padding=k // 2), nn.ReLU())
        else:
            self.body = nn.GRU(c_in, h, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(p["dropout"]), nn.Linear(2 * h, 1))

    def forward(self, x):                                # x: batch x T x C
        if self.arch == "cnn":
            z = self.body(x.transpose(1, 2))             # batch x h x T
            z = torch.cat([z.mean(2), z.amax(2)], 1)
        else:
            out, last = self.body(x)
            z = torch.cat([last[-1], out.mean(1)], 1)
        return self.head(z).squeeze(1)


class Sequence:
    def __init__(self, p: dict):
        self.p = p

    def _prep(self, X):
        Z = (X[:, ::self.p["stride"]] - self.mu) / self.sd
        return torch.as_tensor(np.clip(Z, -50, 50), dtype=torch.float32)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Sequence":
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        p = self.p
        if p["balance"] == "undersample":
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            major, minor = (pos, neg) if len(pos) > len(neg) else (neg, pos)
            keep = np.sort(np.concatenate([minor, rng.choice(major, size=len(minor), replace=False)]))
            X, y = X[keep], y[keep]
        Xs = X[:, ::p["stride"]]
        self.mu = Xs.mean((0, 1))
        self.sd = Xs.std((0, 1)) + 1e-8
        xt, yt = self._prep(X), torch.as_tensor(y, dtype=torch.float32)
        pw = (len(y) - y.sum()) / max(y.sum(), 1) if p["balance"] == "weights" else 1.0
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pw)))
        self.net = Net(X.shape[2], p)
        opt = torch.optim.Adam(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        self.net.train()
        for _ in range(p["epochs"]):
            order = rng.permutation(len(y))
            for i in range(0, len(y), BATCH):
                b = order[i:i + BATCH]
                opt.zero_grad()
                loss_fn(self.net(xt[b]), yt[b]).backward()
                opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def score(self, X: np.ndarray) -> np.ndarray:
        """Failure probability from the network (higher = more likely to fail); rows are scored independently
        (no batch statistics: no batch norm, dropout off)."""
        return torch.sigmoid(self.net(self._prep(X))).numpy().astype(float)
