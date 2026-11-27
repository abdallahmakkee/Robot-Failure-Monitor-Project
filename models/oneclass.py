"""M4: one-class model on the shared summary features (Task 04, Rasha).

Fitted on training **successes only**: it learns what a normal attempt looks like, and scores how far an attempt
is from that. Failures in the training folds are never fitted on; they are used only to choose the settings
(validation detection), exactly as for every other model.

Three ways to measure "far from typical successes" are searched by Optuna, with their settings:
    iforest      isolation forest; score = minus sklearn's score_samples (higher = more unusual)
    knn          mean distance to the k nearest training successes, optionally after PCA
    mahalanobis  distance from the success mean with a Ledoit-Wolf (shrunk) covariance, optionally after PCA
Features are standardised with the training successes' mean and spread first (fitted inside the fold).
"""
from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 490


def suggest(trial) -> dict:
    method = trial.suggest_categorical("method", ["iforest", "knn", "mahalanobis"])
    if method == "iforest":
        return {"method": method,
                "n_estimators": trial.suggest_categorical("n_estimators", [100, 200, 400]),
                "max_samples": trial.suggest_categorical("max_samples", [64, 128, 256]),
                "max_features": trial.suggest_categorical("max_features", [0.3, 0.6, 1.0])}
    p = {"method": method, "pca": trial.suggest_categorical(f"{method}_pca", [0, 0.9, 0.99])}
    if method == "knn":
        p["k"] = trial.suggest_int("k", 1, 50, log=True)
    return p


class OneClass:
    def __init__(self, p: dict):
        self.p = p

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OneClass":
        S = X[y == 0]                                   # successes only
        self.scaler = StandardScaler().fit(S)
        Z = np.clip(self.scaler.transform(S), -50, 50)
        m = self.p["method"]
        self.pca = None
        if m != "iforest" and self.p.get("pca"):
            self.pca = PCA(n_components=self.p["pca"], svd_solver="full", random_state=SEED).fit(Z)
            Z = self.pca.transform(Z)
        if m == "iforest":
            self.model = IsolationForest(n_estimators=self.p["n_estimators"],
                                         max_samples=min(self.p["max_samples"], len(Z)),
                                         max_features=self.p["max_features"], random_state=SEED, n_jobs=1).fit(Z)
        elif m == "knn":
            self.k = min(self.p["k"], len(Z))
            self.model = NearestNeighbors(n_neighbors=self.k).fit(Z)
        else:
            lw = LedoitWolf().fit(Z)
            self.mu, self.prec = lw.location_, lw.precision_
        return self

    def _z(self, X):
        Z = np.clip(self.scaler.transform(X), -50, 50)
        return self.pca.transform(Z) if self.pca is not None else Z

    def score(self, X: np.ndarray) -> np.ndarray:
        """Higher = further from the training successes = more likely to fail. One row's score uses only that
        row's features and the fitted model."""
        Z = self._z(X)
        m = self.p["method"]
        if m == "iforest":
            return -self.model.score_samples(Z)
        if m == "knn":
            return self.model.kneighbors(Z, n_neighbors=self.k)[0].mean(1)
        d = Z - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.prec, d).clip(0))
