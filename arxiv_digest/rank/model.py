"""Bayesian linear regression with Thompson sampling (linear Thompson sampling).

Belief over weights:  w ~ N(mu, Sigma), prior N(0, prior_var * I).
Observation model:    y = w^T x + eps,  eps ~ N(0, noise_var),  y = +1 (thumbs up) / -1 (thumbs down).

Kept in information form: A = Sigma^-1, b = Sigma^-1 mu. A vote is an exact rank-1 update
    A += x x^T / noise_var,   b += y x / noise_var
and an undo is the exact inverse of that update. mu = A^-1 b, Sigma = A^-1.

Ranking:  exploit = sort by mu^T x;  explore = sort by w~^T x with one draw w~ ~ N(mu, Sigma).
Directions of feature space that have been rated a lot have small variance, so the draw
barely moves them; unexplored directions vary a lot, so papers there sometimes win the draw.
"""

from __future__ import annotations

import numpy as np


class BayesLinear:
    def __init__(self, dim: int, prior_var: float, noise_var: float):
        self.dim = dim
        self.noise_var = noise_var
        self.A = np.eye(dim) / prior_var
        self.b = np.zeros(dim)
        self.n = 0

    # --- learning -------------------------------------------------------------
    def update(self, x: np.ndarray, y: float) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.A += np.outer(x, x) / self.noise_var
        self.b += y * x / self.noise_var
        self.n += 1

    def downdate(self, x: np.ndarray, y: float) -> None:
        """Exactly undo a previous update(x, y)."""
        x = np.asarray(x, dtype=np.float64)
        self.A -= np.outer(x, x) / self.noise_var
        self.b -= y * x / self.noise_var
        self.n -= 1

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, prior_var: float, noise_var: float) -> "BayesLinear":
        """Posterior after all rows of X (shape (n, dim); n may be 0)."""
        X = np.asarray(X, dtype=np.float64)
        m = cls(X.shape[1], prior_var, noise_var)
        if len(X):
            m.A += X.T @ X / noise_var
            m.b += X.T @ np.asarray(y, dtype=np.float64) / noise_var
            m.n = len(X)
        return m

    # --- posterior ------------------------------------------------------------
    @property
    def mean(self) -> np.ndarray:
        return np.linalg.solve(self.A, self.b)

    @property
    def cov(self) -> np.ndarray:
        c = np.linalg.inv(self.A)
        return (c + c.T) / 2

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """One Thompson draw w~ ~ N(mu, Sigma)."""
        L = np.linalg.cholesky(self.cov)
        return self.mean + L @ rng.standard_normal(self.dim)
