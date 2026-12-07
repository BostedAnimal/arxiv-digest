"""Baseline replay on the logged votes.

For every digest t, each ranker is trained only on the votes from digests before t (the same
feature vectors the live model saw) and scores the papers that were rated in digest t.
Caveat (stated in the report): the rated papers were chosen by *our* policy, so this compares
scoring models on our data. It cannot show the benefit of exploration; the simulation can.
"""

from __future__ import annotations

import sqlite3

import numpy as np

from ..config import Settings
from ..features.transform import FeatureTransform
from ..rank.digest import training_data
from ..rank.model import BayesLinear
from .metrics import NAN, auc, precision_at_k, rank_by

RANKERS = {
    "bayes_mean": "Ours: Bayesian linear (posterior mean, no Thompson draw)",
    "logistic": "Logistic regression (greedy, no exploration)",
    "topic_only": "Ours without category/metadata/author features",
    "metadata": "Metadata rule, no learning (venue + code + cross-lists)",
    "random": "Random order",
}


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 25) -> np.ndarray:
    """L2-regularised logistic regression by Newton's method (IRLS); y in {-1, +1}."""
    d = X.shape[1]
    w = np.zeros(d)
    if len(X) == 0:
        return w
    t = (y > 0).astype(float)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        grad = X.T @ (p - t) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(d)
        step = np.linalg.solve(H, grad)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def _topic_columns(ft: FeatureTransform) -> list[int]:
    return list(range(ft.dim)[ft.pcs]) + [ft.index["bias"]]


def replay(conn: sqlite3.Connection, settings: Settings, ft: FeatureTransform, n_random: int = 200) -> dict[str, list[dict]]:
    topic, ix = _topic_columns(ft), ft.index
    rng = np.random.default_rng(0)
    out: dict[str, list[dict]] = {k: [] for k in RANKERS}
    for (digest_no,) in conn.execute("SELECT digest_no FROM digests ORDER BY digest_no").fetchall():
        Xt, yt = training_data(conn, ft.dim, digest_no=digest_no)
        if len(yt) == 0:
            continue
        X, y = training_data(conn, ft.dim, before_digest=digest_no)
        scores = {
            "bayes_mean": Xt @ BayesLinear.fit(X, y, settings.prior_var, settings.noise_var).mean,
            "logistic": Xt @ fit_logistic(X, y),
            "topic_only": Xt[:, topic] @ BayesLinear.fit(X[:, topic], y, settings.prior_var, settings.noise_var).mean,
            "metadata": Xt[:, ix["venue"]] + Xt[:, ix["code"]] + 0.5 * Xt[:, ix["log_crosslists"]],
        }
        for name, s in scores.items():
            out[name].append({"digest_no": digest_no, "n": len(yt), "train_n": len(y),
                              "auc": auc(s, yt), "p_at_10": precision_at_k(rank_by(s, yt), 10)})
        # Random ranker: average over many random orders.
        aucs, p10s = [], []
        for _ in range(n_random):
            s = rng.random(len(yt))
            aucs.append(auc(s, yt))
            p10s.append(precision_at_k(rank_by(s, yt), 10))
        out["random"].append({"digest_no": digest_no, "n": len(yt), "train_n": len(y),
                              "auc": float(np.nanmean(aucs)) if not all(np.isnan(aucs)) else NAN,
                              "p_at_10": float(np.mean(p10s))})
    return out
