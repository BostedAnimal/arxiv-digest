"""Ranking metrics on binary feedback (+1 = thumbs up, -1 = thumbs down) and bootstrap intervals.

All functions take labels in *display order* (rank 1 first) unless they take scores.
Unrated items must be removed by the caller. A metric that is undefined returns NaN.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

NAN = float("nan")


def precision_at_k(labels_in_rank_order: Sequence[int], k: int) -> float:
    """Share of thumbs up among the first k rated items."""
    top = list(labels_in_rank_order)[:k]
    return sum(l == 1 for l in top) / len(top) if top else NAN


def ndcg_at_k(labels_in_rank_order: Sequence[int], k: int) -> float:
    """Binary-gain nDCG@k over rated items: 1.0 = all thumbs up ranked above all thumbs down."""
    gains = [1.0 if l == 1 else 0.0 for l in labels_in_rank_order]
    ideal = sorted(gains, reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    if idcg == 0:
        return NAN
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k])) / idcg


def auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """P(score of a random thumbs-up paper > score of a random thumbs-down paper); ties count 1/2."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels)
    pos, neg = s[y == 1], s[y != 1]
    if len(pos) == 0 or len(neg) == 0:
        return NAN
    # Mann-Whitney U via average ranks (handles ties).
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    u = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def rank_by(scores: Sequence[float], labels: Sequence[int]) -> list[int]:
    """Labels reordered by descending score (stable)."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    return [list(labels)[i] for i in order]


def bootstrap_ci(values: Sequence, stat: Callable[[np.ndarray], float], n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and percentile bootstrap interval of `stat` over resampled `values`."""
    v = np.asarray(values)
    if len(v) == 0:
        return NAN, NAN, NAN
    point = float(stat(v))
    rng = np.random.default_rng(seed)
    boots = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)], dtype=float)
    boots = boots[~np.isnan(boots)]
    if len(boots) == 0:
        return point, NAN, NAN
    return point, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def mean_ci(values: Sequence[float], z: float = 1.96) -> tuple[float, float, float]:
    """Mean with a normal-approximation 95% interval (used across simulated users)."""
    v = np.asarray([x for x in values if not math.isnan(x)], dtype=float)
    if len(v) == 0:
        return NAN, NAN, NAN
    if len(v) == 1:
        return float(v[0]), NAN, NAN
    m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))
    return m, m - z * se, m + z * se


def up_rate(labels: Sequence[int]) -> float:
    labels = list(labels)
    return sum(l == 1 for l in labels) / len(labels) if labels else NAN


def main_slot(kind: str) -> str:
    """The slot type whose order is evaluated as 'the ranking' (random papers in the cold-start digest)."""
    return "random" if kind == "random" else "exploit"


def slot_rates(shown: Sequence[tuple[str, int | None]], kind: str) -> dict:
    """Live-stats numbers from (slot type, label or None) in display order (web app and demo).

    P@10 is over the first 10 *rated* items of the main slot, the same definition as the report.
    Each value is (rate, number of rated papers it is based on), or (None, 0).
    """
    def rated(slot: str) -> list[int]:
        return [l for sl, l in shown if sl == slot and l]

    def rate(labels: list[int]) -> tuple[float | None, int]:
        return (up_rate(labels), len(labels)) if labels else (None, 0)

    top = rated(main_slot(kind))[:10]
    return {"p_at_10": rate(top), "by_slot": {k: rate(rated(k)) for k in ("exploit", "explore", "random")}}
