"""'Why this paper?' explanations from the frozen model snapshot of a digest."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np

from ..db import blob_to_vec
from ..features.transform import FeatureTransform


@dataclass
class Explanation:
    reasons: list[tuple[str, float]]    # (human label, contribution to mu^T x), strongest positive first
    similar_title: str | None           # most similar paper liked before this digest
    similarity: float | None


Groups = list[tuple[str, slice | list[int]]]


def feature_groups(ft: FeatureTransform) -> Groups:
    """Human-readable groups of feature columns (a category's primary + listed columns form one group)."""
    ix = ft.index
    return ([("topic match", ft.pcs)]
            + [(cat, [ix[f"primary:{cat}"], ix[f"listed:{cat}"]]) for cat in ft.categories]
            + [(label, [ix[name]]) for label, name in (
                ("venue mentioned", "venue"), ("code link", "code"), ("cross-listed", "log_crosslists"),
                ("author count", "log_authors"), ("author you liked", "liked_author"))])


def explain_digest(conn: sqlite3.Connection, digest_no: int, groups: Groups,
                   only: str | None = None) -> dict[str, Explanation]:
    """Explanations for every paper of a digest, or just for paper `only` (a vote updates one card)."""
    snap = conn.execute(
        "SELECT s.mu, s.n_labels FROM digests d JOIN model_snapshots s ON s.id = d.snapshot_id WHERE d.digest_no = ?",
        (digest_no,),
    ).fetchone()
    if snap is None or snap["n_labels"] == 0:
        return {}
    mu = np.frombuffer(snap["mu"], dtype=np.float64)
    items = conn.execute(
        """SELECT i.paper_id, i.x, e.vec FROM impressions i JOIN embeddings e ON e.paper_id = i.paper_id
           WHERE i.digest_no = ? AND (? IS NULL OR i.paper_id = ?)""", (digest_no, only, only)).fetchall()
    liked = conn.execute(
        """SELECT p.title, e.vec FROM current_feedback f JOIN papers p ON p.id = f.paper_id
           JOIN embeddings e ON e.paper_id = p.id WHERE f.label = 1 AND f.digest_no < ?""", (digest_no,)).fetchall()
    liked_emb = np.vstack([blob_to_vec(r["vec"]) for r in liked]) if liked else None
    liked_titles = [r["title"] for r in liked]
    return {it["paper_id"]: explain_one(mu, blob_to_vec(it["x"]), blob_to_vec(it["vec"]), groups, liked_emb, liked_titles)
            for it in items}


def explain_one(mu: np.ndarray, x: np.ndarray, emb: np.ndarray, groups: Groups, liked_emb: np.ndarray | None,
                liked_titles: list[str]) -> Explanation:
    """Pure part: top positive feature-group contributions + most similar previously liked paper."""
    contrib = np.asarray(x, dtype=np.float64) * mu
    reasons = sorted(((name, float(contrib[idx].sum())) for name, idx in groups), key=lambda t: -t[1])
    reasons = [(n, v) for n, v in reasons if v > 0.05][:2]
    if liked_emb is None or not liked_titles:
        return Explanation(reasons, None, None)
    sims = liked_emb @ emb
    j = int(np.argmax(sims))
    return Explanation(reasons, liked_titles[j], float(sims[j]))
