"""Simulated-user experiment: runs the *real* digest pipeline against synthetic users.

Why: before spending two real weeks, check that (1) the ranking actually improves with this
cold start and these settings, (2) whether Thompson sampling beats greedy and random (within 10 digests it
tied greedy), and (3) the
evaluation code recovers the truth (logged metrics vs ground truth).

A simulated user has K hidden "interest centres" (papers picked at random). They like a paper
iff its embedding is close enough to one of the centres; the threshold is set so that a
`base_rate` share of all papers is liked. Votes are flipped with probability `noise`.
Because every paper's true label is known, we can also measure ranking quality on the whole
pool, not just on what was shown.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np

from ..config import Settings
from ..db import blob_to_vec, connect
from ..features.transform import get_or_fit_transform, load_papers
from ..rank.digest import build_digest, digest_items, feature_matrix, liked_authors, record_vote
from .metrics import auc, main_slot, mean_ci, precision_at_k
from .prequential import digest_metrics

POLICIES = ("thompson", "greedy", "random")


@dataclass
class SimUser:
    centers: np.ndarray
    tau: float
    noise: float

    def truth(self, emb: np.ndarray) -> np.ndarray:
        return (emb @ self.centers.T).max(axis=1) >= self.tau


def make_user(emb_all: np.ndarray, rng: np.random.Generator, k: int, base_rate: float, noise: float) -> SimUser:
    centers = emb_all[rng.choice(len(emb_all), size=k, replace=False)]
    sims = (emb_all @ centers.T).max(axis=1)
    return SimUser(centers, float(np.quantile(sims, 1 - base_rate)), noise)


def _world(source: sqlite3.Connection, n_days: int, seed: int) -> tuple[sqlite3.Connection, list[str]]:
    """In-memory copy of the source DB with all digest/vote state removed and n_days announcement days."""
    mem = sqlite3.connect(":memory:")
    source.backup(mem)
    mem.row_factory = sqlite3.Row
    mem.execute("PRAGMA foreign_keys = ON")
    mem.executescript("""DELETE FROM clicks; DELETE FROM feedback_events; DELETE FROM impressions;
                         DELETE FROM digests; DELETE FROM model_snapshots;
                         DELETE FROM meta WHERE key = 'first_announce_date'; DELETE FROM feature_transform;""")
    days = [r[0] for r in mem.execute(
        """SELECT announce_date FROM papers p JOIN embeddings e ON e.paper_id = p.id
           GROUP BY announce_date HAVING COUNT(*) >= 100 ORDER BY announce_date""")]
    if len(days) < n_days:
        # Not enough real announcement days: deal all papers into n_days pseudo-days.
        ids = [r[0] for r in mem.execute("SELECT paper_id FROM embeddings ORDER BY paper_id")]
        rng = np.random.default_rng(seed)
        rng.shuffle(ids)
        start = date(2001, 1, 1)
        pseudo = [(start + timedelta(days=i)).isoformat() for i in range(n_days)]
        mem.executemany("UPDATE papers SET announce_date = ? WHERE id = ?",
                        [(pseudo[i % n_days], pid) for i, pid in enumerate(ids)])
        days = pseudo
    return mem, days[-n_days:]


def run_one(source: sqlite3.Connection, settings: Settings, policy: str, user_seed: int, n_days: int,
            k_centers: int = 3, base_rate: float = 0.05, noise: float = 0.05) -> list[dict]:
    conn, days = _world(source, n_days, seed=user_seed)
    s = replace(settings, policy=policy)
    ft = get_or_fit_transform(conn, s.categories, s.pca_dim, log=lambda *_: None, whiten=s.pca_whiten)
    _, emb_all = load_papers(conn)
    user = make_user(emb_all, np.random.default_rng(user_seed), k_centers, base_rate, noise)
    vote_rng = np.random.default_rng(user_seed + 10_000)
    out = []
    for i, day in enumerate(days):
        rows, emb = load_papers(conn, "p.announce_date = ?", (day,))
        truth = dict(zip([r["id"] for r in rows], user.truth(emb)))
        X = feature_matrix(rows, emb, ft, liked_authors(conn))
        no = build_digest(conn, s, day, date.fromisoformat(day), rng_seed=user_seed * 1000 + i, log=lambda *_: None)
        snap = conn.execute("SELECT d.kind, s.mu, s.n_labels FROM digests d JOIN model_snapshots s "
                            "ON s.id = d.snapshot_id WHERE d.digest_no = ?", (no,)).fetchone()
        mu = np.frombuffer(snap["mu"], dtype=np.float64)
        items = digest_items(conn, no)
        ranked_truth = [1 if truth[r["id"]] else -1 for r in items if r["slot_type"] == main_slot(snap["kind"])]
        out.append({
            "digest": i + 1, "policy": policy, "user": user_seed, "pool": len(rows),
            "pool_base_rate": float(np.mean(list(truth.values()))),
            "true_p10": precision_at_k(ranked_truth, 10),
            "shown_liked": int(sum(truth[r["id"]] for r in items)),
            "pool_auc": auc(X @ mu, [1 if truth[r["id"]] else -1 for r in rows]),
            "labels_before": snap["n_labels"],
        })
        for r in items:  # the simulated user rates everything shown
            y = 1 if truth[r["id"]] else -1
            if vote_rng.random() < noise:
                y = -y
            record_vote(conn, no, r["id"], y)
    logged = digest_metrics(conn)
    for o, m in zip(out, logged):
        o["logged_p10"] = m["p_at_10"]
        o["trace_cov"] = m["trace_cov"]
    conn.close()
    return out


def run_experiment(settings: Settings, n_users: int = 6, n_days: int = 10, policies=POLICIES,
                   prior_vars: tuple[float, ...] = (), log=print, **user_kw) -> dict:
    source = connect(settings.db_path)
    runs: list[dict] = []
    for u in range(n_users):
        for p in policies:
            runs += run_one(source, settings, p, user_seed=u + 1, n_days=n_days, **user_kw)
        log(f"  simulated user {u + 1}/{n_users}")
    sweep = []
    for pv in prior_vars:
        rs = []
        for u in range(n_users):
            rs += run_one(source, replace(settings, prior_var=pv), "thompson", user_seed=u + 1, n_days=n_days, **user_kw)
        late = [r["true_p10"] for r in rs if r["digest"] > n_days // 2]
        sweep.append({"prior_var": pv, "late_true_p10": mean_ci(late),
                      "late_pool_auc": mean_ci([r["pool_auc"] for r in rs if r["digest"] > n_days // 2])})
        log(f"  prior_var {pv}: late true P@10 {sweep[-1]['late_true_p10'][0]:.2f}")
    source.close()
    summary = {}
    for p in policies:
        summary[p] = []
        for i in range(1, n_days + 1):
            rs = [r for r in runs if r["policy"] == p and r["digest"] == i]
            summary[p].append({k: mean_ci([r[k] for r in rs]) for k in
                               ("true_p10", "logged_p10", "shown_liked", "pool_auc", "trace_cov", "labels_before",
                                "pool_base_rate")})
    return {"settings": {"n_users": n_users, "n_days": n_days, **user_kw,
                         "prior_var": settings.prior_var, "noise_var": settings.noise_var,
                         "digest_size": settings.digest_size, "day1_size": settings.day1_size},
            "runs": runs, "summary": summary, "sweep": sweep}
