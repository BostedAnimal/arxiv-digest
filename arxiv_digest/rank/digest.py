"""Which digest to show today, and how to build it.

Rules (see PLAN.md, section 5b):
- One arXiv announcement day per digest, served oldest-first.
- At most one *new* digest per local calendar day; starting again the same day reopens it.
- Only announcement days strictly before today's UTC date are eligible (the day is complete).
- Digest 1 = `day1_size` papers drawn uniformly at random (pure cold start, unbiased baseline).
- Later digests = exploit (posterior mean) + explore (Thompson draw) + random slots.
"""

from __future__ import annotations

import secrets
import sqlite3
from dataclasses import dataclass
from datetime import date

import numpy as np

from ..config import Settings
from ..db import blob_to_vec, get_meta, set_meta, utcnow_iso, vec_to_blob
from ..features.transform import (FeatureTransform, get_or_fit_transform, load_papers, meta_matrix,
                                  split_authors)
from .model import BayesLinear


# --- state derived from the logs ----------------------------------------------------

def training_data(conn: sqlite3.Connection, dim: int, before_digest: int | None = None,
                  digest_no: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Current labels with the exact feature vectors shown at impression time.

    All digests by default; only digests before `before_digest`, or only digest `digest_no`.
    """
    rows = conn.execute(
        """SELECT i.x, f.label FROM current_feedback f
           JOIN impressions i ON i.digest_no = f.digest_no AND i.paper_id = f.paper_id
           WHERE (? IS NULL OR f.digest_no < ?) AND (? IS NULL OR f.digest_no = ?)
           ORDER BY f.digest_no, f.paper_id""", (before_digest, before_digest, digest_no, digest_no)).fetchall()
    if not rows:
        return np.zeros((0, dim)), np.zeros(0)
    return np.vstack([blob_to_vec(r["x"]) for r in rows]).astype(np.float64), np.array([r["label"] for r in rows], float)


def liked_authors(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT p.authors FROM current_feedback f JOIN papers p ON p.id = f.paper_id WHERE f.label = 1"
    ).fetchall()
    return {a for r in rows for a in split_authors(r["authors"])}


def current_model(conn: sqlite3.Connection, settings: Settings, dim: int) -> BayesLinear:
    X, y = training_data(conn, dim)
    return BayesLinear.fit(X, y, settings.prior_var, settings.noise_var)


def feature_matrix(rows: list[sqlite3.Row], emb: np.ndarray, ft: FeatureTransform, liked: set[str]) -> np.ndarray:
    liked_flag = np.array([1.0 if liked & set(split_authors(r["authors"])) else 0.0 for r in rows])
    return ft.transform(emb, meta_matrix(rows), [r["categories"] for r in rows], liked_flag)


# --- which day comes next -------------------------------------------------------------

def backlog_days(conn: sqlite3.Connection, today_utc: date) -> list[str]:
    """Complete announcement days that have no digest yet, oldest first.

    A day is complete when it is before today's UTC date and, once harvesting has started, the
    harvester has fully harvested it (meta `complete_through`, see ingest.oai.harvest). A failed or
    half-finished harvest (pages are committed one by one) never turns a partial day into a digest.
    """
    first = get_meta(conn, "first_announce_date")
    rows = conn.execute(
        """SELECT DISTINCT p.announce_date AS d FROM papers p JOIN embeddings e ON e.paper_id = p.id
           WHERE p.announce_date < ? AND p.announce_date NOT IN (SELECT announce_date FROM digests)
           ORDER BY d""",
        (today_utc.isoformat(),),
    ).fetchall()
    days = [r["d"] for r in rows]
    through = get_meta(conn, "complete_through")
    if through is not None:
        days = [d for d in days if d <= through]
    elif conn.execute("SELECT 1 FROM harvest_runs LIMIT 1").fetchone():
        return []  # harvesting started but has never fully succeeded
    if first is None:
        # Very first digest: start with the most recent complete day; older days only feed the PCA fit.
        return days[-1:]
    return [d for d in days if d >= first]


@dataclass
class NextDigest:
    digest_no: int | None
    built_now: bool
    backlog_after: int  # announcement days still waiting after this one


def next_digest(conn: sqlite3.Connection, settings: Settings, today_local: date, today_utc: date,
                log=print) -> NextDigest:
    row = conn.execute("SELECT digest_no FROM digests WHERE opened_on = ? ORDER BY digest_no DESC LIMIT 1",
                       (today_local.isoformat(),)).fetchone()
    if row:
        return NextDigest(row["digest_no"], False, len(backlog_days(conn, today_utc)))
    days = backlog_days(conn, today_utc)
    if not days:
        latest = conn.execute("SELECT MAX(digest_no) AS n FROM digests").fetchone()["n"]
        return NextDigest(latest, False, 0)
    no = build_digest(conn, settings, days[0], today_local, log=log)
    return NextDigest(no, True, len(days) - 1)


# --- catch-up mode (temporary) -------------------------------------------------------------
# Rate a block of past announcement days in one sitting instead of one digest per calendar day.
# The test-then-train evaluation is unchanged (each digest is still ranked by a snapshot frozen
# before it); only the pacing differs, and the report states it.

def start_catch_up(conn: sqlite3.Connection, days: list[str]) -> None:
    """Serve exactly these announcement days, oldest first, each as soon as the previous one is rated."""
    set_meta(conn, "first_announce_date", days[0])
    set_meta(conn, "catch_up_last", days[-1])
    conn.commit()


def catch_up_left(conn: sqlite3.Connection, today_utc: date) -> list[str]:
    last = get_meta(conn, "catch_up_last")
    return [d for d in backlog_days(conn, today_utc) if d <= last] if last else []


def advance_catch_up(conn: sqlite3.Connection, settings: Settings, today_local: date, today_utc: date,
                     log=print) -> int | None:
    """Build the next catch-up digest, but only once every paper of the latest one has been rated."""
    latest = conn.execute("SELECT MAX(digest_no) FROM digests").fetchone()[0]
    left = catch_up_left(conn, today_utc)
    if latest is None or not left:
        return None
    unrated = conn.execute(
        """SELECT COUNT(*) FROM impressions i LEFT JOIN current_feedback f
           ON f.digest_no = i.digest_no AND f.paper_id = i.paper_id WHERE i.digest_no = ? AND f.label IS NULL""",
        (latest,)).fetchone()[0]
    return None if unrated else build_digest(conn, settings, left[0], today_local, log=log)


# --- building a digest ----------------------------------------------------------------

def _place(exploit: list[int], others: list[int], size: int, protected_top: int, rng: np.random.Generator) -> list[int]:
    """Exploit items keep their order; `others` go to random positions after the protected top ranks."""
    n_total = min(size, len(exploit) + len(others))
    slots: list[int | None] = [None] * n_total
    free = list(range(min(protected_top, n_total), n_total))
    shuffled = rng.permutation(others).tolist() if others else []
    n_placed = min(len(shuffled), len(free))
    chosen = sorted(rng.choice(free, size=n_placed, replace=False).tolist()) if n_placed else []
    for pos, item in zip(chosen, shuffled):
        slots[pos] = item
    # Fill the remaining positions with exploit items in order (tiny pools: then leftover others).
    fill = iter(list(exploit) + shuffled[n_placed:])
    return [s if s is not None else next(fill) for s in slots]


@dataclass
class Selection:
    order: list[int]                      # pool indices in display order
    slot: dict[int, str]                  # exploit | explore | random
    propensity: dict[int, float | None]
    score_mean: np.ndarray                # mu^T x for the whole pool
    score_sample: np.ndarray              # w~^T x (NaN when no Thompson draw was made)
    kind: str                             # random | ranked


def select_digest(X: np.ndarray, model: BayesLinear, digest_no: int, settings: Settings,
                  rng: np.random.Generator) -> Selection:
    """Pure slot-allocation logic shared by the live app and the public demo."""
    n = len(X)
    score_mean = X @ model.mean
    score_sample = np.full(n, np.nan)
    slot: dict[int, str] = {}
    propensity: dict[int, float | None] = {}

    if digest_no == 1 or settings.policy == "random":
        k = min(settings.day1_size if digest_no == 1 else settings.digest_size, n)
        order = rng.choice(n, size=k, replace=False).tolist()
        for i in order:
            slot[i], propensity[i] = "random", k / n
        kind = "random"
    else:
        greedy = settings.policy == "greedy"
        n_explore = 0 if greedy else settings.n_explore
        if not greedy:
            w_tilde = model.sample(rng)
            score_sample = X @ w_tilde
        n_exploit = min(settings.digest_size - n_explore - settings.n_random, n)
        exploit = np.argsort(-score_mean, kind="stable")[:n_exploit].tolist()
        taken = set(exploit)
        explore = [i for i in np.argsort(-score_sample, kind="stable").tolist() if i not in taken][:n_explore]
        taken |= set(explore)
        rest = [i for i in range(n) if i not in taken]
        n_rand = min(settings.n_random, len(rest))
        randoms = rng.choice(rest, size=n_rand, replace=False).tolist() if n_rand else []
        for i in exploit:
            slot[i], propensity[i] = "exploit", 1.0
        for i in explore:
            slot[i], propensity[i] = "explore", None
        for i in randoms:
            slot[i], propensity[i] = "random", n_rand / len(rest)
        order = _place(exploit, explore + randoms, settings.digest_size, settings.protected_top, rng)
        kind = "ranked"
    return Selection(order, slot, propensity, score_mean, score_sample, kind)


def build_digest(conn: sqlite3.Connection, settings: Settings, day: str, opened_on: date,
                 rng_seed: int | None = None, log=print) -> int:
    ft = get_or_fit_transform(conn, settings.categories, settings.pca_dim, log=log, whiten=settings.pca_whiten)
    rows, emb = load_papers(conn, "p.announce_date = ?", (day,))
    if not rows:
        raise RuntimeError(f"No embedded papers for announcement day {day}")
    X = feature_matrix(rows, emb, ft, liked_authors(conn))
    model = current_model(conn, settings, ft.dim)
    rng_seed = secrets.randbits(32) if rng_seed is None else rng_seed
    digest_no = (conn.execute("SELECT MAX(digest_no) AS n FROM digests").fetchone()["n"] or 0) + 1
    sel = select_digest(X, model, digest_no, settings, np.random.default_rng(rng_seed))
    order, slot, kind = sel.order, sel.slot, sel.kind
    n = len(rows)

    snap_id = conn.execute(
        "INSERT INTO model_snapshots(created_at, n_labels, dim, mu, cov) VALUES (?, ?, ?, ?, ?)",
        (utcnow_iso(), model.n, ft.dim, model.mean.tobytes(), model.cov.tobytes()),
    ).lastrowid
    conn.execute(
        """INSERT INTO digests(digest_no, announce_date, opened_on, kind, snapshot_id, n_candidates, size, rng_seed, built_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (digest_no, day, opened_on.isoformat(), kind, snap_id, n, len(order), rng_seed, utcnow_iso()),
    )
    conn.executemany(
        """INSERT INTO impressions(digest_no, paper_id, rank, slot_type, score_mean, score_sample, propensity, x)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        [(digest_no, rows[i]["id"], r + 1, slot[i], float(sel.score_mean[i]),
          None if np.isnan(sel.score_sample[i]) else float(sel.score_sample[i]), sel.propensity[i], vec_to_blob(X[i]))
         for r, i in enumerate(order)],
    )
    if get_meta(conn, "first_announce_date") is None:
        set_meta(conn, "first_announce_date", day)
    conn.commit()
    log(f"  built digest #{digest_no} ({kind}) for announcement day {day}: {len(order)} of {n} papers, "
        f"model trained on {model.n} labels")
    return digest_no


# --- votes ----------------------------------------------------------------------------

def record_vote(conn: sqlite3.Connection, digest_no: int, paper_id: str, label: int) -> None:
    """label: +1 thumbs up, -1 thumbs down, 0 undo."""
    if label not in (-1, 0, 1):
        raise ValueError("label must be -1, 0 or 1")
    conn.execute("INSERT INTO feedback_events(digest_no, paper_id, label, ts) VALUES (?, ?, ?, ?)",
                 (digest_no, paper_id, label, utcnow_iso()))
    conn.commit()


def digest_items(conn: sqlite3.Connection, digest_no: int, paper_id: str | None = None) -> list[sqlite3.Row]:
    """Shown papers in display order with their current label; only `paper_id` if given."""
    return conn.execute(
        """SELECT i.rank, i.slot_type, i.score_mean, i.score_sample, p.*, f.label
           FROM impressions i JOIN papers p ON p.id = i.paper_id
           LEFT JOIN current_feedback f ON f.digest_no = i.digest_no AND f.paper_id = i.paper_id
           WHERE i.digest_no = ? AND (? IS NULL OR i.paper_id = ?) ORDER BY i.rank""",
        (digest_no, paper_id, paper_id),
    ).fetchall()
