"""SQLite schema and small query helpers.

Everything the evaluation needs is logged here: every impression stores the exact feature
vector the model saw, and a model snapshot is frozen before each digest is built.
"""

from __future__ import annotations

import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS papers (
    id            TEXT PRIMARY KEY,          -- arXiv id without version, e.g. 2611.01234
    title         TEXT NOT NULL,
    abstract      TEXT NOT NULL,
    authors       TEXT NOT NULL,             -- '; '-separated "Forename Keyname"
    categories    TEXT NOT NULL,             -- space-separated, primary first
    primary_cat   TEXT NOT NULL,
    comments      TEXT,
    created       TEXT NOT NULL,             -- v1 submission date (YYYY-MM-DD)
    announce_date TEXT NOT NULL,             -- OAI datestamp when first harvested as new
    harvested_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_papers_announce ON papers(announce_date);

CREATE TABLE IF NOT EXISTS embeddings (
    paper_id   TEXT PRIMARY KEY REFERENCES papers(id),
    model_name TEXT NOT NULL,
    vec        BLOB NOT NULL                 -- float32, L2-normalised
);

CREATE TABLE IF NOT EXISTS harvest_runs (
    id          INTEGER PRIMARY KEY,
    set_spec    TEXT NOT NULL,
    from_date   TEXT NOT NULL,
    n_records   INTEGER,
    n_new       INTEGER,
    max_datestamp TEXT,
    ok          INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    started_at  TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS feature_transform (
    id         INTEGER PRIMARY KEY CHECK (id = 1),  -- fitted once, then frozen
    created_at TEXT NOT NULL,
    n_fit      INTEGER NOT NULL,
    blob       BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS model_snapshots (
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    n_labels   INTEGER NOT NULL,
    dim        INTEGER NOT NULL,
    mu         BLOB NOT NULL,
    cov        BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS digests (
    digest_no     INTEGER PRIMARY KEY,       -- 1, 2, 3, ... in the order they were built
    announce_date TEXT NOT NULL UNIQUE,      -- which arXiv announcement day it covers
    opened_on     TEXT NOT NULL,             -- local calendar date it was served
    kind          TEXT NOT NULL,             -- 'random' (digest 1) or 'ranked'
    snapshot_id   INTEGER NOT NULL REFERENCES model_snapshots(id),
    n_candidates  INTEGER NOT NULL,
    size          INTEGER NOT NULL,
    rng_seed      INTEGER NOT NULL,
    built_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS impressions (
    digest_no    INTEGER NOT NULL REFERENCES digests(digest_no),
    paper_id     TEXT NOT NULL REFERENCES papers(id),
    rank         INTEGER NOT NULL,
    slot_type    TEXT NOT NULL,              -- exploit | explore | random
    score_mean   REAL NOT NULL,              -- mu^T x under the snapshot
    score_sample REAL,                       -- w~^T x under the Thompson draw
    propensity   REAL,                       -- P(shown) for random slots, 1 for exploit, NULL for explore
    x            BLOB NOT NULL,              -- feature vector as the model saw it
    PRIMARY KEY (digest_no, paper_id)
);

-- Append-only vote log; label 0 = undo. The current label is the latest event.
CREATE TABLE IF NOT EXISTS feedback_events (
    id        INTEGER PRIMARY KEY,
    digest_no INTEGER NOT NULL,
    paper_id  TEXT NOT NULL,
    label     INTEGER NOT NULL CHECK (label IN (-1, 0, 1)),
    ts        TEXT NOT NULL,
    FOREIGN KEY (digest_no, paper_id) REFERENCES impressions(digest_no, paper_id)
);

CREATE VIEW IF NOT EXISTS current_feedback AS
SELECT f.digest_no, f.paper_id, f.label, f.ts
FROM feedback_events f
JOIN (SELECT digest_no, paper_id, MAX(id) AS max_id
      FROM feedback_events GROUP BY digest_no, paper_id) last
  ON f.id = last.max_id
WHERE f.label != 0;

CREATE TABLE IF NOT EXISTS clicks (
    id        INTEGER PRIMARY KEY,
    digest_no INTEGER NOT NULL,
    paper_id  TEXT NOT NULL,
    kind      TEXT NOT NULL,                 -- abstract | pdf
    ts        TEXT NOT NULL
);
"""


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path | str) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


def get_meta(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


# --- numpy <-> BLOB ---------------------------------------------------------------

def vec_to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def blob_to_vec(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


def arrays_to_blob(**arrays: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def blob_to_arrays(b: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(b), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
