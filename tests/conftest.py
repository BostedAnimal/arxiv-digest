"""Shared fixture: a synthetic database with 4 announcement days x 120 papers (no network, no model)."""

from dataclasses import replace

import numpy as np
import pytest

from arxiv_digest.config import Settings
from arxiv_digest.db import connect, vec_to_blob

DAYS = ["2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12"]


@pytest.fixture
def setup(tmp_path):
    s = replace(Settings(), data_dir=tmp_path, pca_dim=8)
    conn = connect(s.db_path)
    rng = np.random.default_rng(0)
    for d_i, day in enumerate(DAYS):
        for j in range(120):
            pid = f"2611.{d_i}{j:04d}"
            conn.execute(
                "INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (pid, f"title {pid}", "abstract github.com/x" if j % 7 == 0 else "abstract",
                 f"Author {j % 30}; Coauthor {j}", "cs.LG cs.CL" if j % 2 else "cs.CV", "cs.LG" if j % 2 else "cs.CV",
                 "Accepted at ICML" if j % 5 == 0 else None, day, day, "now"),
            )
            v = rng.normal(size=32).astype(np.float32)
            conn.execute("INSERT INTO embeddings VALUES (?, ?, ?)", (pid, "test", vec_to_blob(v / np.linalg.norm(v))))
    conn.commit()
    return s, conn
