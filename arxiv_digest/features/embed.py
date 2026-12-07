"""Text embeddings (title + abstract) with fastembed (ONNX, CPU, no PyTorch)."""

from __future__ import annotations

import sqlite3

import numpy as np

from ..db import vec_to_blob


def paper_text(title: str, abstract: str) -> str:
    return f"{title}. {abstract}"


def embed_missing(conn: sqlite3.Connection, model_name: str, batch_size: int = 128, log=print,
                  embedder=None) -> int:
    """Embed every paper that has no embedding yet. Returns the number embedded."""
    rows = conn.execute(
        """SELECT p.id, p.title, p.abstract FROM papers p
           LEFT JOIN embeddings e ON e.paper_id = p.id WHERE e.paper_id IS NULL ORDER BY p.id"""
    ).fetchall()
    if not rows:
        return 0
    if embedder is None:
        from fastembed import TextEmbedding  # imported lazily: loading the model takes a few seconds
        log(f"  loading embedding model {model_name} ...")
        embedder = TextEmbedding(model_name=model_name)

    done = 0
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        vecs = np.asarray(list(embedder.embed([paper_text(r["title"], r["abstract"]) for r in chunk])),
                          dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        conn.executemany(
            "INSERT INTO embeddings(paper_id, model_name, vec) VALUES (?, ?, ?)",
            [(r["id"], model_name, vec_to_blob(v)) for r, v in zip(chunk, vecs)],
        )
        conn.commit()
        done += len(chunk)
        log(f"  embedded {done}/{len(rows)}")
    return done
