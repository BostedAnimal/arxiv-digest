"""Prequential ("test-then-train") metrics per digest, computed only from the logs.

Each digest was ranked by the model snapshot frozen *before* it was built, i.e. by a model
that had seen only earlier digests' votes. That digest's votes therefore score that model
honestly. The ranked list being evaluated is the exploit slots (or, for the random cold-start
digest, the random slots in display order).
"""

from __future__ import annotations

import sqlite3

import numpy as np

from .metrics import NAN, auc, main_slot, ndcg_at_k, precision_at_k, up_rate


def digest_metrics(conn: sqlite3.Connection) -> list[dict]:
    out = []
    digests = conn.execute(
        """SELECT d.*, s.n_labels, s.dim, s.cov FROM digests d JOIN model_snapshots s ON s.id = d.snapshot_id
           ORDER BY d.digest_no""").fetchall()
    for d in digests:
        rows = conn.execute(
            """SELECT i.rank, i.slot_type, i.score_mean, f.label FROM impressions i
               LEFT JOIN current_feedback f ON f.digest_no = i.digest_no AND f.paper_id = i.paper_id
               WHERE i.digest_no = ? ORDER BY i.rank""", (d["digest_no"],)).fetchall()
        rated = [r for r in rows if r["label"] is not None]
        ranked = [r["label"] for r in rated if r["slot_type"] == main_slot(d["kind"])]
        cov = np.frombuffer(d["cov"], dtype=np.float64).reshape(d["dim"], d["dim"])
        out.append({
            "digest_no": d["digest_no"],
            "announce_date": d["announce_date"],
            "opened_on": d["opened_on"],
            "kind": d["kind"],
            "n_candidates": d["n_candidates"],
            "size": len(rows),
            "rated": len(rated),
            "ups": sum(r["label"] == 1 for r in rated),
            "labels_before": d["n_labels"],
            "trace_cov": float(np.trace(cov)),
            "p_at_5": precision_at_k(ranked, 5),
            "p_at_10": precision_at_k(ranked, 10),
            "ndcg_at_10": ndcg_at_k(ranked, 10),
            "auc": auc([r["score_mean"] for r in rated], [r["label"] for r in rated]) if rated else NAN,
            "rate_exploit": up_rate([r["label"] for r in rated if r["slot_type"] == "exploit"]),
            "rate_explore": up_rate([r["label"] for r in rated if r["slot_type"] == "explore"]),
            "rate_random": up_rate([r["label"] for r in rated if r["slot_type"] == "random"]),
            "random_labels": [r["label"] for r in rated if r["slot_type"] == "random"],
            "top10_labels": ranked[:10],
            "shown": [(r["slot_type"], r["label"]) for r in rows],  # display order, label None if unrated
        })
    return out
