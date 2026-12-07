"""Paper -> feature vector x used by the ranker.

x = [ PCA of the text embedding (pca_dim; whitened only if pca_whiten)
      primary-category one-hot (len(categories))
      listed-in-category multi-hot (len(categories))
      metadata: venue mentioned, code link, log(1 + #cross-lists), log(1 + #authors)  (z-scored)
      author affinity: an author of a previously liked paper
      bias (constant 1) ]

The transform (PCA + z-score statistics) is fitted once, when the first digest is built, on every paper embedded
at that point (unsupervised, no votes involved), and then frozen, so feature vectors stay comparable across the
whole run. In catch-up mode that includes the later evaluation days.
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from ..db import arrays_to_blob, blob_to_arrays, blob_to_vec, utcnow_iso

VENUES = ("NeurIPS", "NIPS", "ICML", "ICLR", "CVPR", "ICCV", "ECCV", "ACL", "EMNLP", "NAACL", "EACL", "COLING",
          "AAAI", "IJCAI", "KDD", "AISTATS", "UAI", "COLT", "TMLR", "JMLR", "TPAMI", "SIGIR", "WWW", "CoRL",
          "ICRA", "IROS", "MICCAI", "Interspeech", "ICASSP", "WACV", "BMVC", "CHI", "RSS", "LREC")
VENUE_RE = re.compile(r"\b(" + "|".join(VENUES) + r")\b")
CODE_RE = re.compile(r"github\.com|gitlab\.com|huggingface\.co|code (is )?(publicly )?available|project page",
                     re.IGNORECASE)
N_META = 4


def metadata_raw(categories: str, authors: str, abstract: str, comments: str | None) -> np.ndarray:
    comments = comments or ""
    return np.array([
        1.0 if VENUE_RE.search(comments) else 0.0,
        1.0 if CODE_RE.search(abstract) or CODE_RE.search(comments) else 0.0,
        math.log1p(len(categories.split()) - 1),
        math.log1p(len(split_authors(authors))),
    ])


def split_authors(authors: str) -> list[str]:
    return [a.strip() for a in authors.split("; ") if a.strip()]


@dataclass
class FeatureTransform:
    categories: tuple[str, ...]
    emb_mean: np.ndarray       # (E,)
    components: np.ndarray     # (k, E) principal directions
    comp_scale: np.ndarray     # (k,)   1/sqrt(eigenvalue): whitening
    meta_mean: np.ndarray      # (N_META,)
    meta_std: np.ndarray       # (N_META,)

    @property
    def dim(self) -> int:
        return self.components.shape[0] + 2 * len(self.categories) + N_META + 2

    def names(self) -> list[str]:
        """Column names in the order transform() lays them out; the single source of the layout."""
        k = self.components.shape[0]
        return ([f"pc{i + 1}" for i in range(k)] + [f"primary:{c}" for c in self.categories]
                + [f"listed:{c}" for c in self.categories]
                + ["venue", "code", "log_crosslists", "log_authors", "liked_author", "bias"])

    @property
    def index(self) -> dict[str, int]:
        """Column position by name, e.g. ft.index["liked_author"]."""
        return {name: i for i, name in enumerate(self.names())}

    @property
    def pcs(self) -> slice:
        return slice(0, self.components.shape[0])

    @classmethod
    def fit(cls, emb: np.ndarray, meta: np.ndarray, categories: tuple[str, ...], k: int,
            whiten: bool = True) -> "FeatureTransform":
        """whiten=True: every component gets unit variance (equal prior weight per topic direction).
        whiten=False: components keep their natural variance relative to the first one, so the
        prior favours the dominant topic directions (a smoothness prior)."""
        mean = emb.mean(axis=0)
        centered = emb - mean
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(k, vt.shape[0])
        eig = (s[:k] ** 2) / max(len(emb) - 1, 1)
        scale = 1.0 / np.sqrt(eig + 1e-12) if whiten else np.full(k, 1.0 / np.sqrt(eig[0] + 1e-12))
        std = meta.std(axis=0)
        std[std < 1e-9] = 1.0
        return cls(tuple(categories), mean, vt[:k], scale, meta.mean(axis=0), std)

    def transform(self, emb: np.ndarray, meta: np.ndarray, cats: list[str], liked_author: np.ndarray) -> np.ndarray:
        """emb (n,E), meta (n,N_META) raw, cats: categories string per paper, liked_author (n,) 0/1."""
        n = emb.shape[0]
        pcs = ((emb - self.emb_mean) @ self.components.T) * self.comp_scale
        c = len(self.categories)
        primary = np.zeros((n, c))
        listed = np.zeros((n, c))
        for i, cat_str in enumerate(cats):
            parts = cat_str.split()
            for j, cat in enumerate(self.categories):
                if parts and parts[0] == cat:
                    primary[i, j] = 1.0
                if cat in parts:
                    listed[i, j] = 1.0
        meta_z = (meta - self.meta_mean) / self.meta_std
        return np.hstack([pcs, primary, listed, meta_z, liked_author.reshape(n, 1), np.ones((n, 1))])

    def to_blob(self) -> bytes:
        return arrays_to_blob(categories=np.array(self.categories), emb_mean=self.emb_mean,
                              components=self.components, comp_scale=self.comp_scale,
                              meta_mean=self.meta_mean, meta_std=self.meta_std)

    @classmethod
    def from_blob(cls, b: bytes) -> "FeatureTransform":
        a = blob_to_arrays(b)
        return cls(tuple(str(c) for c in a["categories"]), a["emb_mean"], a["components"], a["comp_scale"],
                   a["meta_mean"], a["meta_std"])


def load_papers(conn: sqlite3.Connection, where: str = "", params: tuple = ()) -> tuple[list[sqlite3.Row], np.ndarray]:
    """Papers (with embeddings) matching `where`, plus their embedding matrix."""
    rows = conn.execute(
        f"""SELECT p.*, e.vec FROM papers p JOIN embeddings e ON e.paper_id = p.id
            {('WHERE ' + where) if where else ''} ORDER BY p.id""",
        params,
    ).fetchall()
    emb = np.vstack([blob_to_vec(r["vec"]) for r in rows]).astype(np.float64) if rows else np.zeros((0, 0))
    return rows, emb


def meta_matrix(rows: list[sqlite3.Row]) -> np.ndarray:
    if not rows:
        return np.zeros((0, N_META))
    return np.vstack([metadata_raw(r["categories"], r["authors"], r["abstract"], r["comments"]) for r in rows])


def load_transform(conn: sqlite3.Connection) -> FeatureTransform | None:
    """The frozen transform, or None before the first digest has been built."""
    row = conn.execute("SELECT blob FROM feature_transform WHERE id = 1").fetchone()
    return FeatureTransform.from_blob(row[0]) if row else None


def get_or_fit_transform(conn: sqlite3.Connection, categories: tuple[str, ...], k: int, log=print,
                         whiten: bool = True) -> FeatureTransform:
    ft = load_transform(conn)
    if ft is not None:
        return ft
    rows, emb = load_papers(conn)
    if len(rows) < k + 1:
        raise RuntimeError(f"Need at least {k + 1} embedded papers to fit the feature transform, have {len(rows)}.")
    ft = FeatureTransform.fit(emb, meta_matrix(rows), categories, k, whiten=whiten)
    conn.execute("INSERT INTO feature_transform(id, created_at, n_fit, blob) VALUES (1, ?, ?, ?)",
                 (utcnow_iso(), len(rows), ft.to_blob()))
    conn.commit()
    log(f"  fitted and froze feature transform on {len(rows)} papers ({ft.dim} features)")
    return ft
