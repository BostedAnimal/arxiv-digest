"""Public demo logic without a web server: frozen days, per-visitor models, page contexts.

Used by the server demo (demo.py, FastAPI) and by the static GitHub Pages demo, which runs this
same module inside the visitor's browser with Pyodide (static_demo.py). It uses the real app's
ranking code: select_digest, BayesLinear, feature_matrix and explain_one.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Settings
from ..eval.metrics import slot_rates
from ..features.transform import FeatureTransform, load_papers, load_transform, split_authors
from ..rank.digest import feature_matrix, select_digest
from ..rank.explain import explain_one, feature_groups
from ..rank.model import BayesLinear

MAX_SESSIONS = 500
SESSION_TTL_S = 24 * 3600
PAPER_FIELDS = ("id", "title", "abstract", "authors", "categories", "primary_cat", "comments")


@dataclass
class Day:
    date: str
    papers: list[dict]
    X: np.ndarray          # features with the liked-author column zeroed (filled per visitor)
    emb: np.ndarray        # float32 is plenty for the "like <liked paper>" cosine similarity
    authors: list[set[str]] = field(init=False)
    index: dict[str, int] = field(init=False)

    def __post_init__(self):
        self.authors = [set(split_authors(p["authors"])) for p in self.papers]
        self.index = {p["id"]: i for i, p in enumerate(self.papers)}


class DemoData:
    """Read-only data shared by all visitors."""

    def __init__(self, ft: FeatureTransform, days: list[Day]):
        self.ft, self.days = ft, days
        self.n_papers = sum(len(d.papers) for d in days)
        self.groups = feature_groups(ft)
        self.author_col = ft.index["liked_author"]

    @classmethod
    def from_sqlite(cls, path: Path) -> "DemoData":
        """From a demo database written by `digest export-demo`."""
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        ft = load_transform(conn)
        days = []
        for (d,) in conn.execute("SELECT DISTINCT announce_date FROM papers ORDER BY 1").fetchall():
            rows, emb = load_papers(conn, "p.announce_date = ?", (d,))
            days.append(Day(d, [{k: r[k] for k in PAPER_FIELDS} for r in rows],
                            feature_matrix(rows, emb, ft, liked=set()), emb.astype(np.float32)))
        conn.close()
        return cls(ft, days)

    # --- compact bundle for the browser demo (papers.json + demo.npz) ---
    def write_bundle(self, out: Path) -> list[Path]:
        out.mkdir(parents=True, exist_ok=True)
        papers = out / "papers.json"
        papers.write_text(json.dumps([{"date": d.date, "papers": d.papers} for d in self.days],
                                     ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        arrays = out / "demo.npz"
        np.savez_compressed(arrays, X=np.vstack([d.X for d in self.days]).astype(np.float32),
                            emb=np.vstack([d.emb for d in self.days]).astype(np.float16),
                            ft=np.frombuffer(self.ft.to_blob(), dtype=np.uint8))
        return [papers, arrays]

    @classmethod
    def from_bundle(cls, folder: Path) -> "DemoData":
        meta = json.loads((folder / "papers.json").read_text(encoding="utf-8"))
        with np.load(folder / "demo.npz") as z:
            X, emb, ft = z["X"].astype(np.float64), z["emb"].astype(np.float32), FeatureTransform.from_blob(z["ft"].tobytes())
        days, start = [], 0
        for d in meta:
            end = start + len(d["papers"])
            days.append(Day(d["date"], d["papers"], X[start:end], emb[start:end]))
            start = end
        return cls(ft, days)


@dataclass
class DemoDigest:
    no: int
    day_i: int
    kind: str
    order: list[int]
    slot: dict[int, str]
    x: dict[int, np.ndarray]   # own copies of the shown rows only (not views into the whole day)
    mu: np.ndarray
    trace_cov: float
    n_labels: int


@dataclass
class Session:
    token: str
    seed: int
    digests: list[DemoDigest] = field(default_factory=list)
    votes: dict[tuple[int, int], int] = field(default_factory=dict)  # (digest_no, pool index) -> +1/-1
    last_seen: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)  # server requests run in a thread pool


class DemoState:
    """Visitor sessions plus the page contexts both demo front ends render with the shared templates.

    base(s) is the URL prefix of the session's pages; model_home says where the visitor's model lives.
    """

    def __init__(self, data: DemoData, settings: Settings, base, model_home: str,
                 report_url: str | None = None, simulation_url: str | None = None):
        self.data, self.settings = data, settings
        self.base, self.model_home = base, model_home
        self.report_url, self.simulation_url = report_url, simulation_url
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.lock = threading.Lock()

    # --- sessions ---
    def new(self) -> Session:
        s = Session(secrets.token_urlsafe(12), secrets.randbits(32))
        with self.lock:
            self.sessions[s.token] = s
            now = time.time()
            for tok in [t for t, v in self.sessions.items() if now - v.last_seen > SESSION_TTL_S]:
                del self.sessions[tok]
            while len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        self.build_next(s)
        return s

    def get(self, token: str) -> Session | None:
        with self.lock:
            s = self.sessions.get(token)
            if s:
                s.last_seen = time.time()
                self.sessions.move_to_end(token)
            return s

    # --- learning ---
    def training(self, s: Session) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for d in s.digests:
            for i in d.order:
                y = s.votes.get((d.no, i))
                if y:
                    xs.append(d.x[i])
                    ys.append(y)
        return (np.vstack(xs), np.array(ys, float)) if xs else (np.zeros((0, self.data.ft.dim)), np.zeros(0))

    def liked(self, s: Session, before: int | None = None) -> list[tuple[int, int]]:
        """(day index, pool index) of liked papers, optionally only from digests before `before`."""
        return [(d.day_i, i) for d in s.digests if before is None or d.no < before
                for i in d.order if s.votes.get((d.no, i)) == 1]

    def build_next(self, s: Session, seen_day: int | None = None) -> bool:
        """Build the next day's digest. `seen_day` = the day the visitor's page showed: a double-click
        or a resubmitted form then can't skip a day."""
        with s.lock:
            day_i = len(s.digests)
            if day_i >= len(self.data.days) or (seen_day is not None and seen_day != day_i):
                return False
            day = self.data.days[day_i]
            liked_authors = set().union(*[self.data.days[di].authors[i] for di, i in self.liked(s)])
            X = day.X
            if liked_authors:
                X = X.copy()
                X[:, self.data.author_col] = [1.0 if liked_authors & a else 0.0 for a in day.authors]
            Xtr, ytr = self.training(s)
            model = BayesLinear.fit(Xtr, ytr, self.settings.prior_var, self.settings.noise_var)
            no = day_i + 1
            sel = select_digest(X, model, no, self.settings, np.random.default_rng(s.seed + no))
            s.digests.append(DemoDigest(no, day_i, sel.kind, sel.order, sel.slot, {i: X[i].copy() for i in sel.order},
                                        model.mean, float(np.trace(model.cov)), model.n))
            return True

    def vote(self, s: Session, no: int, paper_id: str, label: str) -> tuple[str, dict]:
        """Toggle a vote (same label again = undo). Returns the card update to render."""
        wanted = {"up": 1, "down": -1}.get(label)
        if wanted is None or not 1 <= no <= len(s.digests):
            raise ValueError("bad vote")
        d = s.digests[no - 1]
        i = self.data.days[d.day_i].index.get(paper_id)
        if i is None or i not in d.slot:
            raise LookupError(paper_id)
        with s.lock:
            if s.votes.get((no, i)) == wanted:
                del s.votes[(no, i)]
            else:
                s.votes[(no, i)] = wanted
            item = {**self.data.days[d.day_i].papers[i], "rank": d.order.index(i) + 1, "slot_type": d.slot[i],
                    "label": s.votes.get((no, i))}
            return "_vote_response.html", {**self.ctx(s), "r": item, "d": self.summary(s, d), "why": self.why(s, d, only=i)}

    # --- page contexts: (template name, context) ---
    def ctx(self, s: Session) -> dict:
        return {"base": self.base(s), "demo": True, "day_i": len(s.digests), "n_days": len(self.data.days),
                "n_labels": len(s.votes), "followed": self.settings.categories, "model_home": self.model_home,
                "report_url": self.report_url, "simulation_url": self.simulation_url}

    def summary(self, s: Session, d: DemoDigest) -> dict:
        rated = [l for l in (s.votes.get((d.no, i)) for i in d.order) if l]
        day = self.data.days[d.day_i]
        return {"digest_no": d.no, "announce_date": day.date, "opened_on": day.date, "kind": d.kind,
                "n_candidates": len(day.papers), "size": len(d.order), "rated": len(rated),
                "ups": sum(l == 1 for l in rated)}

    def why(self, s: Session, d: DemoDigest, only: int | None = None) -> dict:
        if d.n_labels == 0:
            return {}
        days = self.data.days
        liked = self.liked(s, before=d.no)
        liked_emb = np.vstack([days[di].emb[i] for di, i in liked]) if liked else None
        liked_titles = [days[di].papers[i]["title"] for di, i in liked]
        day = days[d.day_i]
        return {day.papers[i]["id"]: explain_one(d.mu, d.x[i], day.emb[i], self.data.groups, liked_emb, liked_titles)
                for i in (d.order if only is None else [only])}

    def digest_page(self, s: Session, no: int | None = None) -> tuple[str, dict]:
        no = len(s.digests) if no is None else no
        if not 1 <= no <= len(s.digests):
            raise LookupError(no)
        d = s.digests[no - 1]
        day = self.data.days[d.day_i]
        items = [{**day.papers[i], "rank": r + 1, "slot_type": d.slot[i], "label": s.votes.get((d.no, i))}
                 for r, i in enumerate(d.order)]
        return "digest.html", {**self.ctx(s), "d": self.summary(s, d), "items": items, "why": self.why(s, d),
                               "is_latest": d.no == len(s.digests)}

    def history_page(self, s: Session) -> tuple[str, dict]:
        return "history.html", {**self.ctx(s), "rows": [self.summary(s, d) for d in reversed(s.digests)]}

    def stats_page(self, s: Session) -> tuple[str, dict]:
        rows = [{"digest_no": d.no, "announce_date": self.data.days[d.day_i].date, "n_labels": d.n_labels,
                 "trace_cov": d.trace_cov, **slot_rates([(d.slot[i], s.votes.get((d.no, i))) for i in d.order], d.kind)}
                for d in s.digests]
        return "stats.html", {**self.ctx(s), "rows": rows}

    def about_page(self, s: Session) -> tuple[str, dict]:
        days = self.data.days
        return "about.html", {**self.ctx(s), "s": self.settings, "dim": self.data.ft.dim, "n_papers": self.data.n_papers,
                              "first_day": f"{days[0].date} … {days[-1].date} ({len(days)} frozen announcement days)"}
