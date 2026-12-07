"""Public demo (Hugging Face Space): every visitor gets a private, in-memory model.

Same ranking code as the real app (select_digest, BayesLinear, explanations), but on a frozen
copy of real arXiv announcement days, with per-visitor state kept in server memory and keyed
by a random token in the URL (/s/<token>/...). URL tokens instead of cookies because the Space
is shown inside an iframe on huggingface.co, where third-party cookies are unreliable.
Visitor votes never touch the author's real model and are not written anywhere.

Run:  uvicorn arxiv_digest.web.demo:create_demo_app --factory --port 7860
"""

from __future__ import annotations

import os
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from ..config import ROOT, Settings
from ..eval.metrics import slot_rates
from ..features.transform import load_papers, load_transform, split_authors
from ..rank.digest import feature_matrix, select_digest
from ..rank.explain import explain_one, feature_groups
from ..rank.model import BayesLinear
from .app import TEMPLATES

MAX_SESSIONS = 500
SESSION_TTL_S = 24 * 3600


@dataclass
class Day:
    date: str
    papers: list[dict]
    X: np.ndarray          # features with the liked-author column zeroed (filled per visitor)
    emb: np.ndarray        # float32 is plenty for the "like <liked paper>" cosine similarity
    authors: list[set[str]]
    index: dict[str, int]


class DemoData:
    """Read-only data shared by all visitors, loaded once from demo.sqlite."""

    def __init__(self, path: Path):
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        self.ft = load_transform(conn)
        self.days: list[Day] = []
        dates = [r[0] for r in conn.execute("SELECT DISTINCT announce_date FROM papers ORDER BY 1")]
        for d in dates:
            rows, emb = load_papers(conn, "p.announce_date = ?", (d,))
            X = feature_matrix(rows, emb, self.ft, liked=set())
            papers = [{k: r[k] for k in ("id", "title", "abstract", "authors", "categories", "primary_cat", "comments")}
                      for r in rows]
            self.days.append(Day(d, papers, X, emb.astype(np.float32), [set(split_authors(r["authors"])) for r in rows],
                                 {p["id"]: i for i, p in enumerate(papers)}))
        self.n_papers = sum(len(d.papers) for d in self.days)
        self.groups = feature_groups(self.ft)
        self.author_col = self.ft.index["liked_author"]
        conn.close()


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
    lock: threading.Lock = field(default_factory=threading.Lock)  # requests run in a thread pool


class SessionExpired(Exception):
    """Unknown token: the Space restarted (sessions live in memory) or the session timed out."""


class DemoState:
    def __init__(self, data: DemoData, settings: Settings):
        self.data, self.settings = data, settings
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


def create_demo_app(data_path: str | os.PathLike | None = None, reports_dir: str | os.PathLike | None = None) -> FastAPI:
    data_path = Path(data_path or os.environ.get("DEMO_DB", ROOT / "deploy" / "space" / "demo.sqlite"))
    reports_dir = Path(reports_dir or os.environ.get("DEMO_REPORTS", data_path.parent / "reports"))
    settings = Settings()
    state = DemoState(DemoData(data_path), settings)
    app = FastAPI(title="arXiv digest - demo", docs_url=None, redoc_url=None)

    def session_or_redirect(token: str) -> Session:
        s = state.get(token)
        if s is None:
            raise SessionExpired()
        return s

    @app.exception_handler(SessionExpired)
    def expired(request: Request, _: SessionExpired) -> Response:
        # HTMX (votes) would follow a plain redirect inside the XHR and swap a whole page into the card,
        # so tell it to navigate instead; forms (POST) need 303 so the browser follows with GET.
        if request.headers.get("HX-Request"):
            return Response(status_code=200, headers={"HX-Redirect": "/"})
        return RedirectResponse("/", status_code=303 if request.method == "POST" else 307)

    def ctx(s: Session) -> dict:
        return {"base": f"/s/{s.token}", "demo": True, "day_i": len(s.digests), "n_days": len(state.data.days),
                "n_labels": len(s.votes), "followed": settings.categories, "backlog": 0, "last_harvest": "",
                "has_report": (reports_dir / "report.html").exists(),
                "has_simulation": (reports_dir / "simulation.html").exists()}

    def summary(s: Session, d: DemoDigest) -> dict:
        labels = [s.votes.get((d.no, i)) for i in d.order]
        rated = [l for l in labels if l]
        day = state.data.days[d.day_i]
        return {"digest_no": d.no, "announce_date": day.date, "opened_on": day.date, "kind": d.kind,
                "n_candidates": len(day.papers), "size": len(d.order), "rated": len(rated),
                "ups": sum(l == 1 for l in rated)}

    def items(s: Session, d: DemoDigest) -> list[dict]:
        day = state.data.days[d.day_i]
        return [{**day.papers[i], "rank": r + 1, "slot_type": d.slot[i], "label": s.votes.get((d.no, i))}
                for r, i in enumerate(d.order)]

    def why(s: Session, d: DemoDigest, only: int | None = None) -> dict:
        if d.n_labels == 0:
            return {}
        liked = state.liked(s, before=d.no)
        liked_emb = np.vstack([state.data.days[di].emb[i] for di, i in liked]) if liked else None
        liked_titles = [state.data.days[di].papers[i]["title"] for di, i in liked]
        day = state.data.days[d.day_i]
        idx = d.order if only is None else [only]
        return {day.papers[i]["id"]: explain_one(d.mu, d.x[i], day.emb[i], state.data.groups, liked_emb, liked_titles)
                for i in idx}

    def render(request: Request, s: Session, d: DemoDigest) -> HTMLResponse:
        return TEMPLATES.TemplateResponse(request, "digest.html", {
            **ctx(s), "d": summary(s, d), "items": items(s, d), "why": why(s, d), "is_latest": d.no == len(s.digests)})

    @app.get("/")
    def start():
        return RedirectResponse(f"/s/{state.new().token}/", status_code=303)

    @app.get("/s/{token}/", response_class=HTMLResponse)
    def home(request: Request, token: str):
        s = session_or_redirect(token)
        return render(request, s, s.digests[-1])

    @app.get("/s/{token}/digest/{no}", response_class=HTMLResponse)
    def digest_page(request: Request, token: str, no: int):
        s = session_or_redirect(token)
        if not 1 <= no <= len(s.digests):
            raise HTTPException(404)
        return render(request, s, s.digests[no - 1])

    @app.post("/s/{token}/vote/{no}/{paper_id}", response_class=HTMLResponse)
    def vote(request: Request, token: str, no: int, paper_id: str, label: str = Form(...)):
        s = session_or_redirect(token)
        wanted = {"up": 1, "down": -1}.get(label)
        if wanted is None or not 1 <= no <= len(s.digests):
            raise HTTPException(400)
        d = s.digests[no - 1]
        i = state.data.days[d.day_i].index.get(paper_id)
        if i is None or i not in d.slot:
            raise HTTPException(404)
        with s.lock:
            if s.votes.get((no, i)) == wanted:
                del s.votes[(no, i)]
            else:
                s.votes[(no, i)] = wanted
            item = {**state.data.days[d.day_i].papers[i], "rank": d.order.index(i) + 1, "slot_type": d.slot[i],
                    "label": s.votes.get((no, i))}
            return TEMPLATES.TemplateResponse(request, "_vote_response.html", {
                **ctx(s), "r": item, "d": summary(s, d), "why": why(s, d, only=i)})

    @app.post("/s/{token}/next")
    def next_day(token: str, day: int | None = Form(None)):
        s = session_or_redirect(token)
        state.build_next(s, seen_day=day)
        return RedirectResponse(f"/s/{token}/", status_code=303)

    @app.post("/s/{token}/reset")
    def reset():
        return RedirectResponse("/", status_code=303)

    @app.get("/s/{token}/go/{no}/{paper_id}/{kind}")
    def go(token: str, no: int, paper_id: str, kind: str):
        if kind not in ("abs", "pdf"):
            raise HTTPException(400)
        return RedirectResponse(f"https://arxiv.org/{kind}/{paper_id}", status_code=302)

    @app.get("/s/{token}/history", response_class=HTMLResponse)
    def history(request: Request, token: str):
        s = session_or_redirect(token)
        rows = [summary(s, d) for d in reversed(s.digests)]
        return TEMPLATES.TemplateResponse(request, "history.html", {**ctx(s), "rows": rows})

    @app.get("/s/{token}/stats", response_class=HTMLResponse)
    def stats(request: Request, token: str):
        s = session_or_redirect(token)
        rows = []
        for d in s.digests:
            shown = [(d.slot[i], s.votes.get((d.no, i))) for i in d.order]
            rows.append({"digest_no": d.no, "announce_date": state.data.days[d.day_i].date,
                         "n_labels": d.n_labels, "trace_cov": d.trace_cov, **slot_rates(shown, d.kind)})
        return TEMPLATES.TemplateResponse(request, "stats.html", {**ctx(s), "rows": rows})

    @app.get("/s/{token}/about", response_class=HTMLResponse)
    def about(request: Request, token: str):
        s = session_or_redirect(token)
        days = state.data.days
        return TEMPLATES.TemplateResponse(request, "about.html", {
            **ctx(s), "s": settings, "dim": state.data.ft.dim, "n_papers": state.data.n_papers,
            "first_day": f"{days[0].date} … {days[-1].date} ({len(days)} frozen announcement days)"})

    def static_report(name: str) -> HTMLResponse:
        path = reports_dir / f"{name}.html"
        if not path.exists():
            return HTMLResponse(f"<p>The {name} report has not been published yet.</p>", status_code=404)
        return HTMLResponse(path.read_text(encoding="utf-8"))

    @app.get("/report", response_class=HTMLResponse)
    def report():
        return static_report("report")

    @app.get("/simulation", response_class=HTMLResponse)
    def simulation():
        return static_report("simulation")

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "days": len(state.data.days), "papers": state.data.n_papers, "sessions": len(state.sessions)}

    return app
