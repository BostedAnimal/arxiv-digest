"""Local web UI: today's digest with thumbs up/down (HTMX), history, stats, configuration."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ..config import Settings
from ..db import connect, get_meta
from ..eval.metrics import slot_rates
from ..eval.prequential import digest_metrics
from ..features.transform import load_transform, split_authors
from ..rank.digest import backlog_days, digest_items, record_vote
from ..rank.explain import explain_digest, feature_groups

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


def _fmt_day(iso: str) -> str:
    return date.fromisoformat(iso).strftime("%a %d %b %Y")


def _authors(s: str, n: int = 6) -> str:
    parts = split_authors(s)
    return ", ".join(parts) if len(parts) <= n else ", ".join(parts[:n]) + f" + {len(parts) - n} more"


TEMPLATES.env.filters["day"] = _fmt_day
TEMPLATES.env.filters["authors"] = _authors
TEMPLATES.env.globals.update(base="", demo=False)  # the public demo overrides both per request


def digest_summary(conn: sqlite3.Connection, digest_no: int) -> dict:
    d = conn.execute("SELECT * FROM digests WHERE digest_no = ?", (digest_no,)).fetchone()
    counts = conn.execute(
        """SELECT COUNT(f.label) AS rated, COALESCE(SUM(f.label = 1), 0) AS ups
           FROM impressions i LEFT JOIN current_feedback f ON f.digest_no = i.digest_no AND f.paper_id = i.paper_id
           WHERE i.digest_no = ?""", (digest_no,)).fetchone()
    return {**dict(d), "rated": counts["rated"], "ups": counts["ups"]}


def stats_rows(conn: sqlite3.Connection) -> list[dict]:
    """Per-digest learning signals for the live stats page, from the report's own per-digest metrics."""
    return [{"digest_no": m["digest_no"], "announce_date": m["announce_date"], "n_labels": m["labels_before"],
             "trace_cov": m["trace_cov"], **slot_rates(m["shown"], m["kind"])} for m in digest_metrics(conn)]


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="arXiv digest", docs_url=None, redoc_url=None)

    def db() -> sqlite3.Connection:
        return connect(settings.db_path)

    # The server never harvests or builds digests (`start` does that before serving, under the same
    # lock), so the frozen transform and the harvest/backlog status only change with the UTC date.
    cache: dict = {}

    def groups(conn):
        if "groups" not in cache:
            ft = load_transform(conn)
            if ft is None:
                return None  # no digest built yet; try again next request
            cache["groups"], cache["dim"] = feature_groups(ft), ft.dim
        return cache["groups"]

    def why(conn, digest_no: int, only: str | None = None) -> dict:
        g = groups(conn)
        return explain_digest(conn, digest_no, g, only) if g else {}

    def harvest_status(conn) -> dict:
        today = datetime.now(timezone.utc).date()
        if cache.get("status_day") != today:
            last = conn.execute("SELECT finished_at FROM harvest_runs WHERE ok = 1 ORDER BY id DESC LIMIT 1").fetchone()
            cache["status_day"], cache["status"] = today, {
                "last_harvest": last["finished_at"][:16].replace("T", " ") + " UTC" if last else "never",
                "backlog": len(backlog_days(conn, today))}
        return cache["status"]

    def common(conn) -> dict:
        return {"n_labels": conn.execute("SELECT COUNT(*) FROM current_feedback").fetchone()[0],
                "followed": settings.categories, **harvest_status(conn)}

    def render_digest(request: Request, conn, digest_no: int) -> HTMLResponse:
        if conn.execute("SELECT 1 FROM digests WHERE digest_no = ?", (digest_no,)).fetchone() is None:
            raise HTTPException(404, f"Digest #{digest_no} does not exist")
        latest = conn.execute("SELECT MAX(digest_no) FROM digests").fetchone()[0]
        return TEMPLATES.TemplateResponse(request, "digest.html", {
            **common(conn), "d": digest_summary(conn, digest_no), "items": digest_items(conn, digest_no),
            "why": why(conn, digest_no), "is_latest": digest_no == latest,
        })

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        with closing(db()) as conn:
            row = conn.execute("SELECT MAX(digest_no) FROM digests").fetchone()
            if row[0] is None:
                return TEMPLATES.TemplateResponse(request, "empty.html", common(conn))
            return render_digest(request, conn, row[0])

    @app.get("/digest/{digest_no}", response_class=HTMLResponse)
    def digest_page(request: Request, digest_no: int):
        with closing(db()) as conn:
            return render_digest(request, conn, digest_no)

    @app.post("/vote/{digest_no}/{paper_id}", response_class=HTMLResponse)
    def vote(request: Request, digest_no: int, paper_id: str, label: str = Form(...)):
        wanted = {"up": 1, "down": -1}.get(label)
        if wanted is None:
            raise HTTPException(400, "label must be up or down")
        with closing(db()) as conn:
            shown = digest_items(conn, digest_no, paper_id)
            if not shown:
                raise HTTPException(404, "paper was not shown in this digest")
            # Clicking the active button again undoes the vote.
            record_vote(conn, digest_no, paper_id, 0 if shown[0]["label"] == wanted else wanted)
            return TEMPLATES.TemplateResponse(request, "_vote_response.html", {
                **common(conn), "r": digest_items(conn, digest_no, paper_id)[0], "d": digest_summary(conn, digest_no),
                "why": why(conn, digest_no, only=paper_id),
            })

    @app.get("/go/{digest_no}/{paper_id}/{kind}")
    def go(digest_no: int, paper_id: str, kind: str):
        if kind not in ("abs", "pdf"):
            raise HTTPException(400)
        with closing(db()) as conn:
            conn.execute("INSERT INTO clicks(digest_no, paper_id, kind, ts) VALUES (?, ?, ?, datetime('now'))",
                         (digest_no, paper_id, kind))
            conn.commit()
        return RedirectResponse(f"https://arxiv.org/{kind}/{paper_id}", status_code=302)

    @app.get("/history", response_class=HTMLResponse)
    def history(request: Request):
        with closing(db()) as conn:
            rows = [digest_summary(conn, r[0]) for r in
                    conn.execute("SELECT digest_no FROM digests ORDER BY digest_no DESC")]
            return TEMPLATES.TemplateResponse(request, "history.html", {**common(conn), "rows": rows})

    @app.get("/stats", response_class=HTMLResponse)
    def stats(request: Request):
        with closing(db()) as conn:
            return TEMPLATES.TemplateResponse(request, "stats.html", {**common(conn), "rows": stats_rows(conn)})

    @app.get("/about", response_class=HTMLResponse)
    def about(request: Request):
        with closing(db()) as conn:
            groups(conn)
            return TEMPLATES.TemplateResponse(request, "about.html", {
                **common(conn), "s": settings, "dim": cache.get("dim"),
                "first_day": get_meta(conn, "first_announce_date"),
                "n_papers": conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0],
            })

    return app
