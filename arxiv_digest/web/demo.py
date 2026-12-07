"""Server version of the public demo (FastAPI): visitor sessions live in server memory.

The published demo is the static GitHub Pages build (static_demo.py), which runs the same
demo_core in the visitor's browser. This server version is for running the demo locally or on a
host that runs Python (e.g. a paid Hugging Face Docker Space, see `digest deploy-space`).
Sessions are keyed by a random token in the URL (/s/<token>/...), not cookies, so it also works
inside an iframe. Visitor votes never touch the author's real model and are not written anywhere.

Run:  uvicorn arxiv_digest.web.demo:create_demo_app --factory --port 7860
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from ..config import ROOT, Settings
from .app import TEMPLATES
from .demo_core import DemoData, DemoState, Session


class SessionExpired(Exception):
    """Unknown token: the server restarted (sessions live in memory) or the session timed out."""


def create_demo_app(data_path: str | os.PathLike | None = None, reports_dir: str | os.PathLike | None = None) -> FastAPI:
    data_path = Path(data_path or os.environ.get("DEMO_DB", ROOT / "deploy" / "space" / "demo.sqlite"))
    reports_dir = Path(reports_dir or os.environ.get("DEMO_REPORTS", data_path.parent / "reports"))
    published = {name: f"/{name}" if (reports_dir / f"{name}.html").exists() else None for name in ("report", "simulation")}
    state = DemoState(DemoData.from_sqlite(data_path), Settings(), base=lambda s: f"/s/{s.token}",
                      model_home="this server's memory", report_url=published["report"],
                      simulation_url=published["simulation"])
    app = FastAPI(title="arXiv digest - demo", docs_url=None, redoc_url=None)

    def session(token: str) -> Session:
        s = state.get(token)
        if s is None:
            raise SessionExpired()
        return s

    def page(request: Request, name_ctx: tuple[str, dict]) -> HTMLResponse:
        return TEMPLATES.TemplateResponse(request, *name_ctx)

    @app.exception_handler(SessionExpired)
    def expired(request: Request, _: SessionExpired) -> Response:
        # HTMX (votes) would follow a plain redirect inside the XHR and swap a whole page into the card,
        # so tell it to navigate instead; forms (POST) need 303 so the browser follows with GET.
        if request.headers.get("HX-Request"):
            return Response(status_code=200, headers={"HX-Redirect": "/"})
        return RedirectResponse("/", status_code=303 if request.method == "POST" else 307)

    @app.get("/")
    def start():
        return RedirectResponse(f"/s/{state.new().token}/", status_code=303)

    @app.get("/s/{token}/", response_class=HTMLResponse)
    def home(request: Request, token: str):
        return page(request, state.digest_page(session(token)))

    @app.get("/s/{token}/digest/{no}", response_class=HTMLResponse)
    def digest_page(request: Request, token: str, no: int):
        try:
            return page(request, state.digest_page(session(token), no))
        except LookupError:
            raise HTTPException(404) from None

    @app.post("/s/{token}/vote/{no}/{paper_id}", response_class=HTMLResponse)
    def vote(request: Request, token: str, no: int, paper_id: str, label: str = Form(...)):
        try:
            return page(request, state.vote(session(token), no, paper_id, label))
        except ValueError:
            raise HTTPException(400) from None
        except LookupError:
            raise HTTPException(404) from None

    @app.post("/s/{token}/next")
    def next_day(token: str, day: int | None = Form(None)):
        state.build_next(session(token), seen_day=day)
        return RedirectResponse(f"/s/{token}/", status_code=303)

    @app.post("/s/{token}/reset")
    def reset():
        return RedirectResponse("/", status_code=303)

    @app.get("/s/{token}/history", response_class=HTMLResponse)
    def history(request: Request, token: str):
        return page(request, state.history_page(session(token)))

    @app.get("/s/{token}/stats", response_class=HTMLResponse)
    def stats(request: Request, token: str):
        return page(request, state.stats_page(session(token)))

    @app.get("/s/{token}/about", response_class=HTMLResponse)
    def about(request: Request, token: str):
        return page(request, state.about_page(session(token)))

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
