"""Entry points for the static GitHub Pages demo, called from site/index.html through Pyodide.

Everything runs in the visitor's browser: demo_core (the real ranking code) keeps one visitor
session in memory, and the shared Jinja templates render the pages. Nothing is sent anywhere.
Routes are URL hashes: #/, #/digest/2, #/history, #/stats, #/about.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import Settings
from .demo_core import DemoData, DemoState, Session
from .render import JINJA

_state: DemoState | None = None
_session: Session | None = None


def start(bundle_dir: str, report_url: str | None = None, simulation_url: str | None = None) -> None:
    global _state, _session
    _state = DemoState(DemoData.from_bundle(Path(bundle_dir)), Settings(), base=lambda s: "#",
                       model_home="your browser (nothing is sent anywhere)",
                       report_url=report_url or None, simulation_url=simulation_url or None)
    _session = _state.new()


def _render(template: str, ctx: dict) -> str:
    return JINJA.get_template(template).render({**ctx, "htmx": False})


def page(route: str) -> str:
    """Full HTML page for a hash route such as '/history' or '/digest/2' (anything unknown: today's digest)."""
    parts = route.strip("#/").split("/")
    views = {"history": _state.history_page, "stats": _state.stats_page, "about": _state.about_page}
    if parts[0] in views:
        return _render(*views[parts[0]](_session))
    if parts[0] == "digest" and len(parts) == 2 and parts[1].isdigit():
        try:
            return _render(*_state.digest_page(_session, int(parts[1])))
        except LookupError:
            pass
    return _render(*_state.digest_page(_session))


def vote(no: int, paper_id: str, label: str) -> str:
    """JSON with the re-rendered card, progress bar and status line (what HTMX swaps in the local app)."""
    _, ctx = _state.vote(_session, no, paper_id, label)
    return json.dumps({part: _render(template, ctx) for part, template in
                       (("card", "_card.html"), ("progress", "_progress.html"), ("status", "_status.html"))})


def next_day(seen_day: int) -> None:
    _state.build_next(_session, seen_day=seen_day)


def reset() -> None:
    global _session
    _session = _state.new()
    _state.sessions.clear()
    _state.sessions[_session.token] = _session
