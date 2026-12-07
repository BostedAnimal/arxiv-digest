"""The Jinja environment shared by the local app, the server demo and the in-browser demo.

Plain jinja2 (no FastAPI), so the static GitHub Pages demo can render the same templates inside
Pyodide.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import jinja2

from ..features.transform import split_authors


def _fmt_day(iso: str) -> str:
    return date.fromisoformat(iso).strftime("%a %d %b %Y")


def _authors(s: str, n: int = 6) -> str:
    parts = split_authors(s)
    return ", ".join(parts) if len(parts) <= n else ", ".join(parts[:n]) + f" + {len(parts) - n} more"


JINJA = jinja2.Environment(loader=jinja2.FileSystemLoader(Path(__file__).parent / "templates"), autoescape=True)
JINJA.filters["day"] = _fmt_day
JINJA.filters["authors"] = _authors
# Defaults for the local app; the demos override them per page:
#   base     URL prefix of the app's own pages ("/s/<token>" in the server demo, "#" in the browser demo)
#   demo     public demo wording and controls; paper links go straight to arXiv (no click logging)
#   htmx     load HTMX (the browser demo handles clicks itself)
JINJA.globals.update(base="", demo=False, htmx=True, report_url=None, simulation_url=None)
