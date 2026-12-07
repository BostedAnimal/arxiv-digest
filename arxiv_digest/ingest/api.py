"""arXiv API client (Atom feed): metadata lookups by id and a latest-submissions fallback."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .http import ArxivClient

NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_WS = re.compile(r"\s+")
_ID = re.compile(r"arxiv\.org/abs/(.+?)(v\d+)?$")


@dataclass
class ApiEntry:
    id: str
    version: str | None
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published: str
    updated: str
    comments: str | None


def parse_feed(xml_bytes: bytes) -> list[ApiEntry]:
    root = ET.fromstring(xml_bytes)
    out = []
    for e in root.iterfind("atom:entry", NS):
        m = _ID.search((e.findtext("atom:id", "", NS)).strip())
        if not m:
            continue
        primary = e.find("arxiv:primary_category", NS)
        cats = [c.get("term") for c in e.iterfind("atom:category", NS)]
        if primary is not None and primary.get("term") in cats:
            cats.remove(primary.get("term"))
            cats.insert(0, primary.get("term"))
        out.append(ApiEntry(
            id=m.group(1),
            version=m.group(2),
            title=_WS.sub(" ", e.findtext("atom:title", "", NS)).strip(),
            abstract=_WS.sub(" ", e.findtext("atom:summary", "", NS)).strip(),
            authors=[_WS.sub(" ", a.findtext("atom:name", "", NS)).strip() for a in e.iterfind("atom:author", NS)],
            categories=cats,
            published=e.findtext("atom:published", "", NS)[:10],
            updated=e.findtext("atom:updated", "", NS)[:10],
            comments=(_WS.sub(" ", e.findtext("arxiv:comment", "", NS)).strip() or None),
        ))
    return out


def fetch_by_ids(client: ArxivClient, api_url: str, ids: list[str]) -> list[ApiEntry]:
    """Look up metadata for specific arXiv ids (batched, 100 per request)."""
    out: list[ApiEntry] = []
    for i in range(0, len(ids), 100):
        batch = ids[i:i + 100]
        out += parse_feed(client.get(api_url, {"id_list": ",".join(batch), "max_results": len(batch)}))
    return out


def latest(client: ArxivClient, api_url: str, categories: tuple[str, ...], max_results: int = 500) -> list[ApiEntry]:
    """Most recent submissions in the given categories (fallback if OAI-PMH lags)."""
    query = " OR ".join(f"cat:{c}" for c in categories)
    return parse_feed(client.get(api_url, {
        "search_query": query, "sortBy": "submittedDate", "sortOrder": "descending", "max_results": max_results,
    }))
