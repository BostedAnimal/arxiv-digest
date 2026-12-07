"""OAI-PMH harvester for new arXiv papers.

Observed behaviour of https://oaipmh.arxiv.org/oai (Nov 2026), which the filter below relies on:
- Each record's <datestamp> is the day it was (re)announced. Revisions and new cross-lists of
  old papers also get a fresh datestamp, so "datestamp = D" is NOT the same as "new on D".
- The arXiv metadata format always carries <updated>, so its presence says nothing.
- A paper counts as *new* if it was created at most `max_age_days` before its datestamp AND
  its arXiv id (yymm prefix) is from the creation month or the month before.
- Each new paper is stored once (first time seen); its datestamp becomes its announce_date.
"""

from __future__ import annotations

import re
import sqlite3
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, timedelta

from ..config import Settings
from ..db import get_meta, set_meta, utcnow_iso
from .http import ArxivClient

NS = {"o": "http://www.openarchives.org/OAI/2.0/", "a": "http://arxiv.org/OAI/arXiv/"}
NEW_STYLE_ID = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}$")
_WS = re.compile(r"\s+")


@dataclass
class Record:
    id: str
    datestamp: date
    created: date
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    comments: str | None

    @property
    def primary_cat(self) -> str:
        return self.categories[0]


def _clean(text: str | None) -> str:
    return _WS.sub(" ", text or "").strip()


def parse_page(xml_bytes: bytes) -> tuple[list[Record], str | None]:
    """Parse one ListRecords page. Returns (records, resumption token or None)."""
    root = ET.fromstring(xml_bytes)
    err = root.find("o:error", NS)
    if err is not None:
        if err.get("code") == "noRecordsMatch":
            return [], None
        raise RuntimeError(f"OAI-PMH error {err.get('code')}: {_clean(err.text)}")

    records: list[Record] = []
    for rec in root.iterfind(".//o:record", NS):
        header = rec.find("o:header", NS)
        if header is None or header.get("status") == "deleted":
            continue
        m = rec.find("o:metadata/a:arXiv", NS)
        if m is None:
            continue
        authors = []
        for a in m.iterfind("a:authors/a:author", NS):
            parts = [_clean(a.findtext("a:forenames", "", NS)), _clean(a.findtext("a:keyname", "", NS)),
                     _clean(a.findtext("a:suffix", "", NS))]
            authors.append(" ".join(p for p in parts if p))
        records.append(Record(
            id=_clean(m.findtext("a:id", "", NS)),
            datestamp=date.fromisoformat(_clean(header.findtext("o:datestamp", "", NS))),
            created=date.fromisoformat(_clean(m.findtext("a:created", "", NS))),
            title=_clean(m.findtext("a:title", "", NS)),
            abstract=_clean(m.findtext("a:abstract", "", NS)),
            authors=authors,
            categories=_clean(m.findtext("a:categories", "", NS)).split(),
            comments=_clean(m.findtext("a:comments", None, NS)) or None,
        ))

    tok = root.find(".//o:resumptionToken", NS)
    token = (tok.text or "").strip() if tok is not None else ""
    return records, token or None


def is_new(rec: Record, max_age_days: int) -> bool:
    if (rec.datestamp - rec.created).days > max_age_days or rec.created > rec.datestamp:
        return False
    m = NEW_STYLE_ID.match(rec.id)
    if not m:
        return False  # old-style ids (e.g. cs/0101001) are never new today
    id_month = (2000 + int(m.group(1))) * 12 + int(m.group(2))
    created_month = rec.created.year * 12 + rec.created.month
    return created_month - 1 <= id_month <= created_month


def in_categories(rec: Record, categories: tuple[str, ...]) -> bool:
    return any(c in categories for c in rec.categories)


def store(conn: sqlite3.Connection, rec: Record) -> bool:
    cur = conn.execute(
        """INSERT OR IGNORE INTO papers
           (id, title, abstract, authors, categories, primary_cat, comments, created, announce_date, harvested_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (rec.id, rec.title, rec.abstract, "; ".join(rec.authors), " ".join(rec.categories), rec.primary_cat,
         rec.comments, rec.created.isoformat(), rec.datestamp.isoformat(), utcnow_iso()),
    )
    return cur.rowcount == 1


def harvest_set(conn: sqlite3.Connection, client: ArxivClient, settings: Settings, set_spec: str,
                today: date, log=print, until: date | None = None) -> int:
    """Harvest one OAI set from its last harvested datestamp (inclusive) up to now, or up to `until` (inclusive)."""
    key = f"harvest_from:{set_spec}"
    from_date = get_meta(conn, key) or (today - timedelta(days=settings.initial_harvest_days)).isoformat()
    run_id = conn.execute(
        "INSERT INTO harvest_runs(set_spec, from_date, started_at) VALUES (?, ?, ?)",
        (set_spec, from_date, utcnow_iso()),
    ).lastrowid
    conn.commit()

    params: dict = {"verb": "ListRecords", "metadataPrefix": "arXiv", "set": set_spec, "from": from_date}
    if until is not None:
        params["until"] = until.isoformat()
    n_records = n_new = 0
    max_ds: date | None = None
    page = 0
    try:
        while True:
            records, token = parse_page(client.get(settings.oai_url, params))
            page += 1
            for rec in records:
                n_records += 1
                max_ds = rec.datestamp if max_ds is None or rec.datestamp > max_ds else max_ds
                if is_new(rec, settings.new_paper_max_age_days) and in_categories(rec, settings.categories):
                    n_new += store(conn, rec)
            conn.commit()
            log(f"  [{set_spec}] page {page}: {n_records} records scanned, {n_new} new papers stored")
            if not token:
                break
            params = {"verb": "ListRecords", "resumptionToken": token}
    except Exception as e:
        conn.execute("UPDATE harvest_runs SET n_records=?, n_new=?, error=?, finished_at=? WHERE id=?",
                     (n_records, n_new, repr(e), utcnow_iso(), run_id))
        conn.commit()
        raise

    # Next run re-fetches the last datestamp (inclusive) in case that day was still being written.
    if max_ds is not None:
        set_meta(conn, key, max_ds.isoformat())
    conn.execute(
        "UPDATE harvest_runs SET n_records=?, n_new=?, max_datestamp=?, ok=1, finished_at=? WHERE id=?",
        (n_records, n_new, max_ds.isoformat() if max_ds else None, utcnow_iso(), run_id),
    )
    conn.commit()
    return n_new


def harvest(conn: sqlite3.Connection, settings: Settings, today: date, client: ArxivClient | None = None,
            log=print, until: date | None = None) -> int:
    own = client is None
    client = client or ArxivClient(delay_s=settings.request_delay_s)
    try:
        n_new = sum(harvest_set(conn, client, settings, s, today, log, until) for s in settings.oai_sets)
    finally:
        if own:
            client.close()
    # Every set succeeded: days up to the oldest set's last datestamp are complete (read by backlog_days).
    reached = [get_meta(conn, f"harvest_from:{s}") for s in settings.oai_sets]
    if None not in reached:
        set_meta(conn, "complete_through", min(reached))
        conn.commit()
    return n_new
