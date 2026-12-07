from datetime import date

from arxiv_digest.ingest.oai import Record, in_categories, is_new, parse_page

PAGE = b"""<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
  <ListRecords>
    <record>
      <header><identifier>oai:arXiv.org:2611.01234</identifier><datestamp>2026-11-11</datestamp></header>
      <metadata>
        <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
          <id>2611.01234</id><created>2026-11-10</created><updated>2026-11-11</updated>
          <authors>
            <author><keyname>Doe</keyname><forenames>Jane</forenames></author>
            <author><keyname>Roe</keyname><forenames>Rick</forenames><suffix>Jr</suffix></author>
          </authors>
          <title>A   new
             method</title>
          <categories>cs.LG stat.ML</categories>
          <comments>Accepted at ICLR 2027</comments>
          <abstract>  We propose
            something. </abstract>
        </arXiv>
      </metadata>
    </record>
    <record>
      <header status="deleted"><identifier>oai:arXiv.org:2611.09999</identifier><datestamp>2026-11-11</datestamp></header>
    </record>
    <record>
      <header><identifier>oai:arXiv.org:2402.04251</identifier><datestamp>2026-11-11</datestamp></header>
      <metadata>
        <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
          <id>2402.04251</id><created>2026-11-10</created><updated>2026-11-11</updated>
          <authors><author><keyname>Old</keyname><forenames>Paper</forenames></author></authors>
          <title>Revised</title><categories>cs.CL</categories><abstract>v3</abstract>
        </arXiv>
      </metadata>
    </record>
  </ListRecords>
  <resumptionToken cursor="0" completeListSize="3">verb%3DListRecords%26skip%3D3</resumptionToken>
</OAI-PMH>"""


def test_parse_page():
    records, token = parse_page(PAGE)
    assert token == "verb%3DListRecords%26skip%3D3"
    assert [r.id for r in records] == ["2611.01234", "2402.04251"]  # deleted record skipped
    r = records[0]
    assert r.title == "A new method"
    assert r.abstract == "We propose something."
    assert r.authors == ["Jane Doe", "Rick Roe Jr"]
    assert r.categories == ["cs.LG", "stat.ML"] and r.primary_cat == "cs.LG"
    assert r.datestamp == date(2026, 11, 11) and r.created == date(2026, 11, 10)


def test_no_records_match_is_empty():
    page = b"""<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><error code="noRecordsMatch">none</error></OAI-PMH>"""
    assert parse_page(page) == ([], None)


def _rec(id_, created, datestamp="2026-11-11", cats=("cs.LG",)):
    return Record(id_, date.fromisoformat(datestamp), date.fromisoformat(created), "t", "a", [], list(cats), None)


def test_is_new_rules():
    assert is_new(_rec("2611.01234", "2026-11-10"), 7)
    assert is_new(_rec("2610.99999", "2026-11-01", "2026-11-03"), 7)      # id from previous month: ok
    assert not is_new(_rec("2402.04251", "2026-11-10"), 7)                # revision of an old paper
    assert not is_new(_rec("2611.01234", "2026-10-01"), 7)                # too old
    assert not is_new(_rec("cs/0101001", "2026-11-10"), 7)                # old-style id
    assert not is_new(_rec("2611.01234", "2026-11-12"), 7)                # created after datestamp


def test_harvest_marks_days_complete_only_when_every_set_succeeds(tmp_path):
    from dataclasses import replace

    import httpx
    import pytest

    from arxiv_digest.config import Settings
    from arxiv_digest.db import connect, get_meta
    from arxiv_digest.ingest.http import ArxivClient
    from arxiv_digest.ingest.oai import harvest

    one_page = PAGE.replace(b'verb%3DListRecords%26skip%3D3', b"")
    stat_up = {"ok": False}

    def arxiv(request: httpx.Request) -> httpx.Response:
        if request.url.params["set"] == "stat" and not stat_up["ok"]:
            return httpx.Response(500)
        return httpx.Response(200, content=one_page)

    s = replace(Settings(), data_dir=tmp_path)
    conn = connect(s.db_path)
    client = ArxivClient(delay_s=0, max_retries=1, sleep=lambda _: None, transport=httpx.MockTransport(arxiv))
    with pytest.raises(httpx.HTTPStatusError):
        harvest(conn, s, date(2026, 11, 12), client=client, log=lambda *_: None)
    assert get_meta(conn, "harvest_from:cs") == "2026-11-11"
    assert get_meta(conn, "complete_through") is None                  # stat failed: nothing is complete
    stat_up["ok"] = True
    assert harvest(conn, s, date(2026, 11, 12), client=client, log=lambda *_: None) == 0  # already stored
    assert get_meta(conn, "complete_through") == "2026-11-11"


def test_harvest_until_is_sent_to_arxiv(tmp_path):
    from dataclasses import replace

    import httpx

    from arxiv_digest.config import Settings
    from arxiv_digest.db import connect
    from arxiv_digest.ingest.http import ArxivClient
    from arxiv_digest.ingest.oai import harvest

    seen = []

    def arxiv(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(200, content=PAGE.replace(b'verb%3DListRecords%26skip%3D3', b""))

    s = replace(Settings(), data_dir=tmp_path)
    client = ArxivClient(delay_s=0, sleep=lambda _: None, transport=httpx.MockTransport(arxiv))
    harvest(connect(s.db_path), s, date(2026, 11, 20), client=client, log=lambda *_: None, until=date(2026, 11, 19))
    assert [p.get("until") for p in seen] == ["2026-11-19", "2026-11-19"]   # one request per OAI set


def test_in_categories_includes_cross_lists():
    cats = ("cs.LG", "cs.CL")
    assert in_categories(_rec("2611.1", "2026-11-10", cats=("math.OC", "cs.LG")), cats)
    assert not in_categories(_rec("2611.1", "2026-11-10", cats=("math.OC",)), cats)
