"""Public demo: export from a synthetic DB, then drive the demo app like a visitor."""

import re
from datetime import date

from fastapi.testclient import TestClient

from arxiv_digest.deploy import export_demo, pick_days, stage_space
from arxiv_digest.web.demo import create_demo_app


def _demo(setup, tmp_path, reports=True):
    s, conn = setup
    db = export_demo(conn, s, tmp_path / "demo.sqlite", n_days=3, today_utc=date(2026, 11, 12), log=lambda *_: None)
    rep = tmp_path / "reports"
    rep.mkdir()
    if reports:
        (rep / "simulation.html").write_text("<h1>sim</h1>")
    return s, conn, db, TestClient(create_demo_app(db, rep), follow_redirects=False)


def test_export_contains_only_public_data(setup, tmp_path):
    s, conn = setup
    assert pick_days(conn, 3, date(2026, 11, 12)) == ["2026-11-09", "2026-11-10", "2026-11-11"]
    import sqlite3
    db = export_demo(conn, s, tmp_path / "demo.sqlite", n_days=3, today_utc=date(2026, 11, 12), log=lambda *_: None)
    d = sqlite3.connect(db)
    assert d.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 360
    for table in ("digests", "impressions", "feedback_events", "model_snapshots", "clicks"):
        assert d.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    assert d.execute("SELECT COUNT(*) FROM feature_transform").fetchone()[0] == 1
    # the source DB is untouched (no transform fitted there)
    assert conn.execute("SELECT COUNT(*) FROM feature_transform").fetchone()[0] == 0


def test_visitor_flow(setup, tmp_path):
    _, _, _, client = _demo(setup, tmp_path)
    r = client.get("/")
    assert r.status_code == 303
    base = r.headers["location"].rstrip("/")
    page = client.get(base + "/").text
    assert "Digest #1" in page and "Public demo" in page and "day 1 of 3" in page
    assert 'href="/simulation"' in page and 'href="/report"' not in page    # only published reports are linked
    ids = re.findall(r'hx-post="' + re.escape(base) + r'/vote/1/([^"]+)"', page)[::2]
    assert len(ids) == 50

    # like papers with a code link (synthetic: every 7th), dislike the rest
    for pid in ids:
        liked = int(pid.split(".")[1]) % 7 == 0
        assert client.post(f"{base}/vote/1/{pid}", data={"label": "up" if liked else "down"}).status_code == 200
    first = "up" if int(ids[0].split(".")[1]) % 7 == 0 else "down"
    toggled = client.post(f"{base}/vote/1/{ids[0]}", data={"label": first}).text    # same label again: undo
    assert "49 votes learned" in toggled

    assert client.post(f"{base}/next").status_code == 303
    page2 = client.get(base + "/").text
    assert "Digest #2" in page2 and "day 2 of 3" in page2 and "Why:" in page2
    for path in ("/stats", "/history", "/about", "/digest/1"):
        assert client.get(base + path).status_code == 200, path
    assert client.get("/simulation").status_code == 200 and client.get("/report").status_code == 404

    client.post(f"{base}/next")
    assert "Last demo day reached" in client.get(base + "/").text
    client.post(f"{base}/next")                                    # past the end: stays on the last day
    assert "day 3 of 3" in client.get(base + "/").text


def test_unknown_session_and_isolation(setup, tmp_path):
    _, _, _, client = _demo(setup, tmp_path)
    assert client.get("/s/nope/").status_code == 307
    # after a Space restart: forms must be redirected with GET (303), HTMX votes must navigate (HX-Redirect)
    r = client.post("/s/nope/next")
    assert r.status_code == 303 and r.headers["location"] == "/"
    r = client.post("/s/nope/vote/1/x", data={"label": "up"}, headers={"HX-Request": "true"})
    assert r.status_code == 200 and r.headers["hx-redirect"] == "/"
    a = client.get("/").headers["location"].rstrip("/")
    b = client.get("/").headers["location"].rstrip("/")
    assert a != b
    pid = re.findall(r'/vote/1/([^"]+)"', client.get(a + "/").text)[0]
    client.post(f"{a}/vote/1/{pid}", data={"label": "up"})
    assert "1 vote learned" in client.get(a + "/").text
    assert "0 votes learned" in client.get(b + "/").text           # visitors never share a model


def test_static_site_runs_same_demo_in_browser_entry_points(setup, tmp_path, monkeypatch):
    """build_site writes a self-contained site; static_demo (what Pyodide calls) drives it like a visitor."""
    import json
    import zipfile

    from arxiv_digest import deploy
    from arxiv_digest.web import static_demo

    s, conn = setup
    monkeypatch.setattr(deploy, "export_demo", lambda c, st, out, n, today, log: export_demo(
        c, st, out, n_days=3, today_utc=date(2026, 11, 12), log=lambda *_: None))
    sim = tmp_path / "simulation.html"
    sim.write_text("<h1>sim</h1>")
    site = deploy.build_site(conn, s, tmp_path / "site", 3, date(2026, 11, 12), [sim, tmp_path / "report.html"],
                             log=lambda *_: None)
    index = (site / "index.html").read_text(encoding="utf-8")
    assert '"simulation_url": "simulation.html"' in index and '"report_url": null' in index
    names = zipfile.ZipFile(site / "arxiv_digest.zip").namelist()
    assert "arxiv_digest/web/static_demo.py" in names and "arxiv_digest/web/templates/digest.html" in names
    assert not any("__pycache__" in n for n in names)

    static_demo.start(str(site / "data"), None, "simulation.html")
    page = static_demo.page("/")
    assert "Digest #1" in page and "day 1 of 3" in page and "htmx.org" not in page and "your browser" in page
    assert 'href="#/history"' in page and 'href="simulation.html"' in page and "https://arxiv.org/abs/" in page
    ids = re.findall(r'hx-post="#/vote/1/([^"]+)"', page)[::2]
    for pid in ids[:20]:
        out = json.loads(static_demo.vote(1, pid, "up" if int(pid.split(".")[1]) % 7 == 0 else "down"))
    assert set(out) == {"card", "progress", "status"} and "20 votes learned" in out["status"]
    static_demo.next_day(1)
    static_demo.next_day(1)                               # resubmitted form: still day 2
    page2 = static_demo.page("/")
    assert "Digest #2" in page2 and "day 2 of 3" in page2 and "Why:" in page2
    for route in ("/history", "/stats", "/about", "/digest/1", "/digest/99"):
        assert "<html" in static_demo.page(route)
    static_demo.reset()
    assert "day 1 of 3" in static_demo.page("/") and "0 votes learned" in static_demo.page("/")


def test_stage_space(setup, tmp_path):
    _, _, db, _ = _demo(setup, tmp_path)
    build = stage_space(tmp_path / "build", db, [tmp_path / "reports" / "simulation.html"], log=lambda *_: None)
    assert (build / "Dockerfile").exists() and (build / "demo.sqlite").exists()
    assert "sdk: docker" in (build / "README.md").read_text(encoding="utf-8")
    assert (build / "arxiv_digest" / "web" / "demo.py").exists()
    assert (build / "reports" / "simulation.html").exists()
