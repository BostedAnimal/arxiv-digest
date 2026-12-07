from datetime import date

from fastapi.testclient import TestClient

from arxiv_digest.rank.digest import digest_items, next_digest
from arxiv_digest.web.app import create_app


def _client(setup):
    s, conn = setup
    return s, conn, TestClient(create_app(s), follow_redirects=False)


def test_empty_home(setup):
    _, _, client = _client(setup)
    r = client.get("/")
    assert r.status_code == 200 and "No digest yet" in r.text


def test_digest_page_and_vote_toggle(setup):
    s, conn, client = _client(setup)
    next_digest(conn, s, date(2026, 11, 10), date(2026, 11, 10), log=lambda *_: None)
    page = client.get("/")
    assert page.status_code == 200 and "Digest #1" in page.text and "at random" in page.text
    pid = digest_items(conn, 1)[0]["id"]

    r = client.post(f"/vote/1/{pid}", data={"label": "up"})
    assert r.status_code == 200 and "vote up active" in r.text and "1 vote learned" in r.text
    assert conn.execute("SELECT label FROM current_feedback").fetchone()[0] == 1

    client.post(f"/vote/1/{pid}", data={"label": "down"})          # switch
    assert conn.execute("SELECT label FROM current_feedback").fetchone()[0] == -1
    client.post(f"/vote/1/{pid}", data={"label": "down"})          # same button again = undo
    assert conn.execute("SELECT COUNT(*) FROM current_feedback").fetchone()[0] == 0

    assert client.post("/vote/1/9999.99999", data={"label": "up"}).status_code == 404
    assert client.post(f"/vote/1/{pid}", data={"label": "meh"}).status_code == 400


def test_click_is_logged_and_redirects(setup):
    s, conn, client = _client(setup)
    next_digest(conn, s, date(2026, 11, 10), date(2026, 11, 10), log=lambda *_: None)
    pid = digest_items(conn, 1)[0]["id"]
    r = client.get(f"/go/1/{pid}/pdf")
    assert r.status_code == 302 and r.headers["location"] == f"https://arxiv.org/pdf/{pid}"
    assert conn.execute("SELECT kind FROM clicks").fetchone()[0] == "pdf"


def test_other_pages_render_after_ranked_digest(setup):
    s, conn, client = _client(setup)
    next_digest(conn, s, date(2026, 11, 10), date(2026, 11, 10), log=lambda *_: None)
    for r in digest_items(conn, 1):
        client.post(f"/vote/1/{r['id']}", data={"label": "up" if r["primary_cat"] == "cs.CV" else "down"})
    next_digest(conn, s, date(2026, 11, 11), date(2026, 11, 11), log=lambda *_: None)
    page = client.get("/")
    assert "Digest #2" in page.text and "Why:" in page.text
    for path in ("/digest/1", "/history", "/stats", "/about"):
        assert client.get(path).status_code == 200, path
    assert client.get("/digest/99").status_code == 404


def test_catch_up_serves_days_back_to_back_and_report_says_so(setup):
    from arxiv_digest.eval.report import render_report
    from arxiv_digest.rank.digest import start_catch_up

    s, conn, client = _client(setup)
    start_catch_up(conn, ["2026-11-09", "2026-11-10", "2026-11-11"])
    next_digest(conn, s, date.today(), date(2026, 11, 13), log=lambda *_: None)
    days = lambda: [r[0] for r in conn.execute("SELECT announce_date FROM digests ORDER BY digest_no")]  # noqa: E731
    assert days() == ["2026-11-09"]
    client.post("/next")
    assert days() == ["2026-11-09"]                                    # not fully rated yet: no new digest

    def rate_all(no):
        page = ""
        for r in digest_items(conn, no):
            page = client.post(f"/vote/{no}/{r['id']}", data={"label": "up" if r["primary_cat"] == "cs.CV" else "down"}).text
        return page

    assert "Next announcement day" in rate_all(1) and "(2 left)" in client.get("/").text
    assert client.post("/next").status_code == 303 and days() == ["2026-11-09", "2026-11-10"]
    rate_all(2)
    client.post("/next")
    assert days() == ["2026-11-09", "2026-11-10", "2026-11-11"]    # 2026-11-12 is outside the catch-up block
    assert "Next announcement day" not in rate_all(3)
    assert "rated back to back in catch-up mode, on 1 calendar day" in render_report(conn, s)
