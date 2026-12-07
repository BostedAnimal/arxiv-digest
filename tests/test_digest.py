"""Digest building and backlog rules on a synthetic database (no network, no embedding model)."""

from datetime import date

import numpy as np
import pytest

from arxiv_digest.features.transform import metadata_raw
from arxiv_digest.rank.digest import _place, backlog_days, digest_items, next_digest, record_vote



def test_first_digest_is_random_50_from_latest_complete_day(setup):
    s, conn = setup
    nd = next_digest(conn, s, today_local=date(2026, 11, 12), today_utc=date(2026, 11, 12), log=lambda *_: None)
    d = conn.execute("SELECT * FROM digests WHERE digest_no = ?", (nd.digest_no,)).fetchone()
    assert nd.digest_no == 1 and nd.built_now
    assert d["announce_date"] == "2026-11-11"          # latest day strictly before today (UTC)
    items = digest_items(conn, 1)
    assert len(items) == 50 and {r["slot_type"] for r in items} == {"random"}
    props = conn.execute("SELECT DISTINCT propensity FROM impressions WHERE digest_no = 1").fetchall()
    assert [p[0] for p in props] == [pytest.approx(50 / 120)]


def test_same_day_reopens_and_backlog_is_one_per_day_oldest_first(setup):
    s, conn = setup
    quiet = lambda *_: None  # noqa: E731
    first = next_digest(conn, s, date(2026, 11, 10), date(2026, 11, 10), log=quiet)  # starts at 11-09
    assert conn.execute("SELECT announce_date FROM digests WHERE digest_no=1").fetchone()[0] == "2026-11-09"
    again = next_digest(conn, s, date(2026, 11, 10), date(2026, 11, 10), log=quiet)
    assert again.digest_no == first.digest_no and not again.built_now

    # User comes back three days later: 11-10, 11-11, 11-12 are all complete -> oldest first, one per day.
    nd = next_digest(conn, s, date(2026, 11, 13), date(2026, 11, 13), log=quiet)
    assert conn.execute("SELECT announce_date FROM digests WHERE digest_no=?", (nd.digest_no,)).fetchone()[0] == "2026-11-10"
    assert nd.backlog_after == 2
    assert next_digest(conn, s, date(2026, 11, 13), date(2026, 11, 13), log=quiet).digest_no == nd.digest_no
    nd2 = next_digest(conn, s, date(2026, 11, 14), date(2026, 11, 14), log=quiet)
    assert conn.execute("SELECT announce_date FROM digests WHERE digest_no=?", (nd2.digest_no,)).fetchone()[0] == "2026-11-11"
    assert backlog_days(conn, date(2026, 11, 14)) == ["2026-11-12"]


def test_partial_harvest_day_is_not_complete(setup):
    """A day only counts once a harvest of every OAI set has fully succeeded up to it."""
    from arxiv_digest.db import set_meta
    s, conn = setup
    today = date(2026, 11, 13)
    assert backlog_days(conn, today) == ["2026-11-12"]                    # never harvested: no extra rule
    conn.execute("INSERT INTO harvest_runs(set_spec, from_date, started_at) VALUES ('cs', '2026-11-10', 'x')")
    assert backlog_days(conn, today) == []                                # started, never fully succeeded
    set_meta(conn, "complete_through", "2026-11-11")                      # e.g. stat stopped a day earlier
    assert backlog_days(conn, today) == ["2026-11-11"]
    set_meta(conn, "complete_through", "2026-11-12")
    assert backlog_days(conn, today) == ["2026-11-12"]


def test_ranked_digest_slots_and_learning(setup):
    s, conn = setup
    quiet = lambda *_: None  # noqa: E731
    next_digest(conn, s, date(2026, 11, 10), date(2026, 11, 10), log=quiet)
    # Like every cs.CV paper, dislike the rest.
    for r in digest_items(conn, 1):
        record_vote(conn, 1, r["id"], 1 if r["primary_cat"] == "cs.CV" else -1)
    nd = next_digest(conn, s, date(2026, 11, 11), date(2026, 11, 11), log=quiet)
    items = digest_items(conn, nd.digest_no)
    slots = [r["slot_type"] for r in items]
    assert len(items) == 25
    assert slots.count("exploit") == 19 and slots.count("explore") == 4 and slots.count("random") == 2
    assert all(t == "exploit" for t in slots[:5])                 # protected top ranks
    top = [r for r in items if r["slot_type"] == "exploit"][:10]
    assert sum(r["primary_cat"] == "cs.CV" for r in top) >= 7     # it learned the preference
    snap = conn.execute("SELECT n_labels FROM model_snapshots s JOIN digests d ON d.snapshot_id = s.id "
                        "WHERE d.digest_no = ?", (nd.digest_no,)).fetchone()
    assert snap[0] == 50


def test_undo_removes_label(setup):
    s, conn = setup
    next_digest(conn, s, date(2026, 11, 10), date(2026, 11, 10), log=lambda *_: None)
    pid = digest_items(conn, 1)[0]["id"]
    record_vote(conn, 1, pid, 1)
    record_vote(conn, 1, pid, -1)
    assert conn.execute("SELECT label FROM current_feedback").fetchall()[0][0] == -1
    record_vote(conn, 1, pid, 0)
    assert conn.execute("SELECT COUNT(*) FROM current_feedback").fetchone()[0] == 0


def test_place_keeps_exploit_order_and_protects_top():
    rng = np.random.default_rng(3)
    order = _place(list(range(19)), [100, 101, 102, 103, 200, 201], 25, 5, rng)
    assert order[:5] == [0, 1, 2, 3, 4]
    assert [i for i in order if i < 100] == list(range(19))
    assert sorted(i for i in order if i >= 100) == [100, 101, 102, 103, 200, 201]
    assert _place([0, 1], [5, 6, 7, 8], 25, 5, rng).__len__() == 6  # tiny pool does not crash


def test_metadata_flags():
    m = metadata_raw("cs.LG stat.ML", "A; B; C", "Code at github.com/a/b", "Accepted at NeurIPS 2026")
    assert m[0] == 1 and m[1] == 1
    assert metadata_raw("cs.LG", "A", "plain", None)[:2].tolist() == [0, 0]
