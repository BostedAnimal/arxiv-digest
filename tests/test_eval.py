import math
from datetime import date

import numpy as np

from arxiv_digest.eval.metrics import auc, bootstrap_ci, mean_ci, ndcg_at_k, precision_at_k, rank_by
from arxiv_digest.eval.prequential import digest_metrics
from arxiv_digest.eval.replay import fit_logistic, replay
from arxiv_digest.eval.report import lift_ci, render_report
from arxiv_digest.features.transform import FeatureTransform
from arxiv_digest.rank.digest import digest_items, next_digest, record_vote


def test_precision_and_ndcg():
    assert precision_at_k([1, -1, 1, -1], 2) == 0.5
    assert math.isnan(precision_at_k([], 10))
    assert ndcg_at_k([1, 1, -1], 3) == 1.0
    assert ndcg_at_k([-1, 1], 2) < 1.0
    assert math.isnan(ndcg_at_k([-1, -1], 2))


def test_auc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 4, 40).astype(float)   # many ties
    y = np.where(rng.random(40) < 0.4, 1, -1)
    pos, neg = s[y == 1], s[y == -1]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert math.isclose(auc(s, y), brute)
    assert auc([3, 2, 1], [1, -1, -1]) == 1.0
    assert math.isnan(auc([1, 2], [1, 1]))


def test_rank_by_and_intervals():
    assert rank_by([0.1, 0.9, 0.5], [-1, 1, -1]) == [1, -1, -1]
    point, lo, hi = bootstrap_ci(np.array([1] * 30 + [0] * 70), np.mean)
    assert point == 0.3 and lo < 0.3 < hi
    m, lo, hi = mean_ci([0.2, 0.4, 0.6])
    assert math.isclose(m, 0.4) and lo < m < hi
    lift, lo, hi = lift_ci([1, 1, -1, -1], [1, -1, -1, -1, -1, -1, -1, -1])
    assert math.isclose(lift, 4.0) and lo <= lift <= hi


def test_logistic_separates():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = np.where(X[:, 0] > 0, 1, -1)
    w = fit_logistic(X, y)
    assert auc(X @ w, y) > 0.95


def test_prequential_replay_and_report_end_to_end(setup):
    s, conn = setup
    quiet = lambda *_: None  # noqa: E731
    for day in (10, 11, 12):
        nd = next_digest(conn, s, date(2026, 11, day), date(2026, 11, day), log=quiet)
        for r in digest_items(conn, nd.digest_no):
            record_vote(conn, nd.digest_no, r["id"], 1 if r["primary_cat"] == "cs.CV" else -1)
    m = digest_metrics(conn)
    assert [d["kind"] for d in m] == ["random", "ranked", "ranked"]
    assert m[0]["labels_before"] == 0 and m[1]["labels_before"] == 50 and m[2]["labels_before"] == 75
    # AUC is NaN when the model learned so well that every shown paper was liked (only one class)
    good = lambda v: math.isnan(v) or v > 0.8  # noqa: E731
    assert m[2]["p_at_10"] >= 0.7 and good(m[2]["auc"])            # learned "likes cs.CV"
    assert m[0]["auc"] == 0.5                                        # prior snapshot: all scores tie
    assert m[1]["trace_cov"] < m[0]["trace_cov"]

    ft = FeatureTransform.from_blob(conn.execute("SELECT blob FROM feature_transform").fetchone()[0])
    rp = replay(conn, s, ft, n_random=20)
    assert good(rp["bayes_mean"][2]["auc"]) and good(rp["logistic"][2]["auc"])
    assert math.isnan(rp["random"][2]["auc"]) or abs(rp["random"][2]["auc"] - 0.5) < 0.15

    page = render_report(conn, s)
    assert "Does my arXiv digest learn what I like?" in page and page.count('class="chart"') == 4


def test_simulation_runs_all_policies(setup):
    from arxiv_digest.eval.simulate import run_one

    s, conn = setup
    for policy in ("thompson", "greedy", "random"):
        rs = run_one(conn, s, policy, user_seed=1, n_days=4, base_rate=0.1, noise=0.0)
        assert [r["digest"] for r in rs] == [1, 2, 3, 4]
        assert rs[1]["labels_before"] == 50 and rs[2]["labels_before"] == 75
        # with noise=0 the evaluation from logged votes equals the truth
        assert all(r["logged_p10"] == r["true_p10"] for r in rs)
    # the source database is never modified by a simulation
    assert conn.execute("SELECT COUNT(*) FROM digests").fetchone()[0] == 0


def test_drift_check_flags_only_the_loose_stretch():
    from arxiv_digest.eval.report import _drift_section

    cold = [1] * 10 + [-1] * 40                                   # 20% liked at the cold start
    m = [{"digest_no": 1, "random_labels": cold}] + [
        {"digest_no": n, "random_labels": [1, 1] if 6 <= n <= 9 else [-1, -1]} for n in range(2, 14)]
    html, any_drift, late_drift = _drift_section(m)
    assert any_drift and not late_drift and "In days 6–9 I was more generous" in html and "strict again" in html
    m_end = m[:1] + [{"digest_no": n, "random_labels": [1, 1] if n >= 10 else [-1, -1]} for n in range(2, 14)]
    assert _drift_section(m_end)[1:] == (True, True)
    m_same = m[:1] + [{"digest_no": n, "random_labels": [1, -1, -1, -1, -1]} for n in range(2, 14)]
    assert _drift_section(m_same)[1:] == (False, False)
