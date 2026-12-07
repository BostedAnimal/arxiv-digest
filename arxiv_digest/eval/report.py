"""HTML reports: the two-week real-use report and the simulated-user report."""

from __future__ import annotations

import html
import math
import sqlite3
from pathlib import Path

import numpy as np

from ..config import Settings
from ..features.transform import load_transform
from .charts import line_chart, page
from .metrics import bootstrap_ci, up_rate
from .prequential import digest_metrics
from .replay import RANKERS, replay


def _pct(v, digits=0) -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:.{digits}f}%"


def _ci(t, f=_pct) -> str:
    point, lo, hi = t
    if any(isinstance(x, float) and math.isnan(x) for x in (lo, hi)):
        return f(point)
    return f"{f(point)} <span class='muted'>[{f(lo)}–{f(hi)}]</span>"


def _tile(value: str, label: str, sub: str = "") -> str:
    return f'<div class="tile"><div class="v">{value}</div><div class="l">{label}</div><div class="s">{sub}</div></div>'


def lift_ci(top_labels: list[int], random_labels: list[int], n_boot: int = 2000, seed: int = 0):
    a, b = np.array([l == 1 for l in top_labels], float), np.array([l == 1 for l in random_labels], float)
    if len(a) == 0 or len(b) == 0 or b.mean() == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        bb = b[rng.integers(0, len(b), len(b))].mean()
        if bb > 0:
            boots.append(a[rng.integers(0, len(a), len(a))].mean() / bb)
    return float(a.mean() / b.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


# --- real-use report --------------------------------------------------------------------

def render_report(conn: sqlite3.Connection, settings: Settings, simulation_link: str | None = None) -> str:
    m = digest_metrics(conn)
    if not m:
        return page("Ranking report", "<h1>Ranking report</h1><p>No digests yet - nothing to report.</p>")
    rp = replay(conn, settings, load_transform(conn))

    ranked = [d for d in m if d["kind"] == "ranked"]
    early, late = ranked[:3], ranked[-3:]
    early_top = [l for d in early for l in d["top10_labels"]]
    late_top = [l for d in late for l in d["top10_labels"]]
    early_p10 = bootstrap_ci(np.array(early_top), up_rate)
    late_p10 = bootstrap_ci(np.array(late_top), up_rate)
    drift, any_drift, late_drift = _drift_section(m)
    # If my standard drifted anywhere, the pooled random slots mix standards: use the cold-start digest's
    # 50 random papers as the base rate instead. If it drifted at the end, the late numbers are an upper
    # bound, and the lift compares the first ranked digests (same standard as the cold start) instead.
    random_labels = m[0]["random_labels"] if any_drift else [l for d in m for l in d["random_labels"]]
    base = bootstrap_ci(np.array(random_labels), up_rate)
    base_label = "base rate (cold-start digest, random)" if any_drift else "base rate (random papers liked)"
    lift_top, lift_span = (early_top, early) if late_drift else (late_top, late)
    lift = lift_ci(lift_top, random_labels)
    lift_label = (f"lift: digests {lift_span[0]['digest_no']}–{lift_span[-1]['digest_no']} vs. random"
                  if lift_span else "lift over random")
    n_votes = sum(d["rated"] for d in m)
    n_up = sum(d["ups"] for d in m)
    first, last = m[0], m[-1]
    rated_on = sorted({d["opened_on"] for d in m})
    pacing = (f"<p><b>Pacing.</b> These {len(m)} announcement days were rated back to back in catch-up mode, on "
              f"{len(rated_on)} calendar day{'s' if len(rated_on) > 1 else ''}, not one digest per day as they "
              f"were announced. Test-then-train still holds: each digest is scored by the model snapshot frozen "
              f"before it. But it cannot show how my interests drift from day to day, and rating many digests in one "
              f"sitting can loosen the rating standard, which the drift check above tests.</p>"
              ) if len(rated_on) < len(m) else ""

    def ci_sub(t):
        return f"95% CI {_pct(t[1])}–{_pct(t[2])}"

    tiles = "".join([
        _tile(str(len(m)), "digests", f"{first['announce_date']} → {last['announce_date']}"),
        _tile(str(n_votes), "votes", f"{n_up} 👍 · {n_votes - n_up} 👎"),
        _tile(_pct(base[0], 1), base_label, f"95% CI {_pct(base[1], 1)}–{_pct(base[2], 1)}, n={len(random_labels)}"),
        *([_tile(_pct(early_p10[0]), f"P@10, first {len(early)} ranked digests", ci_sub(early_p10))] if early else []),
        _tile(_pct(late_p10[0]), f"P@10, last {len(late)} digests", ci_sub(late_p10) + (" · upper bound (rater drift)" if late_drift else "")),
        _tile("–" if math.isnan(lift[0]) else f"{lift[0]:.1f}×", lift_label,
              "" if math.isnan(lift[1]) else f"95% CI {lift[1]:.1f}×–{lift[2]:.1f}×"),
    ])

    xs = [d["digest_no"] for d in m]
    c_p10 = line_chart(
        "p10", "Is the ranking getting better?",
        "Share of 👍 among the top 10 ranked papers of each digest, scored by the model as it was <i>before</i> that digest. "
        "Digest 1 is random by design. nDCG@10 also rewards putting the 👍 papers higher within the top 10.",
        "digest", "score",
        [{"name": "Precision@10", "slot": 1, "points": [(d["digest_no"], d["p_at_10"]) for d in m]},
         {"name": "nDCG@10", "slot": 2, "points": [(d["digest_no"], d["ndcg_at_10"]) for d in m]}],
        y_range=(0, 1), pct=True, ref=(base[0], "base rate (random)"))
    slots = {"thompson": 1, "logistic": 2, "topic_only": 3, "metadata": 4}
    c_auc = line_chart(
        "auc", "Does the model separate 👍 from 👎?",
        "AUC on each digest's rated papers, every ranker trained only on earlier digests (replay). 0.5 = coin flip.",
        "digest", "AUC",
        [{"name": RANKERS[k], "slot": s, "points": [(r["digest_no"], r["auc"]) for r in rp[k]]} for k, s in slots.items()],
        y_range=(0.2, 1.0), decimals=2, ref=(0.5, "random ranker"))
    c_trace = line_chart(
        "trace", "The model's uncertainty shrinks as votes come in",
        "Trace of the posterior covariance Σ (sum of the weight variances) in the snapshot used for each digest. "
        "Thompson sampling explores less as this falls.",
        "digest", "tr(Σ)",
        [{"name": "tr(Σ)", "slot": 1, "points": [(d["digest_no"], d["trace_cov"]) for d in m]}], decimals=2)
    c_slots = line_chart(
        "slots", "👍 rate by slot type",
        "Ranked (exploit) picks vs. Thompson exploration picks vs. uniformly random picks, per digest.",
        "digest", "👍 rate",
        [{"name": "ranked (exploit)", "slot": 1, "points": [(d["digest_no"], d["rate_exploit"]) for d in m]},
         {"name": "explore (Thompson)", "slot": 2, "points": [(d["digest_no"], d["rate_explore"]) for d in m]},
         {"name": "random", "slot": 3, "points": [(d["digest_no"], d["rate_random"]) for d in m]}],
        y_range=(0, 1), pct=True)
    c_eff = line_chart(
        "eff", "Label efficiency",
        "Precision@10 against the number of votes the model had seen.",
        "votes seen", "precision@10",
        [{"name": "Precision@10", "slot": 1, "points": [(d["labels_before"], d["p_at_10"]) for d in m]}],
        y_range=(0, 1), pct=True, ref=(base[0], "base rate (random)"))

    rows = "".join(
        f"<tr><td>#{d['digest_no']}</td><td>{d['announce_date']}</td><td>{d['kind']}</td><td>{d['n_candidates']}</td>"
        f"<td>{d['rated']}/{d['size']}</td><td>{d['ups']}</td><td>{d['labels_before']}</td><td>{_pct(d['p_at_10'])}</td>"
        f"<td>{'–' if math.isnan(d['ndcg_at_10']) else f'{d['ndcg_at_10']:.2f}'}</td>"
        f"<td>{'–' if math.isnan(d['auc']) else f'{d['auc']:.2f}'}</td><td>{d['trace_cov']:.2f}</td></tr>"
        for d in m)
    table = ("<table><tr><th>Digest</th><th>Announced</th><th>Type</th><th>Pool</th><th>Rated</th><th>👍</th>"
             "<th>Votes before</th><th>P@10</th><th>nDCG@10</th><th>AUC</th><th>tr(Σ)</th></tr>" + rows + "</table>")
    sim = (f'<p>The simulated-user check that was run before real use is in <a href="{html.escape(simulation_link)}">'
           f'the simulation report</a>.</p>') if simulation_link else ""

    body = f"""
<h1>How the arXiv digest learned my taste</h1>
<p class="lede">{len(m)} digests of new arXiv papers (one per announcement day, {first['announce_date']} to
{last['announce_date']}) in {', '.join(settings.categories)}, ranked by an online
Bayesian linear model with Thompson sampling and rated with 👍/👎. Every number below is computed from the
logged votes with test-then-train evaluation.</p>
<div class="tiles">{tiles}</div>
{c_p10}
<h2>Model quality against baselines</h2>
{c_auc}
<div class="note">Replay caveat: the rated papers were selected by this system's own policy, so the replay compares
<i>scoring models</i> on that data. It cannot show what exploration buys; the simulation report does that with a
user whose every label is known.</div>
<h2>Why Thompson sampling: exploration that fades</h2>
{c_trace}
{c_slots}
{c_eff}
{drift}
<h2>Per digest</h2>
{table}
<h2>Method</h2>
<p><b>Test-then-train.</b> A model snapshot is frozen before each digest is built; the digest's votes then
score that snapshot. P@10 uses the top-10 <i>ranked</i> papers (exploration and random picks are mixed in at
random positions below rank 5 and excluded). <b>Base rate</b> is the 👍 rate on uniformly random papers (all of digest 1
plus {settings.n_random} per later digest), an unbiased estimate of how many papers in the pool I like.
If the rater-drift check finds a looser standard anywhere, the base rate is taken from the cold-start digest
alone, so it is not mixed with the looser stretch. <b>Lift</b> = late P@10 / base rate, or early ranked P@10 / base rate
if the standard was looser at the end. Intervals are 95% percentile bootstrap.</p>
{pacing}
<p><b>Caveats.</b> One user and about {n_votes} votes, so intervals are wide. arXiv volume and topics vary by day.
Votes on one digest can be changed later; the replay uses the final votes. AUC needs both 👍 and 👎 among a
digest's rated papers, so it is unreliable in digests where nearly every shown paper was liked.</p>
{sim}
"""
    return page("arXiv digest ranking report", body, "Two-week evaluation of an online-learned arXiv paper ranker")


def _drift_section(m: list[dict]) -> tuple[str, bool, bool]:
    """Did my rating standard change? Uniformly random papers don't get better as the model learns,
    so a rising 👍 rate on them means a looser standard (or friendlier days), not a better ranker.

    The ranked digests are split into up to three consecutive stretches, each compared with the cold-start
    digest. Returns (html, drifted anywhere, drifted in the last stretch)."""
    later = m[1:]
    if not later:
        return "", False, False
    n_blocks = min(3, len(later))
    bounds = [round(i * len(later) / n_blocks) for i in range(n_blocks + 1)]
    blocks = [later[a:b] for a, b in zip(bounds, bounds[1:])]
    cold = m[0]["random_labels"]
    rows, drifted, spans = [f"<tr><td>digest {m[0]['digest_no']} (cold start, all random)</td>"
                            f"<td>{sum(l == 1 for l in cold)} of {len(cold)}</td>"
                            f"<td>{_ci(bootstrap_ci(np.array(cold), up_rate))}</td><td></td></tr>"], [], []
    for b in blocks:
        labels = [l for d in b for l in d["random_labels"]]
        ci = bootstrap_ci(np.array(labels), up_rate) if labels else None
        rose = bool(labels) and ci[1] > up_rate(cold)
        span = f"{b[0]['digest_no']}–{b[-1]['digest_no']}" if len(b) > 1 else f"{b[0]['digest_no']}"
        drifted.append(rose)
        spans.append(span)
        rows.append(f"<tr><td>random slots, digests {span}</td><td>{sum(l == 1 for l in labels)} of {len(labels)}</td>"
                    f"<td>{_ci(ci) if ci else '–'}</td><td>{'<b>looser</b>' if rose else 'same'}</td></tr>")
    rows = "".join(rows)
    loose = [s for s, d in zip(spans, drifted) if d]
    if not loose:
        verdict = ("No clear change: in every stretch the 👍 rate on random papers stayed within its uncertainty of "
                   "the cold-start rate, so the rise in precision@10 can be credited to the model.")
    elif drifted[-1]:
        verdict = (f"<b>Looser in digests {', '.join(loose)}.</b> There the 👍 rate on random papers is clearly above "
                   "the cold-start rate, so part of the precision@10 in that stretch reflects me liking more papers "
                   "overall (fatigue or a looser standard, or days that suited me), not only the model. That includes "
                   "the last digests, so the late numbers are an upper bound; the lift compares the first ranked "
                   "digests with the cold start instead.")
    else:
        verdict = (f"<b>Looser in digests {', '.join(loose)} only.</b> There the 👍 rate on random papers is clearly "
                   "above the cold-start rate, so precision@10 in that stretch overstates the model. In the last "
                   f"stretch (digests {spans[-1]}) the rate is back at the cold-start level, so the late precision@10 "
                   "is credited to the model, and the base rate comes from the cold-start digest alone.")
    return f"""<h2>Did my rating standard drift?</h2>
<p>Uniformly random papers do not get better as the model learns, so their 👍 rate is a check on me, the rater.</p>
<table><tr><th>Random papers</th><th>👍</th><th>👍 rate [95% CI]</th><th>vs. cold start</th></tr>{rows}</table>
<div class="note">{verdict}</div>""", bool(loose), drifted[-1]


# --- simulation report ------------------------------------------------------------------

def render_simulation(res: dict) -> str:
    S = res["summary"]
    cfg = res["settings"]
    names = {"thompson": "Thompson sampling (ours)", "greedy": "Greedy (no exploration)", "random": "Random"}
    slot = {"thompson": 1, "greedy": 2, "random": 3}

    def series(key, band=True, policies=("thompson", "greedy", "random")):
        return [{"name": names[p], "slot": slot[p], "band": band,
                 "points": [(i + 1, *S[p][i][key]) for i in range(len(S[p]))]} for p in policies if p in S]

    base = float(np.mean([r["pool_base_rate"] for r in res["runs"]]))
    c1 = line_chart("s_p10", "True precision@10 per digest",
                    "Share of the top 10 that the simulated user truly likes (noise-free). Mean over users, band = 95% CI.",
                    "digest", "true precision@10", series("true_p10"), y_range=(0, 1), pct=True,
                    ref=(base, "base rate"))
    c2 = line_chart("s_auc", "Model quality on the whole pool",
                    "AUC of the model's posterior mean over every paper of that day (all true labels known).",
                    "digest", "AUC", series("pool_auc"), y_range=(0.3, 1.0), ref=(0.5, "coin flip"))
    c3 = line_chart("s_shown", "Liked papers shown per digest",
                    f"How many of the {cfg['digest_size']} shown papers (digest 1: {cfg['day1_size']}) the user truly likes.",
                    "digest", "liked papers shown", series("shown_liked"), decimals=1)
    th = S.get("thompson", [])
    c4 = line_chart("s_check", "Does the evaluation measure the truth?",
                    "Thompson policy: precision@10 computed from the logged (noisy) votes vs. the true value.",
                    "digest", "precision@10",
                    [{"name": "from logged votes", "slot": 1, "points": [(i + 1, th[i]["logged_p10"][0]) for i in range(len(th))]},
                     {"name": "true (noise-free)", "slot": 2, "points": [(i + 1, th[i]["true_p10"][0]) for i in range(len(th))]}],
                    y_range=(0, 1), pct=True)
    c5 = line_chart("s_trace", "Posterior uncertainty tr(Σ)",
                    "Sum of the weight variances before each digest. Every vote shrinks it; exploration picks papers "
                    "where the model is unsure, so its votes shrink it a little more per vote.",
                    "digest", "tr(Σ)", series("trace_cov", band=False, policies=("thompson", "greedy")), decimals=2)

    half = cfg["n_days"] // 2
    def late(p, key):
        vals = [r[key] for r in res["runs"] if r["policy"] == p and r["digest"] > half]
        return float(np.mean(vals)) if vals else float("nan")
    tiles = "".join(_tile(_pct(late(p, "true_p10")), f"{names[p]}", f"true P@10, digests {half + 1}–{cfg['n_days']}")
                    for p in ("thompson", "greedy", "random") if p in S)
    finding = ""
    if "thompson" in S and "greedy" in S:
        def liked_total(p):
            return sum(r["shown_liked"] for r in res["runs"] if r["policy"] == p and r["digest"] > 1) / cfg["n_users"]
        finding = (f'<div class="note"><b>Finding.</b> Learning works: late true P@10 is '
                   f'{_pct(late("thompson", "true_p10"))} for Thompson sampling against a {_pct(base, 1)} base rate. '
                   f'Over {cfg["n_days"]} digests, exploration did <i>not</i> beat greedy ranking '
                   f'({_pct(late("thompson", "true_p10"))} vs {_pct(late("greedy", "true_p10"))}), and it cost liked papers: '
                   f'{liked_total("thompson"):.0f} vs {liked_total("greedy"):.0f} liked papers shown per user in digests 2–{cfg["n_days"]}. '
                   f'This simulated user\'s taste never changes, and the 2 random slots already give greedy some exploration. '
                   f'Exploration pays off over longer horizons or when interests drift.</div>')
    sweep = ""
    if res.get("sweep"):
        sweep = ("<h2>Prior variance sweep (Thompson)</h2><table><tr><th>prior variance</th><th>late true P@10</th>"
                 "<th>late pool AUC</th></tr>" + "".join(
                     f"<tr><td>{s['prior_var']}</td><td>{_ci(tuple(s['late_true_p10']))}</td>"
                     f"<td>{_ci(tuple(s['late_pool_auc']), lambda v: f'{v:.2f}')}</td></tr>" for s in res["sweep"]) + "</table>")
    body = f"""
<h1>Simulated-user check</h1>
<p class="lede">The real digest pipeline run against {cfg['n_users']} synthetic users over {cfg['n_days']} digests,
before any real votes were collected. Each user secretly likes papers close to {cfg.get('k_centers', 3)} random
"interest centre" papers (about {_pct(base, 1)} of the pool) and flips {_pct(cfg.get('noise', 0.05))} of votes.
All three policies see the same days and the same users.</p>
<div class="tiles">{tiles}</div>
{finding}
{c1}{c2}{c3}
<h2>Sanity checks</h2>
{c4}{c5}
{sweep}
<p class="muted">Settings: prior variance {cfg['prior_var']}, noise variance {cfg['noise_var']}.</p>
"""
    return page("Simulated-user check", body, "Simulated-user evaluation of the arXiv digest ranker")


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
