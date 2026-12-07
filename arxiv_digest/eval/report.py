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
from .replay import replay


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
    # random papers as the base rate instead. If it drifted at the end, the late numbers are an upper
    # bound, and the lift compares the first ranked digests (same standard as the cold start) instead.
    random_labels = m[0]["random_labels"] if any_drift else [l for d in m for l in d["random_labels"]]
    base = bootstrap_ci(np.array(random_labels), up_rate)
    lift_top, lift_span = (early_top, early) if late_drift else (late_top, late)
    lift = lift_ci(lift_top, random_labels)
    n_votes = sum(d["rated"] for d in m)
    n_up = sum(d["ups"] for d in m)
    first, last = m[0], m[-1]
    rated_on = sorted({d["opened_on"] for d in m})

    def rng(t):
        return f"likely range {_pct(t[1])}–{_pct(t[2])}"

    tiles = "".join([
        _tile(str(len(m)), "days rated", f"{first['announce_date']} → {last['announce_date']}"),
        _tile(str(n_votes), "votes", f"{n_up} 👍 · {n_votes - n_up} 👎"),
        _tile(_pct(base[0]), "random papers I liked", rng(base) + (" (day 1)" if any_drift else "")),
        *([_tile(_pct(early_p10[0]), f"liked in the top 10, days {early[0]['digest_no']}–{early[-1]['digest_no']}",
                 rng(early_p10))] if early else []),
        _tile(_pct(late_p10[0]), f"liked in the top 10, last {len(late)} days",
              rng(late_p10) + (" · too high, see below" if late_drift else "")),
        _tile("–" if math.isnan(lift[0]) else f"{lift[0]:.1f}×",
              f"better than random (days {lift_span[0]['digest_no']}–{lift_span[-1]['digest_no']})" if lift_span
              else "better than random",
              "" if math.isnan(lift[1]) else f"likely range {lift[1]:.1f}×–{lift[2]:.1f}×"),
    ])

    c_p10 = line_chart(
        "p10", "Did the ranking get better?",
        "Share of the top 10 papers each day that I gave a 👍. Day 1 was completely random, so it shows what I like by chance.",
        "day", "liked in top 10",
        [{"name": "liked in the top 10", "slot": 1, "points": [(d["digest_no"], d["p_at_10"]) for d in m]}],
        y_range=(0, 1), pct=True, ref=(base[0], "liked by chance"))
    names = {"bayes_mean": "my model", "logistic": "logistic regression",
             "topic_only": "my model, topics only", "metadata": "simple rule (venue, code link)"}
    c_auc = line_chart(
        "auc", "Is it better than simpler methods?",
        "How well each method separates papers I liked from ones I didn't (1.0 = perfectly, 0.5 = coin flip). "
        "Every method only learns from the days before.",
        "day", "score",
        [{"name": names[k], "slot": s, "points": [(r["digest_no"], r["auc"]) for r in rp[k]]}
         for s, k in enumerate(names, start=1)],
        y_range=(0.2, 1.0), decimals=2, ref=(0.5, "coin flip"))
    c_trace = line_chart(
        "trace", "The model gets more sure of itself",
        "Total uncertainty of the model's weights before each day (the trace of its covariance matrix). Thompson "
        "sampling explores where the model is unsure, so it explores less as this goes down.",
        "day", "uncertainty",
        [{"name": "uncertainty", "slot": 1, "points": [(d["digest_no"], d["trace_cov"]) for d in m]}], decimals=2)
    c_slots = line_chart(
        "slots", "How the three kinds of picks did",
        "Each day: 19 top picks, 4 exploration picks (from a Thompson sample) and 2 completely random papers, mixed together.",
        "day", "liked",
        [{"name": "top picks", "slot": 1, "points": [(d["digest_no"], d["rate_exploit"]) for d in m]},
         {"name": "exploration picks", "slot": 2, "points": [(d["digest_no"], d["rate_explore"]) for d in m]},
         {"name": "random papers", "slot": 3, "points": [(d["digest_no"], d["rate_random"]) for d in m]}],
        y_range=(0, 1), pct=True)

    rows = "".join(
        f"<tr><td>{d['digest_no']}</td><td>{d['announce_date']}</td><td>{d['n_candidates']}</td>"
        f"<td>{d['ups']} of {d['rated']}</td><td>{d['labels_before']}</td><td>{_pct(d['p_at_10'])}</td>"
        f"<td>{d['trace_cov']:.2f}</td></tr>" for d in m)
    table = ("<table><tr><th>Day</th><th>arXiv announcement</th><th>New papers</th><th>I liked</th>"
             "<th>Votes learned before</th><th>Liked in top 10</th><th>Uncertainty</th></tr>" + rows + "</table>")
    pacing = (f"<li>I rated the days back to back in catch-up mode ("
              f"{'all in one day' if len(rated_on) == 1 else f'over {len(rated_on)} days'}) instead of one per day, so this doesn't show my interests "
              f"changing from day to day.</li>") if len(rated_on) < len(m) else ""
    sim = (f'<p>Before collecting my own votes I tested the whole system with simulated users: '
           f'<a href="{html.escape(simulation_link)}">simulation report</a>.</p>') if simulation_link else ""

    body = f"""
<h1>Does my arXiv digest learn what I like?</h1>
<p class="lede">I built a daily digest of new arXiv papers ({', '.join(settings.categories)}) that learns from
👍 and 👎. Over {len(m)} days of arXiv announcements I rated every paper it showed me. The ranking model is a
Bayesian linear model with Thompson sampling. Before each day's digest it is rebuilt from all my votes so far.
This page shows how well it learned.</p>
<div class="tiles">{tiles}</div>
{c_p10}
<p>Day 1 was random, and I liked {_pct(up_rate(m[0]['random_labels']))} of its {len(m[0]['random_labels'])} papers. Once the model had my first votes,
{_pct(early_p10[0])} of its top 10 were papers I liked in days {early[0]['digest_no']}–{early[-1]['digest_no']}, and
{_pct(late_p10[0])} in the last {len(late)} days.</p>
{drift}
{c_auc}
<div class="note">One catch: the papers I rated were chosen by my model, so this compares the methods on its picks.
The simulation report tests exploration properly, with a simulated user whose every answer is known.</div>
{c_trace}
{c_slots}
<h2>Day by day</h2>
{table}
<h2>How I measured it</h2>
<ul>
<li>Before each day the model was frozen, and that day's votes tested it. So it never saw the answers in advance.</li>
<li>"Liked in the top 10" only counts the model's own top picks. The exploration and random picks were mixed in
below rank 5 and are left out.</li>
<li>"Liked by chance" comes from completely random papers: all of day 1, plus 2 per day hidden among the others.</li>
<li>The likely ranges are 95% confidence intervals (bootstrap), because one person's votes are a small sample.</li>
{pacing}
<li>The "separates likes from dislikes" score needs some 👎 on a day, so it jumps around on days where I liked almost
everything.</li>
</ul>
{sim}
"""
    return page("Does my arXiv digest learn what I like?", body, "A student project: an arXiv digest that learns from thumbs up/down")


def _drift_section(m: list[dict]) -> tuple[str, bool, bool]:
    """Did my rating standard change? Random papers don't get better as the model learns, so if I like
    more of them, I've become more generous (or the days suited me), not the model better.

    The ranked days are split into up to three stretches, each compared with day 1.
    Returns (html, looser anywhere, looser in the last stretch)."""
    later = m[1:]
    if not later:
        return "", False, False
    n_blocks = min(3, len(later))
    bounds = [round(i * len(later) / n_blocks) for i in range(n_blocks + 1)]
    blocks = [later[a:b] for a, b in zip(bounds, bounds[1:])]
    cold = m[0]["random_labels"]
    rows, drifted, spans = [f"<tr><td>day {m[0]['digest_no']} (all random)</td>"
                            f"<td>{sum(l == 1 for l in cold)} of {len(cold)}</td><td>{_pct(up_rate(cold))}</td>"
                            f"<td></td></tr>"], [], []
    for b in blocks:
        labels = [l for d in b for l in d["random_labels"]]
        rose = bool(labels) and bootstrap_ci(np.array(labels), up_rate)[1] > up_rate(cold)
        span = f"{b[0]['digest_no']}–{b[-1]['digest_no']}" if len(b) > 1 else f"{b[0]['digest_no']}"
        drifted.append(rose)
        spans.append(span)
        rows.append(f"<tr><td>random papers, days {span}</td><td>{sum(l == 1 for l in labels)} of {len(labels)}</td>"
                    f"<td>{_pct(up_rate(labels))}</td><td>{'<b>more generous</b>' if rose else 'about the same'}</td></tr>")
    loose = [s for s, d in zip(spans, drifted) if d]
    if not loose:
        verdict = "My standard stayed about the same the whole time, so the improvement is the model's."
    elif drifted[-1]:
        verdict = (f"<b>In days {', '.join(loose)} I was more generous,</b> including at the end. Those days look better "
                   "than they should, so I compare the first ranked days with day 1 instead.")
    else:
        verdict = (f"<b>In days {', '.join(loose)} I was more generous</b> (probably tired of rating), so those days look "
                   f"better than they should. In days {spans[-1]} I was strict again, back at my day-1 level, and the "
                   "model still did well. That's why I trust the final numbers, and why I compare them with day 1 only.")
    return f"""<h2>Was it the model, or was I just liking more papers?</h2>
<p>To check this, every day had 2 completely random papers mixed in. Random papers can't get better as the model
learns, so if I like more of them, it's me who changed.</p>
<table><tr><th>Random papers</th><th>I liked</th><th>Rate</th><th>Compared with day 1</th></tr>{"".join(rows)}</table>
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
