# arXiv digest that learns from 👍/👎

A daily digest of new arXiv papers (cs.LG, stat.ML, cs.AI, cs.CL, cs.CV) that **learns what you like
from thumbs up / thumbs down**. The ranker is an online Bayesian linear model with **Thompson sampling**,
so every vote updates it immediately, and part of each digest is spent on *active learning*: papers the
model is still unsure about. Every digest is logged so the improvement in ranking quality can be
measured. I evaluated it on 14 arXiv announcement days, rated back to back in catch-up mode (see below).

- **Repository:** https://github.com/BostedAnimal/arxiv-digest
- **Live demo:** https://bostedanimal.github.io/arxiv-digest/ (runs entirely in your browser)
- **Two-week report:** https://bostedanimal.github.io/arxiv-digest/report.html (source: [`report/report.html`](report/report.html))
  - 14 announcement days, 375 votes.
  - Liked in the model's top 10: 63% in days 2–4, 80% in the last 3 days. Random papers on day 1: 20%. That makes the
    late top 10 4.0× better than random.
  - A drift check on the random papers showed I rated more generously in the middle stretch; the report accounts for it.
- **Simulated-user check:** [`report/simulation.html`](report/simulation.html)
- **Plan and decisions:** [`PLAN.md`](PLAN.md) · **AI usage log:** [`docs/AI_LOG.md`](docs/AI_LOG.md) · **Lessons learned:** [`docs/LESSONS.md`](docs/LESSONS.md)

## How it works

```mermaid
flowchart LR
    A["arXiv OAI-PMH<br/>new papers"] --> B[("SQLite")]
    B --> C["Embeddings<br/>bge-small, PCA 64"]
    C --> D["Bayesian linear model<br/>w ~ N(μ, Σ)"]
    D --> E["Digest builder<br/>19 ranked · 4 explore · 2 random"]
    E --> F["Local web page<br/>👍 / 👎"]
    F -->|"every vote: exact update"| D
    F --> G["Logs: impressions, votes,<br/>model snapshots"]
    G --> H["Report: test-then-train metrics,<br/>baselines, uncertainty"]
```

1. **Harvest.** Each start fetches new papers through arXiv's OAI-PMH interface (1 request per 3 s).
   arXiv marks revisions with fresh dates, so a paper only counts as new if it was created within 7 days
   of its record date **and** its arXiv ID is from the creation month or the month before.
2. **Features.** The title and abstract are embedded (`BAAI/bge-small-en-v1.5`, ONNX on CPU). A PCA,
   fitted once and then frozen, reduces them to 64 dimensions. Category, venue/code-link and
   liked-author signals are added, for about 80 features in total.
3. **Model.** Bayesian linear regression on ±1 votes: `w ~ N(μ, Σ)`, prior `N(0, 0.05·I)`. A vote is an exact
   rank-1 update of `Σ⁻¹` and `Σ⁻¹μ`, and an undo is its exact inverse.
4. **Digest.**
   - Digest 1 is **50 random papers**, a cold start with no assumptions.
   - After that each digest has 25 papers:
     - 19 ranked by the posterior mean `μᵀx`;
     - 4 **Thompson picks**, the top papers under one draw `w̃ ~ N(μ, Σ)` that are not already shown;
     - 2 **uniformly random** papers, which give an unbiased base rate.
   - Exploration and random picks are hidden at random positions below rank 5.
5. **One announcement day per digest.** You start it yourself. Missed days queue up and are served
   oldest-first, at most one new digest per calendar day.

## Install and daily use (Windows)

Needs Python 3.12 or newer.

```bash
python -m venv .venv
```

```bash
.venv\Scripts\pip install -e ".[dev]"
```

Then **double-click `start_digest.bat`** once a day. It:
1. fetches what's new;
2. embeds it (a few minutes on a laptop CPU);
3. opens today's digest at `http://localhost:8000`.

Rate every paper, and close the window when you're done.

Run the tests with `.venv\Scripts\pytest`.

**Catch-up mode (how the evaluation was actually run).** `catch_up.bat` (`digest catch-up --days N`, default 10)
serves the latest N already-harvested announcement days one after another.
- When every paper of a digest is rated, a *Next announcement day* button opens the next one, instead of waiting
  for the next calendar day.
- Double-click it again to continue where you stopped.
- It only starts on a database with no digests.
- The evaluation is unchanged: each digest is still scored by the model frozen before it. The report states that
  the days were rated back to back.
- **What I actually did:**
  - I rated 10 days with `digest catch-up` (50 + 9 × 25 = 275 ratings).
  - The report then showed that I had rated more generously in the middle stretch.
  - So I added 4 more days (Nov 16–19) and rated them more strictly: 100 more ratings, 375 in total.
  - The command can't extend a block that has already started, so those 4 days were downloaded and added with a
    one-off script.

| Command | What it does |
|---|---|
| `digest start` | harvest → embed → pick today's digest → open the web UI (what the `.bat` runs) |
| `digest catch-up` | rate the latest N harvested days back to back (what `catch_up.bat` runs; used for the evaluation) |
| `digest serve` | only the web UI |
| `digest status` | papers, harvests, digests, votes |
| `digest report` | write `report/report.html` (the two-week evaluation) |
| `digest simulate --users 8 --days 10` | simulated-user experiment → `report/simulation.html` |
| `digest build-site --with-report --publish` | build the static public demo with the report and publish it on GitHub Pages |

## Evaluation

- **Test-then-train (prequential).** A model snapshot is frozen before each digest is built, and that digest's
  votes score that snapshot. The reported metrics are:
  - precision@5/10 and nDCG@10 on the ranked slots;
  - AUC on all rated papers;
  - the **base rate** from the random slots;
  - **lift** = P@10 / base rate.

  All of them come with 95% bootstrap intervals.
- **Baseline replay.** Each ranker is retrained on earlier digests only and scored on the next digest:
  - logistic regression (greedy);
  - a topic-only ablation;
  - a fixed metadata rule;
  - random order.
- **Simulated users** run before real use. The real pipeline is run against 8 synthetic users on 10 real
  announcement days. These are the first 10 of the 14 days I later rated, so the settings were tuned on the same
  days, though with simulated votes, not mine. Each user likes papers near 3 hidden "interest centres", about 4.9% of the pool, and
  5% of votes are flipped.

  | Policy | True P@10, digests 6–10 |
  |---|---|
  | Thompson sampling (ours) | **62%** |
  | Greedy (no exploration) | 62% |
  | Random | 3% |

  - Learning works: about 12× the base rate after roughly 150 votes.
  - Exploration did **not** beat greedy within 10 digests. It cost about one liked paper per digest, because
    the simulated taste never changes. The report states this openly.
  - The same simulation was used to tune the model: switching PCA whitening off raised late P@10 from 50% to
    62%.
- **Real use** (14 announcement days, 375 votes; details in the [report](https://bostedanimal.github.io/arxiv-digest/report.html)):

  | | Result |
  |---|---|
  | Liked in the top 10, days 2–4 → last 3 days | 63% → **80%** |
  | Random papers liked: day 1 / days 2–5 / days 6–10 / days 11–14 | 20% / 12% / **60%** / 12% |
  | Average "separates likes from dislikes" score (AUC), days 2–14 | my model 0.69 · logistic regression 0.69 · topics only 0.70 · simple rule 0.57 |

  - The random papers caught me rating more generously in days 6–10. Days 11–14 were rated strictly again and
    still reached 80%, so that part of the improvement is the model's.
  - All linear learners tied, so the choice between Bayesian linear and logistic regression didn't matter at this
    scale. See [`docs/LESSONS.md`](docs/LESSONS.md).

## Public demo (GitHub Pages)

**https://bostedanimal.github.io/arxiv-digest/** replays 10 frozen, real announcement days.
- **It runs in your browser.** [Pyodide](https://pyodide.org) (Python compiled to WebAssembly) loads this
  package and runs the **same ranking code and page templates** as the local app
  (`arxiv_digest/web/demo_core.py`, `static_demo.py`).
- There is no server, so it never sleeps, and visitors' votes never leave their browser.
- The first visit downloads about 20 MB.
- Only public arXiv metadata, embeddings and the frozen feature transform are exported. Your real votes never are.

```bash
digest build-site --with-report --publish
```

- Without `--publish` it only builds `site/`. Preview it with `python -m http.server 8770 --directory site`.
- `--with-report` adds the two-week report. Without it, only the simulation report is included.
- `--publish` force-pushes `site/` to the `gh-pages` branch. GitHub Pages serves that branch.

**Server version.** `arxiv_digest/web/demo.py` serves the same demo from a Python server
(`uvicorn arxiv_digest.web.demo:create_demo_app --factory`).
- `digest deploy-space <hf-user>/<space>` packages it as a Hugging Face Docker Space. Install the extra first:
  `pip install -e ".[deploy]"`.
- Since 2026, Hugging Face requires a paid plan for Docker Spaces, which is why the public demo is static.

## Project layout

```
arxiv_digest/
  ingest/      OAI-PMH harvester, arXiv API client, polite HTTP (throttle, retries)
  features/    embeddings (fastembed) and the frozen feature transform
  rank/        Bayesian linear model, digest/backlog logic, "why this paper?"
  web/         FastAPI + HTMX app (app.py); public demo: demo_core.py (shared logic),
               static_demo.py + site/index.html (in-browser, Pyodide), demo.py (server version)
  eval/        metrics, test-then-train, replay, simulated users, SVG charts, reports
  deploy.py    demo export, static site build + GitHub Pages publish, Hugging Face Space packaging
  cli.py       `digest ...` commands
tests/         unit, web, evaluation and demo tests
docs/          AI usage log (AI_LOG.md) and lessons learned (LESSONS.md)
```

## Data and privacy

- Paper metadata comes from arXiv's OAI-PMH interface. Thank you to arXiv for use of its open access
  interoperability.
- Your database (`data/`, including all votes) stays on your machine and is git-ignored.

## How this was built

This project was built with **Claude Code** (Claude desktop app, model Claude Opus 5.5). The planning
prompts, the places where the AI's plan was overridden, the surprises found in the real arXiv API, and
what had to be fixed are logged in [`docs/AI_LOG.md`](docs/AI_LOG.md).
