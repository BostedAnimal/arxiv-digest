# arXiv digest that learns from 👍/👎

A daily digest of new arXiv papers (cs.LG, stat.ML, cs.AI, cs.CL, cs.CV) that **learns what you like
from thumbs up / thumbs down**. The ranker is an online Bayesian linear model with **Thompson sampling**,
so every vote updates it immediately, and part of each digest is spent on *active learning*: papers the
model is still unsure about. Every digest is logged so the improvement in ranking quality can be
measured honestly over two weeks of real use.

- **Live demo:** _Hugging Face Space link goes here after deployment_
- **Two-week report:** [`report/report.html`](report/report.html) (written at the end of real use)
- **Simulated-user check:** [`report/simulation.html`](report/simulation.html)
- **Plan and decisions:** [`PLAN.md`](PLAN.md) · **AI usage log:** [`docs/AI_LOG.md`](docs/AI_LOG.md)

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
   of its record date **and** its arXiv ID is from that month.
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

| Command | What it does |
|---|---|
| `digest start` | harvest → embed → pick today's digest → open the web UI (what the `.bat` runs) |
| `digest serve` | only the web UI |
| `digest status` | papers, harvests, digests, votes |
| `digest report` | write `report/report.html` (the two-week evaluation) |
| `digest simulate --users 8 --days 10` | simulated-user experiment → `report/simulation.html` |
| `digest deploy-space <user>/<space>` | export demo data and publish the Hugging Face Space |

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
  announcement days. Each user likes papers near 3 hidden "interest centres", about 4.9% of the pool, and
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

## Public demo (Hugging Face Space)

The Space runs the **same ranking code** in demo mode, on a frozen copy of real announcement days.
- Every visitor gets a private, in-memory model under their own URL token. Voting, "Next day" and the stats work as in the real app.
- Your real votes are never exported.

```bash
.venv\Scripts\pip install -e ".[deploy]"
```

```bash
hf auth login
```

```bash
digest deploy-space <your-hf-username>/arxiv-digest --source-url https://github.com/<you>/<repo> --with-report
```

- Leave out `--with-report` until the two-week report exists.
- `--source-url` puts a link to this repository on the Space page.
- `--no-upload` only stages the files in `deploy/space/build` so you can test locally.
- Free Spaces go to sleep after about 48 h without visitors, and the first visit then takes 30–60 s.

## Project layout

```
arxiv_digest/
  ingest/      OAI-PMH harvester, arXiv API client, polite HTTP (throttle, retries)
  features/    embeddings (fastembed) and the frozen feature transform
  rank/        Bayesian linear model, digest/backlog logic, "why this paper?"
  web/         FastAPI + HTMX app (app.py) and the public demo (demo.py)
  eval/        metrics, test-then-train, replay, simulated users, SVG charts, reports
  deploy.py    demo export and Hugging Face Space staging/upload
  cli.py       `digest ...` commands
tests/         unit, web, evaluation and demo tests
docs/          AI usage log, lessons learned, oral-defense notes
```

## Data and privacy

- Paper metadata comes from arXiv's OAI-PMH interface. Thank you to arXiv for use of its open access
  interoperability.
- Your database (`data/`, including all votes) stays on your machine and is git-ignored.

## How this was built

This project was built with **Claude Code** (Claude desktop app, model Claude Opus 5.5). The planning
prompts, the places where the AI's plan was overridden, the surprises found in the real arXiv API, and
what had to be fixed are logged in [`docs/AI_LOG.md`](docs/AI_LOG.md).
