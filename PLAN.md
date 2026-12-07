# arXiv Daily Digest with Learned Ranking: Implementation Plan

**Goal:** a daily digest of new arXiv papers, ranked for one user, that learns from 👍/👎 by online learning with active exploration. After **two weeks of real use** it produces a report showing how ranking quality changed.

> **Status: built and evaluated.** This is the original plan, corrected where facts were wrong. What changed while
> doing it:
> - **Public demo:** a static GitHub Pages site that runs the Python code in the browser (Pyodide), instead of a
>   Hugging Face Space. Hugging Face Docker Spaces had become paid.
> - **Real use:** 14 arXiv announcement days (Oct 30 – Nov 19) rated back to back in catch-up mode, 375 votes,
>   instead of one digest per day for two weeks. The last 4 days were added after the report showed that I had
>   rated more generously in the middle stretch.
> - **Results:** liked in the top 10 went from 63% (days 2–4) to 80% (last 3 days), against 20% for random papers.
>   See the [report](https://bostedanimal.github.io/arxiv-digest/report.html) and [`docs/LESSONS.md`](docs/LESSONS.md).
> - **No separate DEFENSE.md:** the oral-defense notes are section 12 below.

**Deliverables:**
- a public Git repo;
- a deployed URL: **https://bostedanimal.github.io/arxiv-digest/** (static GitHub Pages demo, see the update in 11);
- a README on usage;
- a lessons-learned document;
- *preferred:* a 3-minute demo video;
- an analysis component defended orally: **the Thompson-sampling learner** (see 12).

**Timeline (planned):** about 2–3 days of building, then 14 days of real use, then the report.
arXiv makes no announcements on Friday or Saturday nights, so 14 calendar days give **about 10 announcement days**. That means about 10 digests: day 1 has 50 papers and the others 25 each, for roughly 275 labels if every digest is fully rated. *(Done instead: 14 announcement days, 375 labels, rated in catch-up mode.)*

---

## 1. Architecture

```
 ┌──────────────┐  harvest on  ┌──────────┐   embed    ┌───────────┐
 │ arXiv OAI-PMH│ ───────────▶ │  papers  │ ─────────▶ │ embeddings│
 └──────────────┘  each start  │ (SQLite) │            └─────┬─────┘
                               └──────────┘                  │
                                    ▲                        ▼
                                    │              ┌───────────────────┐
                                    │              │ Ranker (Bayesian  │
  👍/👎 ◀──── Web digest ◀─── digest builder ◀──── │ linear + Thompson │
   │          (FastAPI+HTMX)   (day 1: 50 random;  │ sampling)         │
   │                            then exploit +     └─────────▲─────────┘
   │                            explore + random)            │
   └──────────▶ feedback + impression log ── rebuilt per digest ┘
                         │
                         └──▶ eval: prequential metrics, baseline replay, report
```

**Stack:** Python 3.12+, FastAPI with Jinja2 and HTMX (server-rendered, no JS build step), SQLite, fastembed (ONNX) for embeddings, numpy for the model, and hand-written SVG charts for the report. The CLI uses Typer.

## 2. Data ingestion

| Source | Used for | Details |
|---|---|---|
| **OAI-PMH** (`oaipmh.arxiv.org/oai`) | Harvesting new papers | `ListRecords`, `metadataPrefix=arXiv`, sets `cs` and `stat`, `from=<last successful harvest>`. Handles `resumptionToken` paging and `503 Retry-After`. **The OAI datestamp also changes when a paper is revised**, so only new papers are kept: created at most 7 days before the datestamp, with an arXiv ID from the creation month or the month before. Records are then filtered to the chosen categories, including cross-lists. |
| **arXiv search API** (`export.arxiv.org/api/query`) | *Planned:* fallback and lookups | *Not used in the end.* OAI-PMH, one of the access methods on arxiv.org/help/api, gave complete daily metadata, so the unused API client was removed. |

- **Announcement day:** each new paper is assigned to the arXiv announcement day it appeared on, taken from its OAI datestamp. Digests are built **per announcement day** (see 5b). *(In practice the OAI datestamp is the day arXiv wrote the record. It usually matches the announcement day, but occasionally a day is missing or two days are merged.)*
- Requests are throttled to **1 request every 3 s**, following arXiv's terms of use, with retries and backoff.
- Each start harvests everything since the last successful harvest, so missed days are always fetched.

## 3. Paper representation

- **Text embedding** of `title + abstract` with `BAAI/bge-small-en-v1.5` (384 dimensions). It runs on CPU with fastembed (ONNX, no PyTorch). Measured on this laptop: about 150–200 abstracts per minute, slowed by the antivirus. Vectors are stored in SQLite as float32 blobs and computed once per paper.
- **Dimensionality reduction:** a fixed PCA projects the embedding from 384 to **64 dimensions**. The PCA is fitted once on the first harvest and then frozen for the whole two weeks, which keeps the days comparable. Starting from zero knowledge with about 25 labels a day, a 400-dimensional model would learn too slowly.
  - **Tuned in M6 with the simulated user:** the components are **not whitened**. They keep their natural variance relative to the first one, so the prior favours the dominant topic directions. With prior variance 0.05, late true P@10 was 0.62 against 0.50 with whitening.
- **Category features:** one-hot of the primary category and multi-hot of cross-lists, limited to the 5 followed categories.
- **Author affinity:** a flag set when an author has appeared in a paper the user liked before.
- **Metadata signals**, from arXiv only. They are ordinary learned features with a zero prior, so the model decides whether they matter:
  - an accepted venue (NeurIPS, ICML, ICLR, CVPR, ACL, EMNLP, …) is mentioned in `comments`;
  - a code link (GitHub and similar);
  - the number of cross-listed categories;
  - the number of authors (log-scaled).
- These are concatenated into a single vector `x` of 80 dimensions, including a bias term.

## 4. Ranking and learning

**Model: Bayesian linear regression on `x`, with Thompson sampling. This is linear Thompson sampling, a contextual bandit.**
- Labels are 👍 = +1 and 👎 = −1. Unrated items are not used in training.
- The posterior is `N(μ, Σ)`, computed in closed form. *(As built: votes are saved immediately, and the posterior is rebuilt exactly from all votes before each new digest, which is the same result as one rank-1 update per vote. The ranking within a digest stays fixed.)*
- **Prior:** `μ₀ = 0` with variance 0.05 (tuned with the simulated users). The system starts with no assumptions: no seed papers, no popularity prior.
- **Active learning:** sampling `w ~ N(μ, Σ)` sends exploration toward papers whose score is still uncertain. These are the papers where a label teaches the model the most.

**Digest 1 (cold start): 50 papers, drawn uniformly at random** from that announcement day's pool.
- Every slot is "random", and each paper's propensity is `50 / pool size`.
- This gives a fully unbiased "before learning" measurement: the base rate of liked papers in the pool, and a fair test set for all the baselines.
- With a base rate of perhaps 3–5 %, expect only about 2 👍 out of 50. That is the reason for the larger first digest.

**Digest 2 onward: N = 25 (configurable)**
| Slot type | Count | How chosen | Why |
|---|---|---|---|
| exploit | 19 | top items by posterior mean `μᵀx` | the actual ranked list being evaluated |
| explore | 4 | top items by a Thompson sample that are not already in exploit | active learning |
| random | 2 | uniformly at random from the remaining pool | an **unbiased** sample for evaluation (base rate, off-policy replay) |

- Explore and random items go at random positions within ranks 6–25. Each impression is logged with its slot type, rank, score and propensity.
- From digest 2 on, a small "why this paper?" line shows the most similar liked paper and the top contributing feature.

## 5. Web app (main interface)

- `/`: the current digest, with its announcement date shown at the top. Each card shows the title, authors, categories, a collapsible abstract, links to the abstract and PDF, and **👍 / 👎** buttons. Votes are sent with HTMX and saved immediately; they are used when the next digest is built. A vote can be undone.
- A status line shows how many announcement days are still waiting in the backlog.
- `/history`: past digests and the user's ratings.
- `/about`: the fixed settings (categories, digest size, model), read-only so they can't change mid-experiment.
- `/stats`: live learning curves, a quick version of the final report.
- Clicks on abstract or PDF links are logged as *implicit* signals for analysis only. They are not used for training.

## 5b. Starting it: manual only, one announcement day per day

**Nothing runs automatically.** No scheduled task and no startup entry are created. You start it yourself by double-clicking `start_digest.bat`, or by running `digest start`. That command:

1. Takes a lock file, so two copies can never run at once.
2. **Harvests** OAI-PMH from the last successful harvest up to now, and embeds the new papers. A progress bar is shown in the console. On a normal day this takes about 4–6 minutes, mostly embedding (measured).
3. **Picks the next digest:**
   - If a digest was already opened **today** (calendar date), it reopens that same digest. Starting twice in a day does not move you forward.
   - Otherwise it builds the digest for the **oldest announcement day that has no digest yet**. It snapshots the model first, then ranks only that day's papers.
4. Starts the web server on `http://localhost:8000` and opens the browser.
5. You stop it by closing the console window, or with Ctrl+C.

**What this means after a gap:** suppose you skip Tuesday and Wednesday.
- On Thursday's start you get **Tuesday's** papers.
- On Friday's start you get **Wednesday's** papers.
- And so on. Every announcement day is reviewed, in order, one per day.
- The backlog shrinks again on days with no new announcements. Starts on Saturday and Sunday still serve backlog days.
- The model learns in strict chronological order, so the day-by-day evaluation stays valid.

**When to start it:** arXiv announces at 20:00 US Eastern, which is 02:00 Central European Time, so any time in the morning works.

## 6. Logging schema (SQLite)

```
papers(id, title, abstract, authors, categories, primary_cat, created, announce_date, harvested_at)
embeddings(paper_id, vec BLOB, model_name)
harvest_runs(id, from_ts, to_ts, n_new, ok, finished_at)
digests(digest_no, announce_date, opened_on, model_snapshot_id, n_candidates, size, built_at)
impressions(digest_no, paper_id, rank, slot_type, score_mean, score_sample, propensity)
feedback(paper_id, digest_no, label ±1, ts, undone)
clicks(paper_id, digest_no, kind, ts)
model_snapshots(id, created_at, n_labels, mu BLOB, sigma BLOB)   -- one per digest
```

A model snapshot is frozen **before** each digest is built. Every metric below is computed from these snapshots and logs, so the whole two weeks can be reproduced.

## 7. Evaluation and two-week report

**Main method: prequential ("test-then-train") evaluation.** Each digest is ranked by a model that has seen only the labels from earlier digests. That digest's 👍/👎 then measure how good that model was. For each digest the report computes:
- **Precision@5 and @10**: the share of 👍 among the rated exploit items in the top 5 and top 10.
- **nDCG@10** over the rated exploit items.
- **AUC** of the snapshot's scores on all items rated in that digest (does the model separate 👍 from 👎?).
- **Base rate**: the 👍 rate on random items. Digest 1 has 50 of them, and every later digest adds 2. **Lift = P@10 / base rate** is the main "how much does ranking help" number. Digest 1 is lift ≈ 1 by construction, which is the starting point of the curve.

**Baseline replay.** The day-by-day learning is replayed offline with alternative rankers on the same logs, and their AUC/nDCG on each digest's labels is compared:
1. Random (= digest 1's policy, held fixed)
2. Metadata only (a fixed rule: venue, code link, cross-lists; no learning)
3. Online logistic regression without exploration (greedy)
4. **Ours** (linear Thompson sampling)
5. An optional ablation without the author or category features

**Label-efficiency curve:** the metrics plotted against the cumulative number of labels, not only against the digest number.

**Honest caveats in the report:** labels exist only for papers that were shown, so the comparisons are biased toward our policy. The random items and inverse-propensity weighting partly correct this. The sample is small (375 labels in the end) and comes from one user, so the report gives bootstrap confidence intervals.

**Output:** `digest report` writes `report/report.html`, a single file with charts, tables and a short written analysis.

## 8. Project layout

As built:

```
arxiv_digest/
  config.py              settings (categories, digest sizes, slot mix, model, paths)
  db.py                  SQLite schema and queries
  ingest/oai.py          OAI-PMH harvester (resumption tokens, throttling, new-paper rule, announce_date)
  ingest/http.py         polite HTTP (1 request per 3 s, retries, 503 Retry-After)
  features/embed.py      text embeddings (fastembed)
  features/transform.py  frozen PCA and the feature vector
  rank/model.py          Bayesian linear model (update, sample)
  rank/digest.py         backlog, day-1 random digest, slot allocation, catch-up mode
  rank/explain.py        "why this paper?"
  web/app.py             local FastAPI + HTMX app; templates/
  web/demo_core.py       public demo logic (shared by the browser and server versions)
  web/static_demo.py     in-browser demo entry points (Pyodide); web/site/index.html
  web/demo.py            server version of the demo
  eval/                  metrics, test-then-train, replay, simulated users, SVG charts, reports
  deploy.py              demo export, static site build + GitHub Pages publish, HF Space packaging
  cli.py                 start | catch-up | harvest | embed | next | serve | status | show | vote |
                         report | simulate | build-site | export-demo | deploy-space
start_digest.bat         daily launcher (runs `digest start`)
docs/AI_LOG.md           tools, key prompts, decisions, what had to be corrected
docs/LESSONS.md          lessons learned
report/                  report.html (real use) and simulation.html
tests/                   unit, web, evaluation and demo tests
data/                    local SQLite DB with the votes; git-ignored, never pushed
```

**Simulated-user test:** before the real two weeks start, 8 synthetic users (each likes papers near 3 hidden "interest centres", about 4.9 % of the pool, with 5 % noisy votes) run through the real pipeline for 10 digests on real announcement days. This checks that the metrics really do improve, that the backlog order is correct, and that the evaluation code works before any real labels are spent.

## 9. Milestones

| # | Milestone | Done when | Status |
|---|---|---|---|
| M1 | Skeleton, config, DB schema | `digest --help` works and the DB is created | done |
| M2 | OAI-PMH harvester and API client | the last 3 announcement days are harvested, with the new-paper rule and `announce_date` verified | done |
| M3 | Embeddings and features | all harvested papers are embedded, the PCA is fitted and the features are cached | done |
| M4 | Model and digest builder | digest 1 is 50 random papers; later digests have all three slot types logged; the backlog serves the oldest day first, one per calendar day | done |
| M5 | Web UI, feedback and `digest start` | double-clicking the launcher harvests, opens the right digest in the browser, and votes update the model live with undo | done |
| M6 | Metrics, replay, report, and simulated-user check | the simulated user shows rising AUC and P@10 in the report | done |
| M7 | Repo and first deployment | public GitHub repo with README; the public demo is live | done (GitHub Pages instead of an HF Space) |
| M8 | **14 days of real use** | about 10 digests, each rated fully | done: 14 announcement days in catch-up mode, 375 votes |
| M9 | Final report and redeploy | `report.html` with learning curves, baselines and caveats; the demo includes the report | done |
| M10 | Docs and defense | README and LESSONS.md are final, and the uncertainty figure is in the report | done (defense notes in section 12) |
| M11 | *(Preferred)* demo video | a 3-minute video, linked from the README | not done |

## 10. Decisions (confirmed)

| Topic | Choice | Consequence |
|---|---|---|
| Delivery | **Hybrid: local app for real use, and a public demo** (GitHub Pages; originally an HF Space) | Your ratings and model stay on the laptop. The public URL runs the same ranking code in demo mode (see 11). Email is not used. |
| Defended component | **Thompson-sampling learner** | The uncertainty figure and the greedy-vs-Thompson replay comparison in the report, with the notes in section 12. |
| Running | **Manual start only** (`start_digest.bat` / `digest start`) | No scheduled task or startup entry. Each start harvests whatever is missing. |
| Missed days | **One announcement day per calendar day, oldest first** | Missed days become a backlog that is worked off in order. Starting twice on the same day reopens the same digest. |
| Cold start | **Digest 1 = 50 uniformly random papers** | No seed papers and no popularity prior. Digest 1 is a clean, unbiased baseline. |
| Categories | **cs.LG, stat.ML, cs.AI, cs.CL, cs.CV** | Harvests OAI sets `cs` and `stat`, then filters by category. After de-duplicating cross-lists, expect **about 1,000–1,500 new papers per announcement day**. |
| Learner | **Linear Thompson sampling** | Greedy online logistic regression stays in as a replay baseline. |

## 11. Deliverables and deployment

**Public Git repo (GitHub)**
- It contains the code, tests, `docs/` and the final `report.html`.
- `data/` (your local DB with ratings) is git-ignored.
- Your ratings become public only through what you deliberately export (see the next part).
- Creating the GitHub repo and pushing to it happen only after you confirm.

> **Update:** Hugging Face now requires a paid plan for Docker Spaces (the upload was refused with
> "402 Payment Required"). The public demo is therefore a **static GitHub Pages site**. The same Python code and
> templates run in the visitor's browser with Pyodide (`arxiv_digest/web/static_demo.py`), and nothing runs on a
> server. The Docker Space packaging below still works on a paid plan.

**Deployed URL (original plan): a Hugging Face Space (Docker SDK, free CPU)**
- **It runs the server version of the demo** (`arxiv_digest/web/demo.py`) on a bundled `demo.sqlite` made by `digest export-demo`. The export contains:
  - the papers and precomputed embeddings from the real-use announcement days (arXiv metadata is CC0);
  - the fitted PCA;
- **Visitors get their own fresh model, kept in memory under a private link** (a token in the URL, which also works inside an iframe). They see digest 1 (50 random papers), vote, press "next day", and watch the ranking adapt. A reset button starts over.
  - Visitor votes never touch your real model and are not saved.
- `/report` serves the final two-week report.
- **Light image:** the embeddings are precomputed, so the Space needs no PyTorch or embedding model. It starts fast and stays far below the free tier's limits.
- **Free Spaces go to sleep after about 48 hours without visits.** The first visit then takes about 30–60 s to wake it up. The README says so.
- **Deployment:** `digest deploy-space <user>/<space>` writes the Dockerfile and Space README into `deploy/space/build` (git-ignored) and uploads them. It needs your HF token, which you enter yourself with `hf auth login` and is never stored in the repo.

**README.md**
- what it does and the live demo link;
- install;
- daily use (`start_digest.bat`), generating the report, and deploying the demo;
- architecture diagram;
- results summary with the key figure.

**docs/AI_LOG.md → docs/LESSONS.md**
- AI_LOG.md is kept *during* the project. It records:
  - the tools used (Claude Code in the Claude desktop app, model Claude Opus 5.5, plus anything else you use);
  - the key prompts, verbatim;
  - what the AI got wrong and what had to be fixed by hand, with the reason.
- At the end it is condensed into LESSONS.md: what worked, what didn't, and what you'd do differently.

**Demo video (3 min, preferred)**
- Suggested script:
  - 0:00–0:30: the problem and the live demo link.
  - 0:30–1:30: double-click start; the digest; voting; "why this paper?"
  - 1:30–2:30: the report's learning curves and lift vs. the random base rate.
  - 2:30–3:00: one sentence on Thompson sampling, and lessons learned.
- Record it with the Windows Snipping Tool's screen recording or OBS, and edit it in Clipchamp.

## 12. Oral defense: the Thompson-sampling learner

**The 1-minute answer you should be able to give:**
1. **The model:**
   - Each paper is a feature vector `x`: the embedding, categories and metadata.
   - The score is `wᵀx`.
   - Instead of one `w`, the model keeps a **Gaussian belief** `N(μ, Σ)` over `w`, starting at `N(0, σ²I)`.
2. **Learning:**
   - Each 👍/👎 (`y = ±1`) is a Bayesian linear-regression update: `Σ⁻¹ ← Σ⁻¹ + xxᵀ/σ²ₙ` and `μ ← Σ(Σ⁻¹_old μ_old + x·y/σ²ₙ)`.
   - It is exact and closed-form. In the app the posterior is rebuilt from all votes before each digest, which equals applying the updates one by one.
   - Uncertainty shrinks in the directions you have rated.
3. **Exploration (the active-learning part):**
   - The system draws one `w̃ ~ N(μ, Σ)` and ranks by `w̃ᵀx`.
   - Papers in unexplored areas have high variance, so they sometimes win the draw and get shown.
   - The model's own uncertainty decides how much to explore, and exploration fades automatically as `Σ` shrinks.
   - This is the difference from greedy ranking, which can lock in early mistakes.
4. **Evidence from the project:**
   - posterior uncertainty (`trace Σ`) per digest falling over time;
   - the 👍 rate on explore slots;
   - replay of greedy logistic regression vs. Thompson sampling on the same logs.
   - *(Result: uncertainty fell from 4.00 to 1.86; exploration picks were liked 46% of the time, against 72% for top picks and 31% for random; the replay showed my model and logistic regression tied.)*

**Likely follow-up questions:**
- Why a linear model rather than a neural net? There are few labels, exact updates and interpretable weights.
- Why the PCA to 64 dimensions? It reduces the number of parameters to learn from a few hundred labels.
- How is this different from uncertainty sampling or ε-greedy?
- Why does treating ±1 labels as regression targets work well enough?
- What does the prior variance control?

**Report figure for the defense:** `trace(Σ)` and the 👍 rate on explore vs. exploit slots, plotted per digest.
