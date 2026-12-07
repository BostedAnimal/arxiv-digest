# AI usage log

This log is kept during the project and is the raw material for `LESSONS.md`. Add an entry for each session, or for each notable fix.

## Tools

| Tool | Used for |
|---|---|
| Claude Code (Claude desktop app, Code tab), model Claude Opus 5.5 | planning, implementation |

## Sessions

### 2026-11-12: Planning

**Key prompts (verbatim or close to it):**
1. *"Make a daily digest website or email that ranks new papers for a user. It learns from thumbs up and thumbs down through active learning or online ranking. Report how ranking quality improves over two weeks of real use. … help me plan this out … lets start with an implementation plan and feature choices"*
2. *"at the start it should choose by itself, basically at random or on popularity / also how would it work that it automatically runs itself at night or on startup?"*
3. *"day 1 should just be totally random but include more papers, lets say 50. when we miss a day the next run should be that day and the next one the next day. i dont want it to start automatically, make me start it"*
4. Added the course requirements: a public repo, a deployed URL, README, lessons learned, a demo video, and an analysis component to defend.

**What the AI proposed and what I changed:**
- The AI's first plan used **seed papers** as the cold start. I changed this to a fully random first digest of 50 papers.
- The AI proposed **Task Scheduler auto-runs**. I changed this to a manual start only.
- The AI proposed that **missed days be merged into one digest**. I changed this to one announcement day per calendar day, oldest first.
- The AI's choice was a **local-only web app**. The course requirements meant adding a public Hugging Face Space demo, so it became a hybrid.
- Decisions taken from the AI's recommendations: linear Thompson sampling, FastAPI + HTMX + SQLite, and the evaluation design with random slots for an unbiased base rate.

**Fixed by hand:**
- *(none yet)*

### 2026-11-12: Build M1–M4 (harvester, embeddings, model, digest builder)

**Prompt:** *"hybrid it is, you can start, I have nothing more to add or question"*

**What the AI did:**
- Probed the live OAI-PMH endpoint before writing the harvester.
- Wrote the package (`arxiv_digest/`): the SQLite schema, the OAI-PMH and API clients, fastembed embeddings, a frozen PCA feature transform, the Bayesian linear Thompson-sampling model, the digest and backlog logic, and the CLI.
- Wrote 15 unit tests.

**Surprises found by probing the real API (assumptions in the plan were wrong):**
- The OAI endpoint has moved to `https://oaipmh.arxiv.org/oai`; the old `export.arxiv.org/oai2` redirects there.
- **`<updated>` is present on every record**, so "has no `<updated>`" can't be used to detect new papers.
- **`<created>` is the date of the *latest* version**, not v1. Revisions of 2024 papers showed `created = 2026-11-10`.
- Fix: a paper is new only if (a) it was created at most 7 days before its datestamp **and** (b) its arXiv id's yymm prefix is from the creation month or the month before. On 2026-11-11, rule (b) rejected 222 revisions that rule (a) alone would have let through.
- Records for an announcement day appear in OAI with a lag. At 14:00 UTC on 2026-11-12 there were no records yet for 2026-11-12. That is why only days *before* today's UTC date are treated as complete.
- **Embedding speed:** about 200 papers per minute on this laptop with fastembed's quantised bge-small. The plan's estimate of about 1k per minute was too optimistic, so a typical day takes about 4–5 minutes.
  - The CPU was at 100% load while the embedding ran, with the ESET antivirus engine (`ekrn`) among the top consumers. One benchmark run with a smaller batch dropped to 2 papers per minute.
  - Batch size 128 is kept.

**Verification on real data** (3 announcement days, 2,411 papers):
- A rule-based fake user ("likes robotics papers", 7.5% base rate in the pool) voted on every shown paper.
- Top-10 hit rate: 0% (random digest 1), then 40% (after 50 labels), then 60% (after 75 labels).
- This is only a sanity check; the proper simulated-user evaluation is M6.

**Fixed by hand:**
- *(none yet)*

### 2026-11-13: Build M5 (web UI, launcher)

**Prompt:** *"Yes, build M5"*

**What the AI did:**
- Built a FastAPI + Jinja2 + HTMX web UI: today's digest, 👍/👎 (clicking again undoes), a progress bar, history, a live stats page and an about page.
- Each card has a "Why" line computed from the frozen model snapshot of that digest: the top contributing feature groups and the most similar paper liked earlier.
- Abstract and PDF clicks are logged as implicit signals through a redirect.
- `digest start` now harvests, embeds, picks the digest, starts the server and opens the browser. `start_digest.bat` is the double-click launcher.
- A second start while the app is already running just opens the browser. A lock file left behind by a killed process is detected by checking the PID and removed.
- 4 web tests were added, for 19 tests in total.

**Design decisions taken by the AI:**
- **Slot types (ranked / explore / random) are hidden from the user**, so knowing that a paper is an "exploration pick" can't bias the vote.
- The settings page is read-only. Changing categories or digest size in the middle of the experiment would break comparability.

**Checked in the in-app browser:**
- Voting, undo, the progress and status updates, and the "Why" lines on a ranked digest.
- The stats page shows tr(Σ) falling from 4.00 to 2.39 to 1.85 over 3 simulated digests. This is the defense figure.

**Fixed by hand:**
- *(none yet)*

### 2026-11-13: Build M6 (metrics, simulated user, replay, reports)

**Prompt:** *"Build M6 first"* (before starting the real two weeks).

**What the AI did:**
- `eval/metrics.py`: P@k, binary nDCG@k, AUC (Mann–Whitney with ties), percentile bootstrap, mean ± 95% CI.
- `eval/prequential.py`: per-digest test-then-train metrics computed only from the logs.
- `eval/simulate.py`: runs the *real* pipeline against synthetic users.
  - Each user has 3 hidden "interest centre" papers and likes anything close to one of them (5% of papers), with 5% vote noise.
  - Thompson, greedy and random are compared on identical days and users.
  - Ground truth is known for every paper.
- `eval/replay.py`: the baselines on the logged votes (logistic regression, topic-only ablation, a metadata rule, random).
- `eval/charts.py` + `eval/report.py`: dependency-free SVG charts following the dataviz skill.
  - Validated palette in light and dark mode, legend plus direct labels, a hover crosshair and a table view.
  - Writes `report/report.html` and `report/simulation.html`.
- 6 new tests (25 in total).

**Findings:**
- The evaluation code is validated: with noise = 0, the precision@10 computed from the logged votes equals the true value exactly. With 5% noise it tracks the truth.
- On pseudo-days (3 real days split into 10), learning is slower than hoped. True P@10 stays near 0 for about 5 digests and reaches about 35–45% by digest 10, against a 3–5% base rate.
- Thompson ≈ greedy on 4–6 users. There is no visible exploration benefit over 10 digests at this scale.
- A sweep of PCA whitening (on/off) × prior variance showed only small differences, all within noise. I decided to tune on real announcement days instead, and back-harvested 11 real days (about 8,900 papers) into a scratch DB for that.

**Tuning on 10 real announcement days** (back-harvested 2026-10-27 to 2026-11-13, 8,938 papers, about 4.9% base rate, 8 users per setting):

| Features | Prior variance | Late true P@10 [95% CI] | Late pool AUC |
|---|---|---|---|
| whitened PCA | 0.05 | 0.50 [0.42, 0.58] | 0.79 |
| whitened PCA | 0.01 | 0.46 [0.39, 0.52] | 0.78 |
| **un-whitened PCA** | **0.05** | **0.62 [0.55, 0.69]** | **0.84** |
| un-whitened PCA | 0.02 / 0.2 / 1.0 | 0.54 / 0.59 / 0.53 | 0.81 / 0.82 / 0.80 |

- The defaults were changed to un-whitened PCA with prior variance 0.05.
- Why it helps: whitening gives noisy minor topic directions as much prior weight as the dominant ones. Without it, the prior acts as a smoothness prior.

**Final simulation (report/simulation.html):**
- Thompson reached a late true P@10 of 62%, greedy 62% and random 3%.
- **Exploration did not beat greedy within 10 digests.** It cost about 1 liked paper per digest: 69 vs 77 liked papers shown per user in digests 2–10.
- Reasons: the simulated taste is static, and the 2 random slots already explore.
- This is reported honestly in the report, and it is a good oral-defense talking point: the exploration–exploitation trade-off is visible in our own data.

**Fixed by hand / by iteration:**
- Two tests were flaky because digests use a fresh random seed each time; their thresholds were loosened. Found by running the suite 5 times, not by luck.
- The AI's first subtitle for the uncertainty chart claimed Thompson "shrinks uncertainty in more directions". The chart showed the two curves almost on top of each other, so the subtitle was rewritten.

### 2026-12-01: Seed the real DB, build M7 part 1 (public demo, README)

**Prompt:** *"continue the project where we left off"*

**Status found:**
- The real two-week run had **not started yet**: there was no `data/` folder and no commits.
- On 2026-11-26 the professor asked for a screenshot of the work. The simulation report was used.

**What the AI did:**
- **Seeded the real DB** with the 8,938 already-embedded papers (Oct 27 – Nov 13): papers and embeddings only, with no digests, votes or settings.
  - The AI first claimed this would save about 20 minutes of embedding on the first start. On re-checking it would not, because the first digest needs the *latest* days, which still have to be embedded. The AI corrected itself before acting.
  - The seed still helps: the frozen PCA is fitted on a much larger sample.
  - `initial_harvest_days` was also cut from 4 to 3, since only the latest complete day is ever shown.
- **Refactored** the slot allocation into a pure `select_digest()` and the "why" logic into a pure `explain_one()`, so the live app and the demo share exactly the same ranking code.
- **Public demo** (`arxiv_digest/web/demo.py`):
  - Per-visitor in-memory models under a URL token (`/s/<token>/`), plus "Next day" and "Start over" buttons.
  - Static report pages, linked only when they are published.
  - It uses URL tokens rather than cookies because the Space runs inside an iframe on huggingface.co, where third-party cookies are unreliable.
- **Deploy:**
  - `digest export-demo` copies public metadata and embeddings only. A test checks that no votes, digests or snapshots are exported.
  - `digest deploy-space <user>/<space>` writes the Space README (Docker SDK) and Dockerfile (no PyTorch/fastembed, only numpy + FastAPI), stages the code and uploads with `huggingface_hub`.
- README with an architecture diagram, usage, evaluation, the simulation results, demo deployment and privacy.
- 4 demo tests (29 in total).

**Checked in the in-app browser:** acting as a visitor who likes LLM papers, 30 votes on day 1 → 9 of the top 10 on day 2 were LLM papers, with "Why" lines pointing at the liked papers.

**Still open:**
- Creating the public GitHub repo and the HF Space needs the user: the HF token, and approval to publish.
- The real two-week run still has to be started by the user.
- *(the user has not fixed anything by hand yet)*

### 2026-12-07: Code review and cleanup before the first commit

**Prompt:** *"before creating everything, run a codereview and simplify runs"*

**Code review** (Claude Code's `/code-review`, high effort, over the whole package): 8 findings, all fixed.
- **Partial harvest became a digest.** Harvest pages are committed one by one, and `digest start` carries on after a failed harvest. So a half-harvested day (for example cs done, stat timed out) could become a digest permanently, and its missing papers would never be shown.
  - Fix: the harvester writes `complete_through` only when *every* OAI set succeeded, and only days up to it count as complete.
- **The launcher could get stuck on "already running".** Closing the console window kills Python without cleanup, so the lock file was left behind every day. The stale check trusted the PID, which Windows reuses.
  - First fix: compare the process start time.
  - The later cleanup pass replaced the whole thing with an OS file lock (`msvcrt.locking` / `flock`), which the OS releases however the process dies.
  - Tested by killing the holder's process tree, which is what closing a console does. Note: on Windows a venv's `python.exe` is a launcher, so killing only the launcher kept the lock held. That was a surprise during testing.
- **Demo after a Space restart.** Votes and "Next day" failed silently: a 307 redirect kept the POST and hit the GET-only `/`.
  - Fix: HTMX requests now get an `HX-Redirect` header, and forms get a 303.
- **Demo races.** There was no per-session lock, so a double-click on "Next day" could create two digest #2s.
  - Fix: a per-session lock, plus the form now sends the day it was showing, so a resubmit can't skip a day.
- **Smaller fixes:**
  - The live stats page and the report used different P@10 definitions; there is now one shared definition.
  - The demo About page linked an unpublished report.
  - The Space README promised a repo link that wasn't there; there is now a `--source-url` option.
  - A docstring named the wrong flag.

**Simplify pass** (`/simplify`: 4 parallel reviewers for reuse, simplification, efficiency and altitude). Applied:
- **Feature layout.** It is now defined once (`FeatureTransform.index`, read from `names()`). Before, column offsets were hand-computed in explain, replay and the demo.
- **Shared helpers:**
  - `load_transform` replaces 4 copies of the transform query.
  - One `main_slot` rule replaces 4 copies.
  - `slot_rates` is shared by the live app and the demo.
  - `stats_rows` now maps over the report's `digest_metrics` instead of re-querying.
  - The demo now loads papers with the same `load_papers` / `feature_matrix` as the real app.
- **Faster votes.** A vote request now renders and explains only the voted card, not the whole digest.
  - The frozen transform and the harvest/backlog status are cached per process / per UTC day. Before, a backlog scan ran on every request, about 22 ms.
- **Demo memory.** Each demo digest kept views into the whole day's feature matrix (about 470 KB). It now keeps copies of only the shown rows. Embeddings are stored as float32.
- **Dead code removed:**
  - `BayesLinear.score` / `score_std`;
  - `fit(dim=)`, since `training_data` now returns the right shape when empty;
  - `Explanation.similar_id`;
  - an unused `before` parameter;
  - a `web/static` package-data entry.
- **Tests.** The shared fixture moved to `tests/conftest.py`. New tests cover the lock, the harvester with a fake arXiv server, partial-harvest days and the expired demo session.

**Skipped, with reasons:**
- **Refactoring the shared templates** to remove the `demo` branches. It is sizeable churn right before the deadline for no behaviour change.
- **Caching the PCA fit across simulation runs.** It would save about 40 s on a tool that is run rarely.
- **Deleting `ingest/api.py`.** It is unused, but the course task names the arXiv API as a data source, so it stays.
- **A reviewer's claim that `_status.html` is empty.** This was wrong: it is one line with no trailing newline.

**Found by the AI along the way:** a pre-existing flaky demo test. It assumed the first, randomly placed paper had been disliked, which holds about 6 times in 7.

**Checked:**
- 32 tests pass, 3 runs in a row.
- The demo was driven in the browser: 30 votes for agent/LLM papers gave an agent-heavy day 2, a double-submitted "Next day" advanced one day, the expired-session redirects work, and there were no server errors.
- A 1-user simulation runs end to end.

### 2026-12-07: Public repo; the demo moves from Hugging Face to GitHub Pages

**Prompts:** *"Commit and create repo"*, then *"Logged in, deploy"*, then the choice *"Static, GitHub Pages"*.

**What happened:**
- **Repo.** The AI asked which of two logged-in GitHub accounts should own it, and pointed out that the work email would be public in commits. I chose BostedAnimal and my Gmail address, set for this repo only.
  - Public repo: https://github.com/BostedAnimal/arxiv-digest
- **Hugging Face refused the Space:** "402 Payment Required". Docker and Gradio Spaces now need a paid PRO plan even on the free CPU; only static Spaces are free.
  - The plan's assumption ("free Docker Space") was out of date. The AI stopped and offered three options: static GitHub Pages, paying for PRO, or another Python host. I picked static GitHub Pages.
- **The static demo** runs the real Python package in the visitor's browser with Pyodide, so "same ranking code as the real app" is still literally true.
  - `demo_core.py`: demo logic and page contexts without a web server, shared by the FastAPI server demo and the browser.
  - `render.py`: one plain Jinja environment, so the browser renders the same templates.
  - `static_demo.py` and `web/site/index.html`: the in-browser entry points and the loader page. Votes, "Next day" and the hash routes are handled in a few lines of JavaScript, instead of HTMX.
  - `digest build-site --publish` exports public data only (`papers.json` and `demo.npz`, about 20 MB, 4.8 MB of it after GitHub's gzip). It zips the package and force-pushes `site/` to `gh-pages`.
- **Checked:**
  - A new test drives the static entry points like a visitor under CPython.
  - The local site was checked in the browser: votes take about 4 ms each, "Next day" about 0.3 s, no console errors.
  - The live site https://bostedanimal.github.io/arxiv-digest/ loads in about 10–14 s on first visit, and votes, "Next day" and the "Why" lines work.

**Lesson:** check hosting terms early. The free tier assumed in the plan had changed since the plan was written.

### 2026-12-07: Catch-up mode (compressing the two weeks)

**Prompt:** *"if i start it now, can it go back two weeks so that i can do it in one go? if not then how can we speed this up? this doesnt need to be a permanent feature i just want to be done with it fast"*

**Decision:** the database already held 10 complete announcement days, 2026-10-30 to 2026-11-13. That is two calendar weeks of arXiv, so nothing new had to be harvested or embedded.

**What the AI built** (small and temporary):
- `digest catch-up` / `catch_up.bat` marks those 10 days as the experiment.
- A *Next announcement day* button opens the next day as soon as every paper of the current digest is rated.

**Kept honest:**
- The test-then-train evaluation is unchanged.
- The report automatically adds a "Pacing" paragraph whenever digests were rated on fewer calendar days than there are digests. It states the dates, and that day-to-day drift in interests can't be seen.
- Caveat for the defense: the hyperparameters were tuned (with simulated users) on these same 10 days, and they are also the public demo's days. The real votes are new, but the days are not unseen.

**Checked:**
- A new web test covers the flow: no button before a digest is fully rated, the days come in order, the block ends after the last day, and the report shows the pacing note.
- A real run on a copy of the database: all 50 rated, then the button opened digest #2 (Nov 2), already ranked.
- The real database was left untouched.

**Fixed along the way:** another flaky test. When the model learns the synthetic taste perfectly, every shown paper is liked, AUC is undefined (NaN), and the test treated that as a failure.
