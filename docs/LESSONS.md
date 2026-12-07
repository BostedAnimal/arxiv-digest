# Lessons learned

## 1. Exploration found good papers, but it cost about one liked paper a day

Every digest had 19 top picks, 4 exploration picks (the best papers under one random Thompson sample of the
model) and 2 completely random papers. How often I liked each kind, days 2–14:

| Pick type | Liked |
|---|---|
| Top picks | 72% (177 of 247) |
| Exploration picks | 46% (24 of 52) |
| Random papers | 31% (8 of 26) |

- **Exploration got smarter as the model learned.** In days 2–5 I liked only 19% of the exploration picks,
  barely better than random, because the model was unsure about almost everything. In days 11–14 it was 50%,
  against 12% for random papers. By then it was picking papers the model was unsure about, but that were close to
  my taste: about 4× better than chance.
- **It still cost something.** In the last stretch the top picks hit 74% and the exploration picks 50%, so swapping 4
  top picks for exploration lost me about one liked paper per digest.
- **The gain didn't show up in ranking quality.** In the replay, my model and plain logistic regression were tied.
  In the simulation, Thompson sampling also tied with greedy ranking over 10 days.
- My conclusion: with only two weeks and a taste that doesn't change, exploration doesn't pay off yet. It would
  matter more over months, or when interests drift.

## 2. The random papers caught me getting too easy on the ratings

I added the 2 random papers per day as a measuring stick: their quality can't improve, so if I like more of them,
it's me who changed. I expected them only to give the "liked by chance" number, but they turned out to be the most
useful part of the evaluation.

| Days | Random papers liked | Top picks liked |
|---|---|---|
| 2–5 | 12% | 57% |
| 6–10 | **60%** | **82%** |
| 11–14 (added after seeing the drift, rated more strictly) | 12% | 74% |

- In the middle stretch I liked everything more. Rating 25 papers per digest back to back made me tired and
  generous. Without the random papers I would have reported 82% and credited the model for my mood.
- I only noticed this when the report came out after the first 10 days. So I added 4 more days (11–14) and rated
  them more strictly. That brought the random papers back down to 12%, close to day 1's 20%. The model still did
  well: 74% of all its top picks and 80% of its top 10 (days 12–14) were papers I liked. So that part of the
  improvement really is the model's.
- My lesson: you can't measure a recommender with only the recommended items. You need a control group that the
  model doesn't choose, even in a one-person experiment.
- Second lesson: one digest per day, as originally planned, would probably have avoided the fatigue. Rating
  14 days in two sittings was faster but noisier.

## 3. Other things I'd do the same way again

- **Build the evaluation before collecting data.** The simulated users showed the metrics were correct
  (with noise switched off, measured = true). They also caught a bad default: whitened PCA features lowered
  precision from 62% to 50%.
- **Test against the real API first.** arXiv's OAI data didn't match my assumptions: revisions look like new
  papers, so I needed a rule based on the paper ID's month.
- **The learner mattered less than expected.** Linear models all performed about the same, and "topics only" did as
  well as the full feature set. The text embeddings carry most of the signal.

## 4. Working with an AI coding assistant

I used Claude Code (model Claude Opus 5.5) for planning, code, tests, review and deployment. The key prompts and
corrections are in [`AI_LOG.md`](AI_LOG.md).

- It built most of the code fast, but **its claims had to be checked against the data**. Twice it over-claimed: a
  chart subtitle the numbers didn't support, and a time saving that wasn't real. Both were caught by looking at the
  actual output.
- **A separate code-review pass found real bugs** that normal testing hadn't: partial downloads becoming digests,
  a lock file blocking the app, demo sessions breaking after a restart.
- **Plans meet reality.** The free hosting I planned for (Hugging Face Docker Spaces) had become paid, so the demo
  moved to a static GitHub Pages site that runs the Python code in the browser.
