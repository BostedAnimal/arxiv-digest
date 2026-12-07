# AI usage log

**Tool:** Claude Code (Claude desktop app), model Claude Opus 5.5, used for planning, code, tests, review and deployment.

## Key prompts

My own prompts, with spelling tidied and the meaning unchanged.

1. **Start with a plan, not code.**
   > "Here's my task: make a daily digest website that ranks new arXiv papers for a user and learns from thumbs up and thumbs down through active learning or online ranking. Report how ranking quality improves over two weeks of real use. Let's start with an implementation plan and feature choices."

   → A written plan (`PLAN.md`) with the architecture, the features, the learner options and the evaluation, before any code was written.
2. **Set the product rules myself.**
   > "Day 1 should just be totally random, but with more papers, say 50. When we miss a day, the next run should be that day, and the one after that the next day. I don't want it to start automatically; I want to start it myself."

   → A random 50-paper cold start, one announcement day per digest, and a manual start. These replaced the AI's suggestions: seed papers, merged backlog days and scheduled runs.
3. **Test the evaluation before trusting it.**
   > "Build the evaluation first (milestone 6), before I collect real votes."

   → Simulated users with known answers. They confirmed the metrics were correct and caught a bad default setting (62% vs 50% precision).
4. **Review before publishing.**
   > "Before creating everything, run a code review and a simplify pass."

   → 8 review findings, 4 of them real bugs, all fixed, plus a cleanup that removed duplicated code.
5. **Adapt when the plan breaks.**
   > "Static, on GitHub Pages."

   → My choice after the free Hugging Face hosting turned out to be paid. The AI rebuilt the demo to run the same Python code in the browser.
6. **Make it fit my time.**
   > "If I start it now, can it go back two weeks so I can do it in one go? It doesn't need to be a permanent feature; I just want to be done with it fast."

   → A temporary catch-up mode that serves past announcement days back to back. The report says so openly.
7. **Act on what the data showed.**
   > "Let me do four more rounds then. I'll try to be stricter."

   → Four extra days, rated after the report showed I had become too generous mid-way. They confirmed the model's 80% is real.

## Decisions

| Topic | AI proposed | Decided |
|---|---|---|
| Cold start | seed papers | 50 random papers on day 1 |
| Running | scheduled automatic runs | manual start only |
| Missed days | merge them into one digest | one announcement day per digest, oldest first |
| Ranker | linear Thompson sampling | kept |
| Evaluation | test-then-train, random slots for an unbiased base rate, simulated users | kept |
| Features | whitened PCA | un-whitened PCA, after tuning with simulated users (late P@10 50% → 62%) |
| Public demo | Hugging Face Docker Space | static GitHub Pages site running the same Python code in the browser (Pyodide), because Docker Spaces now need a paid plan |
| Two-week run | one digest per day | catch-up mode: 14 announcement days rated back to back, the last 4 more strictly after the drift check; the report states this |

## What had to be corrected

- **Wrong assumptions about the arXiv API**, found by probing it before coding:
  - every record carries `<updated>`;
  - `<created>` is the date of the latest version, not the first.
  - So the AI wrote a new rule for detecting new papers, based on the paper ID's month.
- **An over-claim in a chart subtitle** ("Thompson shrinks uncertainty more") that the data didn't show. Rewritten.
- **A wrong time-saving claim** about pre-loading the database. The AI caught it before acting.
- **Bugs found by the code review:**
  - a failed harvest could turn an incomplete day into a digest;
  - a lock file left behind by a closed window could block the next start;
  - demo sessions broke after a server restart or a double-click.
- **Flaky tests**, caused by random seeds and by an undefined AUC when every shown paper was liked. Fixed.

## Findings worth defending

- Learning works: in the simulation, late precision@10 is about 12× the base rate.
- Thompson sampling did **not** beat greedy ranking within 10 digests, and it cost about one liked paper per digest. The simulated taste never changes, and the random slots already explore.
- Real use: 80% of the model's top 10 were papers I liked in the last days, against 20% for random papers (4.0×).
- Caveat: the settings were tuned with simulated users on 10 of the days that were later rated for real.
