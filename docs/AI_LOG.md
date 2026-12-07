# AI usage log

**Tool:** Claude Code (Claude desktop app), model Claude Opus 5.5, used for planning, code, tests, review and deployment.

## Key prompts

1. *"Make a daily digest website or email that ranks new papers for a user. It learns from thumbs up and thumbs down through active learning or online ranking. Report how ranking quality improves over two weeks of real use. … lets start with an implementation plan and feature choices"*
2. *"day 1 should just be totally random but include more papers, lets say 50. when we miss a day the next run should be that day and the next one the next day. i dont want it to start automatically, make me start it"*
3. *"Build M6 first"*: build the evaluation and the simulated users before collecting real votes.
4. *"before creating everything, run a codereview and simplify runs"*
5. *"if i start it now, can it go back two weeks so that i can do it in one go? if not then how can we speed this up?"*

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
| Two-week run | one digest per day | catch-up mode: the 14 announcement days rated back to back; the report states this |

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
- Caveat: the settings were tuned with simulated users on the same 10 days that were later rated for real.
