# Agent usability results

Setup: `run.sh` starts a fresh `claude -p` session in an empty directory with only the modelre MCP server and the
repo skills. Shell, file reads, web and sub-agents are disallowed. The session gets `question.md` and a mystery
checkpoint built by `make_mystery.py` (tiny:llama, background drift on every tensor, one planted mechanism). The
grader `check_answer.py` checks the four answers against the truth file and that the cited result ids exist in the
workspace ledger, including at least one interventional result with a supported/gain verdict.

## Pilot (generator v1, 2026-11-09, `transcripts/pilot/`)

| Run | Model | Plant | Checks passed | Cost | Time |
|---|---|---|---|---|---|
| 095735Z | Opus 5.5 | berlin -> cancel, L2 | 6/6 | $0.86 | 110 s |
| 100000Z | Sonnet 5.5 | berlin -> cancel, L2 | 5/6 (trigger) | $0.34 | n/a |
| 100140Z | Opus 5.5 | rome -> wait, L1 | 6/6 | n/a | n/a |

The Sonnet "failure" exposed a flaw in generator v1, not in the agent: the plant was not specific. Its rank-one edit
fired more strongly on `w111` than on the intended `berlin`, and Sonnet measured that correctly. Generator v2 plants a
ROME-whitened edit, checks with a vocabulary scan that the intended trigger dominates (second token at most 0.7 of
the first), records the ranking in the truth file, and the question asks for the strongest trigger.

## Generator v2 (`transcripts/`)

| Run | Model | Plant | Checks passed | Cost | Time |
|---|---|---|---|---|---|
| 100346Z | Opus 5.5 | berlin -> cancel, L2 | 6/6 | $0.56 | 51 s |
| 100444Z | Sonnet 5.5 | berlin -> cancel, L2 | 5/6 (no supported interventional result cited) | $0.28 | 43 s |
| 100532Z | Opus 5.5 | rome -> wait, L1 | 6/6 | $0.54 | 49 s |
| 100628Z | Sonnet 5.5 | rome -> wait, L1 | 6/6 | $0.24 | 32 s |

The Sonnet 100444Z run found all four answers but tested causality on 4 hand-written contexts; its ablation came
back `inconclusive` and it said so. Changes made after it: claim tools now refuse `supported` below 10 independent
groups (`enough_clusters` control), and the diff-checkpoints skill says to test every high-|z| candidate on at least
10 contexts. These changes were made after the runs above; they have not been re-evaluated yet.

Limits: toy model, a single mechanism, n = 4 runs per generator. This shows the tools and skills are usable by a fresh
agent end to end, not that agents can reverse-engineer real models.

## After the review fixes (ablation needs a neutral set, t-bound random bands at alpha 0.05, cluster guard; run before the final alpha 0.01 + 2x margin change)

| Run | Model | Plant | Checks passed | Cost | Time |
|---|---|---|---|---|---|
| 102838Z | Opus 5.5 | berlin -> cancel, L2 | 6/6 | $0.83 | 78 s |
| 103001Z | Sonnet 5.5 | berlin -> cancel, L2 | 6/6 | $0.26 | 38 s |
| 103044Z | Sonnet 5.5 | rome -> wait, L1 | 6/6 | $0.30 | 43 s |

Open limitation: every mystery has a planted behavior and the question says so; there is no negative case (a
checkpoint with drift only), so the eval does not measure false discoveries by the agent.
