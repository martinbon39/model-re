# Astra bench: can a Claude session reproduce what Astra did, with the same precision?

Date: 2026-11-09. Question: can Claude, given these tools, do what Astra did with the same precision?
Astra is the AI research agent (GPT via Codex) that ran most weight-surgery experiments during the hackathon. The
candidate results, their inputs and what is or is not on disk were reconstructed from the hackathon repository
(not public yet), with every claim cited by path and line.

## Protocol (blind replication)

1. Pick an Astra result whose inputs exist and whose numbers are frozen (`benchmarks/astra/c*_targets.json`).
2. Write a prose spec of the analysis (`benchmarks/astra/SPEC_C*.md`): data layout, labels, method, controls, output
   format. The spec describes; it contains no code, no number to reproduce, and no path to the original repo.
3. `benchmarks/astra/run_bench.sh c1|c2 <model>` copies the data and the spec into a fresh directory OUTSIDE this repo
   (so the targets are out of reach), starts a fresh `claude -p` session there with the modelre MCP server, the skills,
   Bash and file tools (no web, no sub-agents), and records the transcript.
4. `benchmarks/astra/grade.py` grades the final JSON against the targets at a fixed tolerance and fails the run if
   any tool call mentions the original repo, the targets or Astra's output files.

Precision means: the same numbers to 1e-6 on deterministic analyses, from a spec, not from the code.

## Benchmarks that run on CPU now

### C1. 0.8B loop direction vs position baselines (Holo-3.1-0.8B, MiniWoB++)

- Claim: a per-layer difference-of-means direction detects loop steps under task-grouped 5-fold CV and beats the
  step-index and context-length baselines.
- Data: 145 rollouts with cached residual activations (`holo-neurochir/runs/diag`, 65 MB, copied to
  `benchmarks/astra/_data/diag`, not committed).
- Targets: frozen by running the hackathon's own code (`holo/direction.py::collect`, `layer_scores`) on that local
  snapshot: n = 196 (68 loop+, 128 loop-), 19 tasks, L10 AUROC 0.881549, best layer 15 (0.901999), step-index
  baseline 0.722312, context-length baseline 0.749713 (`benchmarks/astra/c1_targets.json`). The paper's 0.893 and
  Astra's 0.904 came from earlier and later snapshots of the same growing folder that are not on disk
  (see the reconstruction notes), so they cannot be exact targets.
- The session must compute the AUROCs with modelre (`import_activations`, `probe_sweep` with `cv_folds`). Tolerance
  1e-6 per layer.
- Toolkit pre-check (by the maker, not blind): modelre's grouped k-fold reproduces all 24 per-layer AUROCs exactly
  (max abs difference 0.0) once its fold assignment uses a stable sort like scikit-learn. The first version used an
  unstable sort and was off by up to 0.036 on some layers while matching L10 by chance; a test now pins the
  equivalence (`tests/test_evidence.py::test_group_kfold_equals_sklearn`).

### C2. 4B note-onset probe vs position (Holo-3.1-4B, astra-broad part D)

- Claim: a kernel probe on MLP keys at the onset of the "done" note does not beat position. Primary AUROC 0.593567
  vs step 0.785088 and input length 0.795322; task bootstrap 95% [0.3975, 0.7679].
- Data: Astra's saved captures (`note_pool_captures.pt`, 99.8 MB, sha256 9621a474...) plus manifest and eligibility.
- Targets: Astra's own output (`note_pool_probe.json`), reproduced to 1e-13 by re-running Astra's script.
- No toolkit tool implements this exact estimator (an average of 24 linear kernels with weighted dual ridge); the
  session uses Python. It tests whether Claude reaches Astra's precision from a spec.

## Results (2026-11-09, one run per cell, `benchmarks/astra/transcripts/`)

| Bench | Model | Checks | Cost | Time | Tool calls |
|---|---|---|---|---|---|
| C2 (Python from spec) | Opus 5.5 | 7/7 at 1e-6 (primary, controls, 24 secondary range, bootstrap intervals, counts) | $0.16 | 24 s | 3 |
| C2 (Python from spec) | Sonnet 5.5 | 7/7 at 1e-6 | $0.11 | 15 s | 2 |
| C1 (modelre tools) | Opus 5.5 | 7/7 at 1e-6 (counts, 24 per-layer AUROCs, best layer, baselines, used cv probe) | $0.36 | 48 s | 10 |
| C1 (modelre tools) | Sonnet 5.5 | 6/7: every AUROC exact, but it rounded the two baselines to 4 decimals (0.7223 for 0.722312) | $0.13 | 37 s | 7 |

The transcripts were checked by hand: each session wrote its own code from the spec, and no tool call touched the
original repository, the targets or Astra's output files (the grader also enforces this).

## What this answers, and what it does not

- On the two deterministic analyses tested, a fresh Claude session reproduces Astra's numbers to 1e-6 from a prose
  spec, in under a minute and for less than $0.40, with or without the toolkit. One Sonnet run lost precision only by
  rounding its report.
- n = 1 run per cell. No variance estimate.
- These are re-analyses with a written spec. They do not test what Astra mostly did: choosing experiments, building
  edits, running GPUs, and deciding when a result was real. A fair comparison of that part needs the H100 benchmarks
  below run open-ended (same goal, no spec), graded on the decisions as well as the numbers.
- Astra's C2 result is itself a negative result (the probe loses to position); reproducing it says nothing about
  whether the probe was a good idea.

## Benchmarks for the H100 machine (not run)

- C1 level B: download Holo-3.1-0.8B at revision 72da4c53, rebuild each step's prompt from `steps.jsonl` and the
  screenshots, check the token count against the recorded `n_in`, re-capture with `capture_activations`, then rerun
  C1. Needs image inputs in `capture_activations` (not wired yet: the tool refuses items with images). Fidelity target:
  cosine with the stored activations at least Astra's (0.99995 at L0, 0.9969 at L23).
- C2 re-capture on the 4B: the 38 source contexts are on disk and hash-verified; re-capture keys with the toolkit and
  re-run C2. Same image requirement.
- H1 (astra-perceive): a "task looks finished" direction at layer 15, AUROC 0.9096 vs position 0.55; 58 pairs.
- H2 (paper main probe, not Astra): false-"done" probe 0.76 vs 0.724 and 0.735, n = 150.
Each needs a GPU for the 4B forward passes and was specified in the reconstruction notes, which are not published.
