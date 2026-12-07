# Development notes: v0.1 build report, 2026-11-09

This is the report written when v0.1 was finished, kept as a record. The current state is in the README.

License Apache-2.0.

## What exists

- **Library + MCP server + CLI** (`src/modelre/`, about 4,850 lines): 44 tools in 14 families. They cover
  open/inventory (dense, MoE, hybrid Gated DeltaNet + attention, vision tower), datasets with clusters and nuisance
  variables, trajectory replay, activation capture/import, logit lens, probes with mandatory baselines, directions,
  steering, directional/unit ablation, activation and attribution patching, top activations, token scan, logit
  attribution, small TopK SAE, weight diff with singular-vector export, rank-one/ROME/AlphaEdit edits,
  orthogonalization, merges (linear, task arithmetic, TIES, SLERP), save/verify checkpoints, paired evaluation,
  power check, preregistration, audits, evidence bundles and an unknowns ledger.
- **One envelope for every result**: verdict with its rule, controls, evidence level (observational < correlational <
  interventional < held_out_interventional), limitations, next steps, evidence (input sha256 including in-memory
  weight hashes and edit lineage, seed, library profile, result digest), untrusted-content marking, and an
  `evidence_id`. Errors are structured with hints. Design: `docs/DESIGN.md`. REA patterns adopted: `docs/REA_STUDY.md`.
- **Skills** (8, `.claude/skills` mirrored to `.agents/skills`): investigate-model, find-direction, prove-causal,
  diff-checkpoints, edit-weights, audit-claim, replay-agent, interp-guardrails. Every number in them cites a lesson
  id. `scripts/check_skills.py` (run by pytest) fails if a skill names a tool, parameter or key that does not exist.
- **Docs**: ACCEPTANCE (written before building), REA_STUDY, FIELD_SURVEY (methods + software, Nov 2026, with
  dated sources, and a comparison with 7 existing interpretability MCP servers), LESSONS (78 lessons, 458
  citations to the hackathon repo, checked by `scripts/check_citations.py`: 0 failures; ranked gap backlog),
  DESIGN, ASTRA_BENCH.

## Verification

- `pytest -q`: 98 passed, CPU, offline, about 70 s. That includes the planted-mechanism end-to-end tests on the Llama
  and hybrid DeltaNet layouts. Planting uses raw torch only. The tools find the edited tensor (cos > 0.95 with
  truth), recover the direction by probing (cos > 0.8, base model at chance), name the trigger token from the weight
  diff, and show a dose response and an ablation effect beyond random bands. The fake-effect checks pass too: 10
  random directions over 6 doses never `supported`, a length label `confounded`, score noise `no_detectable_gain`,
  and a non-directional lever not selective. Also MCP stdio with a real client, evidence bundles with a tamper test,
  checkpoint tamper detection, the TIES identity, and refusals of silent errors.
- **Fresh-context review** (verifier subagent, did not write the code), first pass: PASS WITH ISSUES on A1-A12.
  - Two high findings: a random direction could be `supported` with few random controls or via best-of-doses, and
    `ablate_direction` had no coherence gate. Seven medium/low findings: TIES applied weights twice, selectivity
    ignored direction, `verify_checkpoint` said ok on a tampered file, a failed cluster control did not gate,
    silent truncation, probe direction fit on test items, ties in Spearman.
  - All fixed, with regression tests.
  - Second pass by a fresh reviewer: F2 to F9 FIXED, F1 PARTIAL, no regressions.
  - After two more tightening rounds (alpha 0.01, 20 random ablations, 2x margin over the most extreme control), the
    residual measured rate is 3/80 random directions `supported` by `ablate_direction` and 0/40 by `steer`
    (`scripts/measure_false_positives.py`).
  - I stopped there under the loop rule. It is documented in DESIGN as a residual risk: a supported ablation needs a
    protected set and held-out confirmation.
- **Agent usability** (fresh `claude -p`, only the MCP server + skills, no shell or file access; mystery checkpoint
  with drift + one planted mechanism; graded against truth and the workspace ledger; `evals/agent_usability/RESULTS.md`):
  - Generator v1 pilot: Opus 2/2 pass. Sonnet's single run failed the trigger check, and that exposed a flaw in my
    generator (the planted edit also fired on another token more strongly). Fixed in v2.
  - v2 before the review fixes: Opus 2/2, Sonnet 1/2. The fail was a causal test on 4 items, reported `inconclusive`.
  - v2 after the review fixes: 3/3 (Opus 1, Sonnet 2), $0.26-0.83 and 38-78 s per run.
  - Limitations: no negative case (every mystery has a plant), toy model, n = 3 to 4 runs per configuration.
- **Secret scan** of tree and history: 0 hits.

## Can a Claude session reproduce an AI research agent's (Astra's) analyses with the same precision?

`docs/ASTRA_BENCH.md`. Blind replications: a fresh session gets a prose spec and a copy of the data in a directory
outside the repo, never the scripts or the targets. Tool calls touching the original repo or the targets fail the run.
- C2, Astra's 4B note-onset kernel probe on saved captures (exact targets from Astra's output): Opus and Sonnet both
  7/7 at 1e-6. Primary AUROC, controls, the 24 secondary AUROCs and the bootstrap intervals all match. 15-24 s, $0.11-0.16.
- C1, the 0.8B loop direction on the local rollout snapshot, done through the modelre tools: Opus 7/7 at 1e-6 (24
  per-layer AUROCs, counts, baselines). Sonnet got every AUROC exact but rounded the two baselines to 4 decimals, so
  6/7. The paper's 0.893 and Astra's 0.904 come from other snapshots that are not on disk; targets were frozen from
  the hackathon's own code on the local snapshot.
- While preparing C1 I found and fixed a toolkit bug: my grouped k-fold used an unstable sort. It matched L10 by
  chance and was off by up to 0.036 elsewhere. A test now pins equality with scikit-learn.
- What this does and does not answer: on deterministic re-analyses, yes, same precision, in under a minute. Open-ended
  research (choosing experiments, edits, GPU runs, judging what is real) is not tested. That needs the H100 benches,
  specified in ASTRA_BENCH.md (C1 level B, C2 re-capture, H1 perceive, H2 main probe). All of them need image inputs,
  which are not wired yet.

## Not done / next (ranked)

1. Image inputs for VLMs in `capture_activations`. Tools currently refuse image items instead of silently dropping
   them. This blocks every real Holo replay and every H100 bench.
2. A run on a real checkpoint on GPU (Qwen3.5-0.8B or Holo-3.1-0.8B on CPU is feasible next; the 4B needs the H100s).
   `device="auto"` sharding is implemented but untested on GPU.
3. The LESSONS gap backlog: production-sampler generation metric, random weight-edit controls matched on realized
   norm, replay-fidelity tool, label-rule hashing, placebo arms, discriminability check.
4. A negative-case agent eval, and repeated runs for variance.
5. A vLLM / nnsight backend for scale, and loading public SAEs (SAELens).

## Sources applied (research first)

REA (github.com/morluto/rea) for envelope, evidence ids, unknowns ledger and provenance. AuditBench (arXiv
2602.22755, 2026) and "Pitfalls in Evaluating Interpretability Agents" (arXiv 2603.20101) for evaluating tools inside
the agent loop. Hewitt and Liang control tasks (arXiv 1909.03368) and Heimersheim and Nanda's patching best practices
(arXiv 2404.15255) for probe baselines and patching controls. Details and dates are in `docs/FIELD_SURVEY.md`.
