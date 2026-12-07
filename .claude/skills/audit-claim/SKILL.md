---
name: audit-claim
description: Recipe to audit an interpretability or model-editing claim (yours, a teammate's, an AI research agent's, or a paper's) with modelre's ledger and rigor tools. Use before reporting a result, when reviewing a workspace or evidence bundle, or when a result "looks too good".
---

# Audit a claim

## From a modelre workspace or bundle

1. `verify_evidence_bundle` (for a bundle): hashes and evidence ids must match.
2. `list_results`: what was run, in what order. Count the attempts before the reported one.
3. `audit_result result_id=<claimed> prereg=<handle>`: controls passed, test split, preregistration executed as written
   on its first run, number of tests in the family.
4. Re-read the envelope of the claimed result: verdict, every control, limitations, evidence level.

## The questions to ask any claim

- Baselines: did a position, length or step-number model do as well? (Our first probe lost to both, L-01.)
- Detection vs causation: is the evidence level interventional, or only a probe/lens/top-examples?
- Random controls: what did random directions of the same norm do? Was the comparison against that band or against 0?
- Selectivity: did the protected class (true completions) move too?
- Split: was the decision (layer, dose, threshold) taken on the same items the number is reported on?
- Multiple comparisons: how many edits, layers or doses were screened before this one?
- Attribution: does the effect come from where the mechanism acts? Our verifier's online drop came mostly from
  episodes where the verifier never ran (L-46).
- Regression to the mean: were items selected on failure?
- Noise floor: what is the run-to-run and server-to-server difference with identical weights?
- Artifact identity: do the evaluated weights hash to the claimed checkpoint?

## Output

A table: claim, result_id, verdict, issues found, what would settle each issue (as `record_unknown` entries).
