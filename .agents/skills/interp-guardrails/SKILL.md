---
name: interp-guardrails
description: The rules learned the hard way in a two-day reverse-engineering study of a computer-use agent (Holo-3.1-4B), as a checklist to run before trusting or reporting any interpretability or model-editing result. Use before every report, when a result looks good, when choosing a control, and whenever another skill says "report".
---

# Guardrails (each rule cites docs/LESSONS.md, where the source lines are)

## Before any internals work
- Can anything tell the classes apart at all (a judge, the text, a nuisance-only model)? If nothing can, an internal
  detector is unlikely; consider an external verifier (L-15).
- What does the label mean, and how does the harness score it? Infeasible tasks turned "false done" into correct
  answers (L-04, L-05).
- Plan the sample: `power_check` gives the minimum detectable effect. On 45 tasks it was 17 points (L-36).

## Correlational results
- Probe AUC against step index, length and read position on the same held-out split, every time (L-01). The first
  "false done" probe scored 0.836; step index alone 0.870, context length 0.880.
- Read decisions before the model writes them (L-03).
- Selection and estimation on the same split is exploratory (L-33). `probe_sweep` selects; `train_probe` on test confirms.

## Interventional results
- Decodable is not causal: `ablate_direction` from every writer, compared with random erasures (L-08).
- Random controls are distributions, not zero; they can move behavior by themselves (L-16, L-17).
- Doses in residual-norm units, swept to the breaking point (L-26).
- Behavior means generated actions under the production sampler, not log-probs (L-09, L-10).
- Selectivity on the protected class is the primary metric (L-22). `protected_set_given` must pass before any
  "this fixes X" claim.
- An intervention that did not fire is a bug, not a null (L-20). Tools raise an error if a hook never ran.

## Comparisons and claims
- Gain only if the paired 95% CI lower bound is > 0, under a rule written before the result (L-29, L-30): `preregister`.
- Bootstrap over clusters (tasks, episodes), never rows; at least 10 clusters, 20+ for a final claim (L-35).
- Never compare with the run that selected the failures: half of them do not repeat with no change at all (L-39).
- Same serving stack for every arm, and an original-vs-original arm for the noise floor (L-40, L-41).
- The test split is a budget: `audit_result` counts its reads (`test_split_reads`) (L-32).
- Count every test in the family; know the minimum attainable p (L-34): `tests_in_family`, `p_floor_ok`.
- A met criterion is not an attributed effect: split by whether the mechanism ran (L-46), and add a placebo arm (L-47).

## Weights and checkpoints
- Report realized vs intended edits after the dtype cast: `entries_vanished_by_dtype` (L-57).
- Tied embeddings: an embedding edit is a head edit (L-53).
- Pin every model by revision and weight hash; `save_model` then `verify_checkpoint` (L-58, L-59).

## Agents and process
- Bind every audit to the exact artifact (L-72). Run a fresh-context adversarial review before reporting (L-73).
- Never weaken a check to pass it; keep failed receipts (L-74). Generate every number from data (L-76).

## Not enforced by any tool yet (do them by hand)
Production-sampler metric with stop tokens (L-09, L-56), random weight-edit controls matched on realized norm (L-17),
replay-fidelity check (L-43), image preprocessing that matches the agent's server (L-51, L-55: resize images
the way the server did before make_dataset; tools refuse a model without an image processor rather than drop images), label
rule hashing (L-06), placebo arms (L-47). See the gap list at the end of docs/LESSONS.md.
