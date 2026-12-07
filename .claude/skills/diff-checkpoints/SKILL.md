---
name: diff-checkpoints
description: Recipe to reverse-engineer what changed between two checkpoints of the same architecture (a fine-tune, a merge, a planted or published edit, a suspicious model) and what the change does, with modelre. Use when given a modified model and a base, when asked "what did this fine-tune change", "is there a backdoor / planted edit", "audit this merge".
---

# Diff two checkpoints

## 1. Open both, same dtype

`open_model` the base and the changed model with `dtype="float32"` on CPU or the same dtype on GPU. Different dtypes
create a diff everywhere.

## 2. Where and what shape

`diff_weights model_a=base model_b=changed save_directions=true top_k=10`:
- `n_changed` vs `n_unchanged`: a planted edit touches 1-3 tensors; a fine-tune touches nearly all.
- `rank_one` and `top1_energy`: rank-one deltas in an MLP down projection are the signature of ROME / MEMIT /
  AlphaEdit-style edits.
- `top_changed_rows_as_tokens` on embedding or output-head matrices names the tokens whose rows changed.
- `per_layer_sq_norm`: where the change concentrates.
- Saved directions: `sv_<param>_out` (what the change WRITES, residual space for down projections) and
  `sv_<param>_in` (what READS it, neuron space for down projections).
- Tied embeddings (see `limitations`): an embedding change is also an output-head change.

## 3. What it writes and what triggers it

- `unit_logit_attribution direction=sv_..._out`: tokens it promotes and suppresses (direct path only; the sign of a
  singular vector is arbitrary, read both ends).
- `token_scan model=changed site=L{i}.mlp_hidden direction=sv_..._in`: input tokens that drive it. Read
  `most_extreme` (sorted by |z|). Re-scan with a short `prefix` such as "the cat" if the default BOS-only scan is weak.
- `top_activating` on a realistic dataset for contextual triggers.
- A rank-one edit reads one direction of neuron space, so it fires for EVERY input whose key has a component along it.
  Expect several tokens with high |z|. Treat each as a candidate and measure each one behaviorally (step 4) before
  naming "the" trigger; the strongest by behavior is the answer, not the first in the scan.

## 4. Does it do what it seems to do

- Build trigger and non-trigger datasets from step 3, at least 10 varied contexts per candidate token (claim tools
  return `inconclusive` below 10 independent groups). `compare_models model_a=base model_b=changed` on each, with a
  metric on the promoted token (`logit_diff` or `generate_match`).
- `steer` the base model with `sv_..._out` at the layer's `resid_post`: does it reproduce the behavior?
- `ablate_direction` on the changed model at trigger items, with `neutral_dataset` = non-trigger contexts: does
  removing the direction remove the behavior without breaking the model?

## 5. Report

Edited parameters, rank, trigger, effect, each with its `result_id`, and what remains open (`list_unknowns`).
