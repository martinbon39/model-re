---
name: edit-weights
description: Recipe to change a model's behavior by editing its weights in closed form with modelre (rank-one / ROME-style / AlphaEdit MLP edits, directional orthogonalization, merges), then save, verify and evaluate the result honestly. Use when asked to "fix the model in the weights", "remove a direction", "compile this steering into the weights", "merge these checkpoints", or to reproduce a published edit.
---

# Edit weights without fooling yourself

## Before editing

- You need a causal result first (`prove-causal`). Editing a merely decodable direction is how we spent a night on
  about 15 edits that moved nothing that mattered (L-08, L-22).
- `preregister` the evaluation: model pair, dataset, `split="test"`, metric, `protected_dataset`, decision rule.

## Edit

- `edit_rank_one` (`method="rome"` or `"alphaedit"`, `preserve_dataset` = contexts that must not change). Read the
  controls:
  - `realized_over_intended_write`: the write actually achieved at the keys. AlphaEdit projects the edit on the null
    space of the preserve keys; when the key lies in their span the write shrinks, and the control says so.
  - `entries_vanished_by_dtype`: bf16 rounding can erase small edits (on Holo 88 of 426 tensors did not change, L-57).
  - `preserve_drift_relative`: damage on preserve keys.
- `orthogonalize_direction`: removes a direction from every residual writer (attention and DeltaNet output projections,
  MLP down projections, embeddings). Check `limitations` for tied embeddings.
- `merge_models` (linear, task_arithmetic, ties, slerp): lineage is recorded. Merging `embed_tokens` of a tied model also
  merges its output head.

Every edit produces a new handle; the original stays untouched and the delta is stored as an artifact with its sha256.

## Verify the artifact

`diff_weights` original vs edited: only the intended tensors changed, with the intended rank. `save_model` then
`verify_checkpoint`: file hashes and reloaded weights must match the manifest exactly. Serve that directory and compare
the served model's identity with the manifest before trusting any served evaluation.

## Evaluate

- `compare_models` on the preregistered test split, with `protected_dataset`. A gain needs the CI lower bound > 0 and
  the protected set not harmed.
- If items were selected because the original failed on them, set `meta.selected_on_failure=true`: half of the
  selected failures disappear on a plain re-run (regression to the mean, L-39).
- Same server, same seed, same harness for both arms. Two servers serving identical weights differed by 4.4 points (L-40).
- `audit_result` with the preregistration. Report `no_detectable_gain` as plainly as a gain.
