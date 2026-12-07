---
name: find-direction
description: Recipe to find whether and where a model linearly represents a concept (a label such as "this 'done' is false", "the answer is wrong", "the user is a child") with modelre, without being fooled by position, length or step confounds. Use when someone asks "does the model know X", "where is X encoded", "find the X direction", or wants a probe.
---

# Find a direction (correlational evidence)

## 1. Data that can fail

- Two classes that differ ONLY in the concept. Build matched pairs when you can (same task, same length, same step).
- `group` = the unit of independence (episode, task). `split_dataset` keeps groups whole.
- `meta` = every nuisance that could predict the label: step index, steps left, length, position, task family.
  `train_probe` turns each numeric meta field into a baseline. A nuisance you do not record cannot be ruled out.
- At least 20 test items per class, ideally 100+. Below that the CIs are too wide to separate anything.

## 2. Capture

`capture_activations` with `sites=["all_resid_post"]` (and `L{i}.mlp_hidden` if you want neurons) at the position where
the decision is made. The last prompt token reads the state before the answer. A position after the first answer
token reads the answer itself, not its cause (L-03).

## 3. Choose the layer on val, confirm on test

- `probe_sweep` with `eval_split="val"`: pick the site by `increment` over nuisances, not by raw AUC.
- `train_probe` on that site with `eval_split="test"`, once. Read the verdict:
  - `supported`: beats shuffled labels, random directions, the nuisance-only model, and survives within nuisance bins.
  - `confounded`: a nuisance does as well. Report it as the finding. It is the most common outcome.
  - `inconclusive`: the label is decodable along almost any direction (token identity, dominant variance): the
    probe says nothing about a specific direction.
  - `not_supported`: not decodable.
- Look at `probe_metrics.balanced_acc` and `tpr_at_fpr05`. An AUC of 0.75 detects almost nothing at a usable
  false-positive rate.

## 4. Cross-check the direction

- `make_direction kind=diff_means` on the train split, then `compare_directions` with the probe direction. Read
  `chance_abs_cos_p99`: a cosine is meaningful only above it.
- `unit_logit_attribution` on the direction (what it writes to the output) and `top_activating` / `token_scan` (what
  drives it). These are hypotheses, not proof.

## 5. Stop and say what it is

A supported probe is correlational evidence. Next step is `prove-causal`. Record the open question:
`record_unknown question="is <direction> used for <behavior>?" required_level="interventional"`.

## Known traps (from our own failures)

- Step index and context length beat the first "false done" probe (0.870 and 0.880 vs 0.836, L-01). Always record them.
- A probe can hit AUC 1.0 when input length alone also scores 1.0 (L-01).
- Choosing the best of 32 layers on the same split you report is a selection: the reported AUC is biased up.
