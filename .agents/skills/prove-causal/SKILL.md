---
name: prove-causal
description: Recipe to test whether a direction, neuron set or site CAUSES a behavior with modelre (steering dose sweeps, directional ablation, unit ablation, activation patching), against random controls and with selectivity on a protected set. Use after a probe or a weight diff suggests a mechanism, or when asked "is this direction used", "does this neuron matter", "where does the information flow".
---

# Prove a mechanism is causal (interventional evidence)

## Sufficiency: `steer`

- Doses are multiples of the mean activation norm at the site. Sweep both signs and far enough to break the model:
  `doses=[-2,-1,-0.5,-0.25,0.25,0.5,1,2]`. Our first steering used 0.13 and 0.23 of the norm and proved nothing (L-26).
- `n_random >= 8` (20 for a final claim). The verdict compares with the random band, not with zero: on Holo a
  norm-matched random direction itself raised false "done" by 15.8 points (L-16). Read `random_mean` per dose.
- `kl_ceiling` marks doses that break the model; give `neutral_dataset` so KL is measured on ordinary contexts.
  Effects only at incoherent doses are `inconclusive`.
- Give `protected_dataset` (cases that must not change, e.g. TRUE "done"). Without it, selectivity is untested. Every
  lever we found that reduced false "done" also reduced true "done" (L-22).
- Prefer a `generate_match` metric for behavior claims. Log-prob margins moved under edits that did not change a
  single decision (L-09, L-10).

## Necessity: `ablate_direction`, `ablate_units`

- `ablate_direction sites="all_layers"` removes the direction from the whole residual stream. Give `neutral_dataset`
  (ordinary contexts): without it the tool cannot tell a necessary direction from an ablation that breaks the model,
  and returns at most `inconclusive`. A direction can be
  perfectly decodable and unnecessary: erasing a 0.89-AUROC loop direction removed the marker and left the loops (L-08).
- `ablate_units mode="mean"` (zero ablation is off-distribution and overstates effects).

## Localization: `patch_activations`, `attribution_patching`

- Paired clean/corrupt datasets of the same length and order. Check `self_patch_is_identity` passed.
- `attribution_patching` estimates many sites cheaply; trust only sites confirmed by exact patching
  (`verified` entries).
- On Gated DeltaNet layers the recurrent state carries earlier positions: a single-position patch does not replace it.

## Confirm on held-out data

1. Fix site, dose, metric and decision rule on `val`.
2. `preregister` the exact `steer` / `ablate_direction` / `compare_models` arguments with `split="test"`.
3. Run them once. `audit_result result_id=... prereg=...`.
4. `resolve_unknown` with that result (it requires interventional evidence).

## What to report

Effect with CI, random band, z vs random, dose response (Spearman), KL at the claimed dose, selectivity on the
protected set, evidence level. If the verdict is `not_supported`, that is the finding.
