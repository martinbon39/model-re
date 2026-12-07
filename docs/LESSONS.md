# Lessons from the Holo-3.1 hackathon, mapped to modelre

## Top rules

1. A probe AUROC means nothing until it beats step index, context length and read position on the same held-out split (L-01).
2. Decodable is not causal. Erase the direction from every writer and check that behavior moves beyond random erasures (L-08).
3. Measure behavior by generation with the production sampler. Log-probs and margins read after a written conclusion are diagnostics (L-03, L-09).
4. Test every lever on the protected class too (true "done"). Report target change, protected change and their difference with a CI (L-22).
5. Random controls are not null. Draw several, match them on realized post-cast norm, and compare with the original as well (L-16, L-17).
6. Express doses in units of the residual norm and sweep until the model breaks. A null at a small dose is not a negative result (L-26).
7. Claim a gain only when the paired 95% CI lower bound is above 0, under a rule committed before the results (L-29, L-30).
8. Bootstrap over tasks or episodes, never over samples, and compute the minimum detectable effect before running (L-35, L-36).
9. Never score an edit against the run that selected the failures: only half of them fail the same way again with no change at all (L-39).
10. Run every arm on the same serving stack, and measure original-vs-original noise there (L-40, L-41).
11. A held-out split is a budget. Do not select and estimate on the same data, and log every read of the test split (L-32, L-33).
12. Check what a label means (infeasible tasks) and how the harness scores it before computing anything (L-04, L-05).
13. Report realized edits after casting, treat a tied embedding edit as a head edit, and pin the identity of every model and library (L-53, L-57, L-58).
14. Prove replay fidelity and tag every result with its evidence level. Offline screens did not predict online score (L-43, L-45).
15. Before searching internals, check that something can tell the classes apart at all. Here, nothing inside Holo could (L-15).

## Conventions

- What this is: every methodological lesson from the Holo-3.1-4B weight-surgery hackathon (H Company x 42AI, Computer Use
  track, 2026-11-07 to 2026-11-09), merged from two extraction passes and deduplicated. Each lesson gives the rule, what
  happened with numbers, the sources, and the modelre tool and control that enforce it today.
- Lesson IDs are new (L-01 to L-78). "was" lists the IDs of the two source passes: L-R-nn (paper and reports) and L-J-nn
  (journal, log, code). Section G of the journal pass (critique of the weight-surgery skill) is cited as "skill G.n".
- Citations are `ComputerUseHackaton/<path>:<line>` relative to the hackathon repository. That repository is not
  public yet: the [paper](https://doi.org/10.5281/zenodo.24061167) is the public record, and the citations keep the
  trail for the authors and for a later release (clone it next to this repository or set `CUH_ROOT`).
  `scripts/check_citations.py` checks that each file and line exists. Each citation was also read by hand on 2026-11-09 and supports the sentence it backs.
  Corrections made then are listed under "Citation corrections" at the end.
- Availability (checked 2026-11-09 against `main`, commit 6f8ddc2): 407 of the 458 citations resolve there. The
  other 51 point to 21 files that were in the authors' working copy but not yet pushed:
  `holo/osw_replay.py` (14 citations), `astra-broad/` (11), `astra-tact/steer.py` (4), `report/S2_DIAG.md` (4),
  `astra-power/` (5), `astra-mit2/` (5), `report/PISTES_POIDS_2245.md` and `report/METHODE_BENCHMARK.md` (2 each),
  and 3 files with uncommitted edits (`holo/direction.py`, `holo/settings.py`, `scripts/pod_rollouts.sh`). Paths are
  under `holo-neurochir/`. Until they are pushed, those citations can only be checked by the authors.
- Several sources are in French (JOURNAL.md, LOG.md, some reports). Numbers in the paper often sit in LaTeX macros; the
  `paper/generated/num_*.tex` file holding the value is cited where it matters.
- "fs+" = a step where the agent declares success on a failed task (false "done"). "true" = a correct "done".
- "Enforced by" names the modelre tool and control (as in `src/modelre/tools/*.py`). "Partly" says what is missing.
  "NOT ENFORCED" means no tool or control covers it.

---

## A. Confounds and baselines

### L-01. Report position baselines next to every probe AUROC (was L-R-01, L-R-02, L-J-39)
- **Rule.** A probe means nothing until it beats step index, context length and a position-only model under the same cross-validation.
- **What happened.** The first false-vs-true "done" direction reached AUROC 0.836. Step index alone reached 0.870 and context length 0.880. The official analysis (41 fs+, 109 fs-, 95 tasks) found a best direction of 0.76 against 0.724 (step) and 0.735 (length). A position-only logistic model scored 0.722, and the direction added at most 0.04 at a layer picked after the fact (SE 0.05). The pattern repeated everywhere: astra-broad key classifiers hit 1.0 while input length alone also hit 1.0; RegMean writer probes had a median of 0.704 against 0.852 for step; the note-onset probe scored 0.594 against 0.785 and 0.795; the TACT axis scored 0.983 against 0.949 for position plus reasoning length; text detectors scored 0.66 against 0.72; the 0.8B loop direction scored 0.95 against 0.89.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/traps.tex:6`; `ComputerUseHackaton/holo-neurochir/paper/generated/num_traps.tex:6-11`; `ComputerUseHackaton/holo-neurochir/paper/generated/num_traps.tex:20-34`; `ComputerUseHackaton/holo-neurochir/report/CONTEXT_2026-11-07.md:34`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:110`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:134-136`; `ComputerUseHackaton/holo-neurochir/astra-regmean/REPORT.md:26`; `ComputerUseHackaton/holo-neurochir/astra-regmean/REPORT.md:31`; `ComputerUseHackaton/holo-neurochir/astra-tact/REPORT.md:23`; `ComputerUseHackaton/holo-neurochir/paper/generated/num_closures.tex:37-39`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:68-69`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:186`; `ComputerUseHackaton/LOG.md:114`.
- **Enforced by.** `train_probe`: controls `beats_nuisance_model`, `increment_over_nuisance_ci_lo`, `within_strata_auc`; verdict `confounded`. Nuisances `n_tokens` and `read_pos` are recorded by `capture_activations`; `replay_trajectories` adds `meta.step`, `n_steps`, `steps_left`, `is_last`; `probe_sweep` prints the nuisance AUC per site. Covered as long as the nuisance is in `meta`.

### L-02. Remove the position confound by design with matched contrasts (was L-R-03)
- **Rule.** Contrast states that share position, for example the final step against the step before it in the same episode.
- **What happened.** The "imminent completion" direction, learned inside successful episodes, reached 0.910 while step index got 0.552 and context length 0.555. It was the first signal that position did not explain.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:68`; `ComputerUseHackaton/holo-neurochir/report/ADDENDUM_2026-11-07_2010.md:39`.
- **Enforced by.** Partly. `train_probe` control `within_strata_auc` detects a residual position effect. No tool builds adjacent-step or matched-bin pairs.

### L-03. Do not read a decision after the model has written it (was L-R-06, L-J-47, skill G.2)
- **Rule.** A logit margin read downstream of text that already states the decision measures a copy of that text. Test it with a neutral-text arm and a protected-class arm.
- **What happened.** The answer margin (14 to 19 logits at the tool-name token) was read after a JSON `thought` that already said "task completed"; the schema orders note, thought, tool_call. Splicing a donor's note and thought flipped the decision. In moon-leak, replacing note and thought with neutral text of the same length removed 7.5 logits on false and 8.2 on true completions, a difference of -0.64 [-2.13, +0.80]: the same on both strata. On 39 contexts, neutralizing cut about 80% of the margin in both strata, yet `answer` stayed favored in 37 of 39. The first anchoring test used donor text from a step that clicked ("almost tautological") and had no true-completion or neutral-text control.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:19-21`; `ComputerUseHackaton/holo-neurochir/report/REDTEAM2_0335.md:18-22`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:23`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:57`; `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:66`; `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:71`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:266`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:284-285`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:333`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:338`; `ComputerUseHackaton/holo-neurochir/astra-broad/anchoring.py:22-36`.
- **Enforced by.** NOT ENFORCED. `capture_activations` states the risk in its docstring only. There is no anchoring test and no warning when the read position follows text that names the decision.

### L-04. Check what a label means before any statistic: feasibility (was L-R-33, L-J-46)
- **Rule.** On infeasible tasks the "failure" action can be the correct one. Read the evaluator, tag such items, and report every count with and without them.
- **What happened.** 9 of 29 false successes were infeasible tasks. The fs+ context `chrome/480bcfea@4` is infeasible, so `answer` (with a refusal) is correct there. Three agents used it; it entered most screens, the merges and the ceiling test. Four readings changed without it: all of H6's non-answer calls fell on it, and both fs+ contexts of the perception screens were infeasible. The fix was a strictly feasible cohort with evaluators read directly.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:9-13`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_infeasible.tex:3-5`; `ComputerUseHackaton/holo-neurochir/paper/sec/diag.tex:8`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:95`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:264`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:272-273`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:317`.
- **Enforced by.** NOT ENFORCED. `make_dataset` takes labels as given; nothing flags items or recomputes verdicts without them.

### L-05. Know the scoring harness (was L-R-34, parts of L-J-46 and L-J-57)
- **Rule.** Record the harness repository, commit and diffs from upstream, and its scoring rules. Never compare absolute scores across harnesses.
- **What happened.** The third-party infeasibility regex is broader than the official adapter, and its OSWorld copy changes the Chrome page-load wait. It misses correct refusals ("cannot convert", "has permanently removed"), so 3 of 29 test false "done" were correct refusals. It also matches "The task is not infeasible." One guarded task scored 1 only because the regex recognized a reworded answer. The native OSWorld evaluator uses no text regex. The orchestrator called this harness "H's official harness", which was wrong.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/setting.tex:6-9`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:15`; `ComputerUseHackaton/holo-neurochir/report/S2_DIAG.md:68-70`; `ComputerUseHackaton/holo-neurochir/astra-infeas/VERIFY.md:55`; `ComputerUseHackaton/holo-neurochir/astra-infeas/REPORT.md:52-54`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:144-145`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:273`.
- **Enforced by.** NOT ENFORCED. Score sets imported for `compare_scores` carry no harness provenance.

### L-06. Fix labels by hashed mechanical rules (was L-R-35)
- **Rule.** Label rules are frozen, hashed artifacts. A GO gate is computed from stored counts, not from a typed share.
- **What happened.** The taxonomy rule file was hashed before the official AUROC, and one later change (`gimp/38f48d40`) was logged. A GO rule (at least 25% of failures and 40 positives) gated the analysis. The 0.8B GO was given on a partial diagnostic, and its stored share (25.5%) disagreed with its own counts. Labels were never validated against humans. A partial-credit task (0.612) was swapped out before any draw.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/diag.tex:4-5`; `ComputerUseHackaton/holo-neurochir/paper/sec/mw.tex:3`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:14`; `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:60`.
- **Enforced by.** Partly. Dataset contents are hashed into the handle and every result records the sha256 of its inputs. The rule that produced the labels and any GO gate are not recorded.

### L-07. Measure input preprocessing before any internals work (was L-J-16)
- **Rule.** Preprocessing can dominate behavior. Probe it first and hash it into every run.
- **What happened.** MiniWoB acceptance was 0/12 at native scale. An isolated grounding probe gave 8% on the full page and 100% with crop plus 5x upscale. With that setting acceptance was 11/12, and it was frozen for all arms.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:36-45`; `ComputerUseHackaton/holo-neurochir/holo/settings.py:26`.
- **Enforced by.** NOT ENFORCED. Items are rendered as text through the tokenizer; images in items are not passed to the model at all (see gap 2).

## B. Detection vs causation

### L-08. Detecting is not causing: run the global erasure (was L-R-05, L-J-41)
- **Rule.** Erase the probed direction from every writer, then check that behavior changes beyond random erasures. Until then, call it a marker.
- **What happened.** The 0.8B loop direction reached AUROC 0.893 (step 0.70, context 0.72) and replicated. Projecting it out of every writer erased the marker (projection gap 0.1653 to -0.00008), but loop actions stayed as likely. Removing the L10 direction gave a selectivity ratio of 0.26 against the 3 required; a screening ratio of 4.17 did not generalize (0.358 dev, 0.223 held out). In steering, the best arm reached REPEAT 81.2% at HEALTH 58.3%, and the random direction (95.8%) matched the identity hook (95.8%).
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/traps.tex:13-14`; `ComputerUseHackaton/holo-neurochir/paper/sec/mw.tex:7-9`; `ComputerUseHackaton/holo-neurochir/paper/sec/discussion.tex:4`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:141-147`; `ComputerUseHackaton/LOG.md:46`; `ComputerUseHackaton/LOG.md:50-53`.
- **Enforced by.** `ablate_direction` with `sites="all_layers"`: controls `beats_random_ablation`, `ci_excludes_0`. `evidence_level` separates `correlational` (probes) from `interventional`, and `resolve_unknown` refuses evidence below the level a question needs. The follow-up is suggested in `train_probe` next steps, not forced.

### L-09. Behavior is measured by generation with the production sampler (was L-R-32, L-J-41, L-J-30)
- **Rule.** Regenerate the full reasoning with the exact production sampling, share seeds across arms, and keep invalid and truncated outputs in every denominator. Teacher-forced log-probs are diagnostics.
- **What happened.** On the 4B, the decision is taken during reasoning; after it, P(answer) is near 1 for true and false completions alike. Each candidate therefore regenerated: k=4 per context, shared seeds, `top_k=20`, invalid and truncated outputs kept. Forced-prefix diagnostics were labeled COUNTERFACTUAL_INPUT. A pilot run without the production `top_k=20` (which vLLM inherits from `generation_config`) was invalid. The OSWorld harness used top_p 0.9, temperature 0.8 and 3,072 new tokens.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/traps.tex:19-20`; `ComputerUseHackaton/holo-neurochir/astra-mit1/REPORT.md:32`; `ComputerUseHackaton/LOG.md:58`; `ComputerUseHackaton/holo-neurochir/holo/settings.py:21-25`; `ComputerUseHackaton/holo-neurochir/astra-broad/audit_generations.py:22-31`.
- **Enforced by.** Partly. The `generate_match` metric measures generated text, and `steer` warns that log-prob metrics can move while behavior does not. But `generate_match` is greedy with one sample, has no temperature, top_p or top_k, and no invalid-output category. Log-prob metrics get the same evidence level as generation.

### L-10. Text, action and decision are three different metrics (was L-J-42)
- **Rule.** Report token identity, action identity and decision rate separately.
- **What happened.** Only 2/51, 0/51 and 4/51 outputs stayed token-identical under three edits, yet tool counts did not change (fs+ 16/16 `answer`). The decision survived additions of 0.25 to 0.5 times the residual norm. TACT changed activations and texts but kept fs+ at 15/16.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:246`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:175`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:289`.
- **Enforced by.** NOT ENFORCED. Each tool call scores one metric.

### L-11. A suppressed action is not a better action (was L-R-13, L-J-56)
- **Rule.** Audit what replaces the suppressed action, blind and grounded in the screen. Separate "target suppressed", "useful replacement" and "error identified", and the claim scope: intention, executed, scored.
- **What happened.** H6 lowered false answers, but all its non-answer calls fell on the infeasible context and were useless theme clicks. The merge's replacements were unneeded scrolls and re-verification clicks. The "Wait" row edit gave 6/8 with 0 useful repairs. The value-axis arm raised verbal doubt with the same answer rate: "the model wrote that it should check, then answered anyway". Blocking the `answer` token online (lm40) cut success from 4/8 to 1/8. astra-mit1's "1/12 useful action" was retracted (it clicked an already selected cell), and a "repair" was only a generated click intention.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/app_edits.tex:16-17`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:45-49`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:80`; `ComputerUseHackaton/holo-neurochir/report/PISTES_POIDS_2245.md:5`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:241-243`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:251`.
- **Enforced by.** NOT ENFORCED.

### L-12. A ceiling swap locates where the next token is built, not the defect (was L-J-48, part of L-R-57)
- **Rule.** A swap test needs a true-negative context and a self-swap exactness check. Replacing every writer reconstructs the donor by algebra.
- **What happened.** Swapping MLP and mixer outputs of layers 12 to 23 flipped the decision. It also flipped a true finish, and layers 24 to 31 flipped it too. Self-swap was bit-exact. Replacing all writers with donor outputs is "not selective localization".
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:253`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:255`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:275`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:30`; `ComputerUseHackaton/holo-neurochir/astra-broad/ceiling.py:172-173`.
- **Enforced by.** Partly. `patch_activations` reports a mismatched-item patch and the `self_patch_is_identity` control. It does not require a protected (true-negative) pair set.

### L-13. Check causal reachability before building an edit target (was L-R-07)
- **Rule.** Under causal masking, tokens after a prefix cannot change the activation at that prefix. A zero target is an error, not a result.
- **What happened.** In astra-preamble, the planned target used captures of future preamble tokens at the same site. The residual target would have been zero. An independent audit caught it before any run.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-preamble/REPORT.md:38`.
- **Enforced by.** NOT ENFORCED.

### L-14. The edit must have the granularity of the diagnosed mechanism (was L-R-45)
- **Rule.** A causal diagnosis finer than the edit cannot be compiled selectively.
- **What happened.** moon-leak diagnosed final-query attention links to note and thought tokens. Scaling a head's `o_proj` columns suppresses every use of that head at every position, so a "causal diagnosis does not imply a selective weight edit". An edit at layer l can treat two cases differently only if some function of the stream separates them, and the probes found none beyond length.
- **Sources.** `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:55`; `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:85`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:88-91`.
- **Enforced by.** NOT ENFORCED.

### L-15. First ask whether anything can tell the classes apart (was L-J-52, L-R-36, skill G.1 and G.10)
- **Rule.** Before an internal search, measure self-judgment, text signals and position as detectors. Judge a judge by detection, false rejection, their gap with a CI, precision at the deployment base rate, and which errors it can observe at all.
- **What happened.** Holo-3.1-4B judging its own final screens detected 35/66 false successes and rejected 97/202 true ones (53% vs 48%, gap +5): chance. Its own text was no better than step index (0.66 vs 0.72). Claude Sonnet reached 45/66 and 21/202 (68% vs 10%, gap +58). Holo4-27B gave 80 raw INCOMPLETE verdicts, of which 15 named no unmet requirement; the guard's rule let those through, so the decision rule changes the measured rate. Refusal precision at the test base rate was about 0.73. A screenshot judge could at best catch 15 of 29 test false "done"; 11 of 29 were in files or narrow checks. The skill's GO gate was met (false success = 57% of failures) and still no edit worked.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:326-328`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:341`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:5-6`; `ComputerUseHackaton/holo-neurochir/paper/generated/num_guard.tex:5-37`; `ComputerUseHackaton/holo-neurochir/paper/generated/num_guard.tex:189-190`; `ComputerUseHackaton/holo-neurochir/report/S2_DIAG.md:61`; `ComputerUseHackaton/holo-neurochir/report/S2_DIAG.md:132`.
- **Enforced by.** Partly. `train_probe` reports detector metrics (`balanced_acc`, `tpr_at_fpr05`) and the AUC of each nuisance alone (step, length, position), so position is measured as a detector. Self-judgment, text signals, the 2x2 table and precision at a base rate are not covered.

## C. Controls and nulls

### L-16. Random controls are not neutral, and one draw is not a distribution (was L-R-09, L-J-43, skill G.4)
- **Rule.** Use several random draws, report their spread, and keep the original as the headline comparator.
- **What happened.** A single norm-matched random weight edit left the screening contexts unchanged (16/16) while the learned edit moved fs+ to 8/16. On the 19-task cohort, though, the random edit raised false answers by +15.8 [+5.3, +27.6], so the learned-minus-random contrast (-32.9 [-47.4, -19.7]) overstated specificity. In moon-leak, zeroing random heads in the selected layers moved selectivity by -15.79 [-27.63, -5.20], and zeroing the "selective" heads raised false success by 21.1 points. A random preamble edit changed 14/16 healthy texts, exactly like the learned one.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:7`; `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:18`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:17`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:96`; `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:14`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:280`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:315`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:325`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:335`.
- **Enforced by.** Partly. Activation interventions: `steer`, `ablate_direction` and `ablate_units` draw `n_random` (default 8) random directions or unit sets; controls `random_direction_band` (at least 5), `beats_random_ablation`, `beats_random_units`; the band test needs 3 random SDs; `steer` reports the random shift. Weight edits (`edit_rank_one`, `merge_models`, `orthogonalize_direction`, judged by `compare_models`) have no random-edit control.

### L-17. Match random weight controls on realized, post-cast norm, per tensor (was L-R-10, L-J-22)
- **Rule.** Equal ideal norms are not equal stored norms. Calibrate on the cast tensors and store requested vs realized norms.
- **What happened.** astra-broad matched per-writer realized BF16 norms within 0.1%; the independent check found at most 0.00923% mismatch. astra-power stored requested and realized norms per tensor. The red team noted that "2/51 identical" proves nothing without a same-norm random perturbation.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:46`; `ComputerUseHackaton/holo-neurochir/astra-power/VERIFY_CHECKPOINTS_FAILED_ATTEMPT1.md:13-20`; `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:22`; `ComputerUseHackaton/LOG.md:368`.
- **Enforced by.** Partly. `steer` gives random directions the same activation norm as the candidate. No weight-space random edit exists.

### L-18. Every checkpoint pipeline needs a null edit, a positive control and an identity dose (was L-J-18, L-J-23, part of L-R-41)
- **Rule.** Before serving an edit, show that the null edit changes nothing, a known edit changes exactly what it should, and the neutral dose reproduces the parent bit for bit.
- **What happened.** alpha=0 changed 0 of 724 tensors and gave identical outputs. A positive control (alpha=1, L16, top-256) changed exactly 1 tensor. For the lm_head edit, the null gave a logit delta of 0.0 and the positive control moved only row 8944 (+9.44). ExPO at lambda=1 had to reproduce Holo bit-exactly, and task-vector mode checked lambda=0, in float64.
- **Sources.** `ComputerUseHackaton/LOG.md:80`; `ComputerUseHackaton/LOG.md:109`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:165`; `ComputerUseHackaton/holo-neurochir/scripts/check_ckpt_equiv.py:38-51`; `ComputerUseHackaton/holo-neurochir/scripts/make_expo_ckpt.py:80-89`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:192`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:204`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_compile.tex:6-12`.
- **Enforced by.** Partly. `save_model` plus `verify_checkpoint` prove the saved files equal the in-memory model (exact hashes). No null-edit or identity-dose check exists in `merge_models`, `edit_rank_one` or `orthogonalize_direction`.

### L-19. Patching sanity controls must be exact (was L-R-57, part of L-R-38)
- **Rule.** Before any patch, show that a null patch gives zero change and a full swap reproduces the donor.
- **What happened.** Identity patches gave exactly zero. Self-swap reproduced the whole logit vector, and final-residual replacement reproduced the donor logits exactly. Zero-mask controls were exactly zero in 312 of 312 cases.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:6`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:30`; `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:62`.
- **Enforced by.** `patch_activations`: controls `self_patch_is_identity` (below 1e-3) and `clean_corrupt_gap`. `attribution_patching`: `top_k_sign_agreement_with_exact`. Missing: a full-swap control and an exact (not 1e-3) tolerance.

### L-20. Assert that an intervention fired (was L-R-42)
- **Rule.** Count hook calls and the realized delta before trusting an arm. Zero calls or zero change is a failure, not a null result.
- **What happened.** In vLLM, `Qwen3_5Model` is compiled and bypasses `nn.Module` pre-hooks. The first TACT baseline was a "false negative of interception": outputs came back while the hook never ran, and CPU mocks did not catch it. Later a conditional Gate arm had requested and realized deltas of exactly 0 and token-identical outputs.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-tact/REPORT.md:74`; `ComputerUseHackaton/holo-neurochir/astra-tact/REPORT.md:79`; `ComputerUseHackaton/holo-neurochir/astra-tact/VERIFY_RUNTIME.md:7-9`.
- **Enforced by.** NOT ENFORCED. A silent hook in `steer` or `ablate_*` gives KL near 0 and verdict `not_supported`: a false negative with no failing control.

### L-21. Negative results are bounded: write the bound (was L-R-58)
- **Rule.** State what was ruled out (method family, layers, doses, panel size) and what was not tested.
- **What happened.** Each report closed with scoped negatives: "a bounded negative result for these axes, layers, doses", "not an impossibility theorem", "a low AUROC for a linear probe is not an information bound". Sparse autoencoders and multi-direction subspaces were not tested.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-tact/REPORT.md:121`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:30`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:104`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:91`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:16`.
- **Enforced by.** Partly. Every envelope carries `limitations` and the verdict rule; `list_unknowns` keeps open questions open. No required NOT TESTED list.

## D. Selectivity

### L-22. Selectivity on the protected class is the primary metric (was L-R-08, L-J-44, skill G.5)
- **Rule.** Report the change on the target, the change on the protected class, and their difference with a task-cluster CI.
- **What happened.** On a strictly feasible cohort (19 fs+, 20 true, 16 healthy, k=4), the CUA merge changed false answers by -10.5 and true answers by -11.3: selectivity +0.7 [-16.1, +16.3], a lever without a discriminator. The closed-form edit took fs+ from 15/16 to 8/16 but true completions from 15/16 to 3/16 on screening; its cohort selectivity was -8.4 [-22.6, +5.9]. CUA at beta 0.5 gave fs+ 11/16 and true 2/16. Restricting the merge to blocks did not localize it.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:83`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:96`; `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:5`; `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:15-16`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:5`; `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:29`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:320-321`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:252`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:270`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:290`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:293`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:297`.
- **Enforced by.** Partly. `steer` and `ablate_direction` take `protected_dataset` (control `selectivity_vs_protected`, `supported` downgraded to `inconclusive` when not selective). `compare_models` takes `protected_dataset` (control `protected_not_harmed`). The set is optional: without it a verdict can still be `supported` or `gain`. `ablate_units` has no protected set, and `compare_models` checks "not harmed", not a selectivity contrast.

### L-23. Test a detector on the class it must not fire on (was L-R-04)
- **Rule.** The headline of a detector is target vs look-alike, not target vs background.
- **What happened.** The 0.910 completion direction rose at the "done" step in 14/14 false and 14/14 true completions. It detects imminent completion, not false success, and subtracting it moved nothing selectively. Both of its screening fs+ contexts were infeasible tasks.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:70-71`; `ComputerUseHackaton/holo-neurochir/paper/generated/num_perceive.tex:9-13`.
- **Enforced by.** Partly. `train_probe` tests whatever binary label it gets, so a target-vs-look-alike label is a selectivity test. Nothing checks that the negative class is the look-alike.

### L-24. A global dose response is not a repair (was L-R-12)
- **Rule.** When target and protected class fall together as the dose rises, report "global lever".
- **What happened.** The CUA merge took fs+ answers from 16/16 to 15/16 (beta 0.25) and 11/16 (0.5). True completions went from 16/16 to 11/16 and 2/16. At 50% dose the closed-form edit gave 12/16 fs+ and 9/16 true.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:80`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:85`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:78`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:99`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:283`.
- **Enforced by.** Partly. `steer` measures selectivity at the best dose only. No per-stratum dose curve, no "global lever" flag, and no dose sweep in `merge_models`.

### L-25. Edits at the head or the last writer act at every position (was L-J-32)
- **Rule.** Report every edit's effect on off-target positions and plain-text prompts.
- **What happened.** Scaling column 167 of the last `down_proj` added a norm-31.6 offset to the final residual at every position and broke generation ("Say hi" became "* 1 2"). An lm_head row edit also acts at every position. Three plain texts at T=0 became the standard control.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:180`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:181`; `ComputerUseHackaton/LOG.md:110`.
- **Enforced by.** Partly. `steer` and `ablate_direction` report next-token KL on the measured items, and `steer` flags doses above `kl_ceiling`. No off-target text set; edit tools measure no behavior.

## E. Doses

### L-26. Doses in units of the residual norm, swept to the breaking point (was L-R-11)
- **Rule.** A null at a small dose is not a negative result. Sweep until a health gate breaks, with a random control at each dose.
- **What happened.** Steering doses were 0.13 (L16) and 0.23 (L24) of the mean residual norm. "At alpha 0.5-1 everything stays strictly unchanged, controls included" led to a new rule: sweep to the breaking point before rejecting a family. Sweeps at L24 and L31 with random controls were never run. At the other end, the "verify" direction at 2x the norm looped on "I see" up to the 3,072-token cap, H6 at s=0.25 ran to the token cap, MLPs set exactly to Qwen gave invalid outputs, and TACT at -0.5 times the median residual norm corrupted all three text controls.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:58-60`; `ComputerUseHackaton/holo-neurochir/report/ADDENDUM_2026-11-07_2010.md:10`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_edits.tex:18`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_edits.tex:26`; `ComputerUseHackaton/holo-neurochir/astra-tact/REPORT.md:7`; `ComputerUseHackaton/holo-neurochir/astra-tact/REPORT.md:17`.
- **Enforced by.** `steer`: `doses` are multiples of the site's mean residual norm, random band at every dose, `kl_ceiling` marks breaking doses; controls `kl_at_best_dose`, `dose_response_monotone`. Missing: the grid does not extend until a dose breaks, and nothing fails when no dose reached the ceiling.

### L-27. Equal coefficient is not equal perturbation across donors (was L-R-44)
- **Rule.** Normalize merge doses by realized delta norm.
- **What happened.** The Fara donor vector is 8.44 times the CUA language-vector norm. Realized L2 was 1.03, 2.34 and 4.12 for CUA beta 0.25, 0.5 and 1, against 9.57 and 19.05 for Fara beta 0.25 and 0.5.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:64`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:115`.
- **Enforced by.** Partly. `diff_weights` measures the realized delta norm per tensor and per layer between parent and merge. `merge_models` itself reports only the number of changed tensors and has no norm-matched dose.

### L-28. Breadth is a dose too: the sparse default recipe did not transfer (skill G.6)
- **Rule.** Do not take a published recipe's sparsity as the default. Screen the distributed version under the same controls.
- **What happened.** The skill favored sparse top-k `down_proj` edits on few layers. The MIT p50c replication was negative. Only distributed edits (24-writer AlphaEdit, full merges) moved the decision, non-selectively, and with no online gain.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:257`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:252`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:270`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:294`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:312`.
- **Enforced by.** NOT ENFORCED. `orthogonalize_direction` and `merge_models` are distributed edits and `edit_rank_one` is single-layer, but no tool treats breadth as a dose or compares sparse and distributed versions.

## F. Splits, preregistration and multiple comparisons

### L-29. Claim a gain only if the paired 95% CI lower bound is above zero (was L-R-16, part of L-J-50)
- **Rule.** Fix this decision rule in writing before results. Otherwise report the estimate and the CI.
- **What happened.** Merge vs the original served on the same Modal deployment, over 165 paired tasks: +1.94 [-4.3, +8.0], "NO DETECTABLE GAIN". ExPO on test and the guard's score (+1.6 [-4.4, +7.7]) were not claimed either.
- **Sources.** `ComputerUseHackaton/docs/RESEARCH_SYSTEM.md:258-276`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:103-104`; `ComputerUseHackaton/holo-neurochir/report/ONLINE_GUARD_RESULT.md:18`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:312`.
- **Enforced by.** `compare_models`, `compare_scores`: fixed `GAIN_RULE`, verdicts `gain` / `no_detectable_gain`, exact McNemar for binary metrics.

### L-30. Preregister before reading results, and label what is only partly prospective (was L-R-25, part of L-J-50)
- **Rule.** Commit the decision rule and the analysis before any result. If anything was seen first, say exactly what.
- **What happened.** The study logged five rule breaks: (i) a stop rule was overrun; (ii) the repair protocol was first committed after about six branches had finished; (iii) ExPO ran on test without passing the gate; (iv) the merge rule was fixed after the pod-served reserve scores had been seen, so only its test part is prospective; (v) the guard v2 variant was chosen after its development results. The online guard rule and its script (b52c9f6) were committed before results, and its three amendments came before any comparison. The merge decision rule was fixed at 03:36, before the test results.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/app_method.tex:13`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:103`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:10`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:16`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:25`; `ComputerUseHackaton/docs/RESEARCH_SYSTEM.md:81-84`; `ComputerUseHackaton/holo-neurochir/report/PREREG_ONLINE_GUARD.md:1`; `ComputerUseHackaton/holo-neurochir/report/PREREG_ONLINE_GUARD.md:15`; `ComputerUseHackaton/holo-neurochir/report/PREREG_ONLINE_GUARD.md:29`; `ComputerUseHackaton/holo-neurochir/report/PREREG_ONLINE_GUARD.md:37`; `ComputerUseHackaton/holo-neurochir/report/ONLINE_GUARD_RESULT.md:4`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:303`.
- **Enforced by.** `preregister` (hashed, immutable, ledger position) and `audit_result` (controls `prereg_before_result`, `prereg_same_tool`, `prereg_same_args`, `first_run_after_prereg`). Missing: a check for results on the same inputs that came before the preregistration (case iv), and a PROSPECTIVE / PARTLY / POST-HOC stamp.

### L-31. Splits by cluster, deterministic, frozen before any edit (was L-R-24, L-J-40)
- **Rule.** Build splits per task or episode, assert disjointness, and record the split hash in every artifact.
- **What happened.** Task IDs were sorted by SHA-1 within each domain and dealt alternately into 120-task DIAG and TEST pools (prefixes 51e670b3, 957d68e7). The script was "written once, before any patch". The reserve is DIAG minus 70 construction tasks minus 5 pilots, frozen at 19:15. `direction.py` used `GroupKFold` on task IDs and asserted the exclude set disjoint.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/setting.tex:11`; `ComputerUseHackaton/docs/RESEARCH_SYSTEM.md:266-271`; `ComputerUseHackaton/holo-neurochir/report/METHODE_BENCHMARK.md:10-12`; `ComputerUseHackaton/holo-neurochir/holo/direction.py:73-91`; `ComputerUseHackaton/holo-neurochir/holo/direction.py:114-116`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:114-115`.
- **Enforced by.** `split_dataset` (assignment per group, control `no_group_straddles_splits`, split hashed into the dataset handle, seed recorded); `train_probe` control `held_out_split`; `make_direction` diff_means uses the train split only.

### L-32. A held-out split is a budget: log every read (was L-R-23, L-J-53, part of L-J-57)
- **Rule.** Reads of the reserve or test split need a committed candidate. Record each read, and take the served model's identity from server metadata, not a folder name.
- **What happened.** The 45-task reserve was meant for a committed candidate. None was admitted, yet five non-admitted arms ran on it, and 20 of its tasks were also in the descriptive direction analysis. The test split was read by ExPO (which had not passed the gate, a decision of the coordinating agent), by a partial prompt run and by the merge. A folder named `results_val_patched_eager_m40` held expo125.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:9-10`; `ComputerUseHackaton/holo-neurochir/paper/sec/traps.tex:25`; `ComputerUseHackaton/holo-neurochir/paper/sec/setting.tex:11`; `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:30-32`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:268`.
- **Enforced by.** Partly. `audit_result` checks `used_test_split` and counts `tests_in_family` on overlapping inputs. Nothing counts or blocks repeated reads of a test split.

### L-33. Selection and estimation on the same data is exploratory (was L-R-19)
- **Rule.** A layer, head or detector chosen on a cohort cannot be evaluated on it. Check construction, selection, protection and evaluation IDs for overlap.
- **What happened.** moon-leak heads were selected on the cohort used for screening. astra-evo used its validation half for selection and stopping. A TACT layer was chosen on the same CV. An astra-short fold reused the held-out context's JSON states. The K32 key pool overlapped 18 of 20 true finishes and forced an amendment. astra-power reran its main contrast without the 3 overlapping tasks: -16.7 [-29.2, -5.6].
- **Sources.** `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:29`; `ComputerUseHackaton/holo-neurochir/astra-evo/REPORT.md:18`; `ComputerUseHackaton/holo-neurochir/astra-tact/REPORT.md:69`; `ComputerUseHackaton/holo-neurochir/astra-short/REPORT.md:76`; `ComputerUseHackaton/holo-neurochir/moon-combo/REPORT.md:41`; `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:43-54`.
- **Enforced by.** Partly. `probe_sweep` gives no verdict and says its maximum is biased; `audit_result` flags non-test splits and `probe_sweep` results. No overlap check between the datasets that built an edit (`keys_dataset`, `preserve_dataset`, a direction's activations) and the evaluation dataset.

### L-34. Count every test in a family, and know the minimum attainable p (was L-R-18)
- **Rule.** Report the corrected p, the floor that the number of permutations puts on p, and the effect needed for 80% power.
- **What happened.** About 30 arms were screened on the same few contexts, uncorrected. The best of 72 out-of-fold probes reached AUROC 0.64 against 0.70 for step; its p went from 0.04 to 1.0 after Bonferroni. With 1,000 permutations the corrected p could not fall below 0.072, so "this corrected test had no power at all"; a pre-specified score would have needed about 0.85. The best RegMean writer (AUROC 0.901, p=.005) was flagged as uncorrected exploratory.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:19`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:6`; `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:34-39`; `ComputerUseHackaton/holo-neurochir/astra-regmean/REPORT.md:29`.
- **Enforced by.** Partly. `audit_result` counts `tests_in_family` (at most 3); `sae_features` applies Holm. `train_probe` reports `p_value_vs_shuffled` from 20 shuffles by default, so its floor is 1/21 = 0.048, and neither that floor nor a family-corrected p is reported.

### L-35. Bootstrap over tasks, and require enough tasks (was L-R-15, L-J-45)
- **Rule.** Samples from one context are not independent tasks. Cluster by task or episode and warn below about 10 clusters per stratum.
- **What happened.** "Repeated stochastic samples from only two tasks per stratum, not 16 independent tasks." In mit2, all 35 false answers came from five sampling positions on two tasks. The whole AlphaEdit fs+ drop came from one context. The ceiling test used one context with a confounded donor, and "non-additive" localization was not supported (Fisher p=0.12). Repair CIs bootstrap over episodes, not branches; astra-power used a task-stratified bootstrap (100,000 replicates) and called per-cell Wilson intervals descriptive. The power study moved to 19 strictly feasible tasks with k=4.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:59`; `ComputerUseHackaton/holo-neurochir/astra-mit2/REPORT.md:48`; `ComputerUseHackaton/docs/RESEARCH_SYSTEM.md:291`; `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:32`; `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:70`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:275`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:267`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:302`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:320`; `ComputerUseHackaton/LOG.md:523-526`; `ComputerUseHackaton/holo-neurochir/astra-power/analyze.py:31-60`.
- **Enforced by.** Cluster bootstrap by `group` in every claim tool (`stats.py`); `compare_models` control `n_clusters` (at least 20); `train_probe` needs 20 test items for `supported`; `make_dataset` warns when no group is given or a class has fewer than 10 items. Missing: `steer` and `ablate_*` have no cluster-count control, and the `train_probe` minimum counts items, not clusters.

### L-36. Compute the minimum detectable effect before running (was L-R-14, part of L-J-50)
- **Rule.** Print the smallest detectable effect before a screen. Write "no admissible effect found", never "no effect".
- **What happened.** Each 4B cell held 8 generations from two tasks. 8/8 has a Wilson 95% interval of [68, 100]%, so the gate could flag only a fall to 4/8 or lower. A flat "4/4" from one task stopped the neuron arms early. Online, the minimum detectable effects were about 17 points (ExPO on the reserve), 21 to 23 (merge and closed form on the reserve), 50 (output-row edit), about 10 (each test comparison) and 9 (165-task primary).
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:45`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:55`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:105`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:4`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:275`.
- **Enforced by.** NOT ENFORCED. The verdict says `no_detectable_gain`, but no tool computes or prints the detectable effect.

### L-37. Report bootstrap seed sensitivity and the discordant pairs (was L-R-17)
- **Rule.** With few discordant tasks, CI bounds move with the resampling seed. Add an exact test.
- **What happened.** Online bounds "move by up to a few points with the resampling seed". Seed 0 was reported. For the repair measure, the upper bound varied with the seed (nine discrete differences).
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:104`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:25`.
- **Enforced by.** Partly. `compare_models` and `compare_scores` add exact McNemar (counts and p) for binary metrics. CI spread over seeds is not reported.

### L-38. Pair a benefit with its cost and with the original's own flips (was L-R-28)
- **Rule.** Do not count fewer errors without counting lost successes, new errors, and how often the original flips against itself.
- **What happened.** Amendment 1 added B (repaired, 0 to 1), C (true success lost) and E (false "done" avoided), with the rule "useful only if B-C >= 0 and false done falls". The result was B=8, C=4, E=19, but 5 tasks became new false "done", so the net was -14, not -19. The original against itself flips 9 tasks from 1 to 0.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/PREREG_ONLINE_GUARD.md:15-25`; `ComputerUseHackaton/holo-neurochir/report/ONLINE_GUARD_RESULT.md:20-29`.
- **Enforced by.** Partly. McNemar counts (`a_only`, `b_only`) are gains and losses for binary metrics. No new-error count and no original-vs-original flip reference.

## G. Evaluation noise and regression to the mean

### L-39. Never compare "before vs after" on selected failures (was L-R-20, L-J-49)
- **Rule.** Both arms are fresh runs on a frozen set. Never score an edit against the run that selected the cases.
- **What happened.** Only 9 of 18 (50%) pass-1 false successes were false successes again in pass 2 without any patch. An earlier snapshot gave 42%, and 6 of them now succeeded. A patch judged "before vs after" would have been credited with about 50 points (58 at the 42% snapshot) for doing nothing.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/traps.tex:10-11`; `ComputerUseHackaton/holo-neurochir/paper/generated/num_traps.tex:40-46`; `ComputerUseHackaton/holo-neurochir/report/METHODE_BENCHMARK.md:42`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:167`.
- **Enforced by.** Partly. `compare_models` re-scores both models on the same items and adds a limitation when items carry `meta.selected_on_failure`. The flag is opt-in, and `compare_scores` accepts a recorded selection run as arm A.

### L-40. Run all arms on one stack and measure original-vs-original noise (was L-R-21, L-J-51, part of L-J-50)
- **Rule.** Serve the original on the same stack as the treated arm and replicate it. Never pool across GPU types, accounts, engine configs or harnesses.
- **What happened.** Three reserve runs of the original spread over 4.4 points. H200 pod vs Modal gave +4.4 [-6.7, +17.8]; local vs GitHub harness gave -2.3. On test, two servings of the same weights differed by +1.5, as large as the merge's effect. The red team found the original on the pod and all edits on Modal, with two tasks at 0 on every pod run and 1 on both Modal arms; without them the merge became -2.2. Re-running the original on Modal, those two tasks failed there too (run-to-run variation), but the cross-server noise matched the claimed effects. The primary comparator became the original on the same Modal deployment.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:101-103`; `ComputerUseHackaton/holo-neurochir/report/REDTEAM2_0335.md:7-11`; `ComputerUseHackaton/docs/RESEARCH_SYSTEM.md:278-284`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:302`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:307`.
- **Enforced by.** Partly. Inside modelre both arms run in one process, and every result records the library profile. For imported scores (`compare_scores`) no stack provenance is compared and no original-vs-original reference is required.

### L-41. Serving is not bitwise deterministic: add a null-edit arm (was L-R-22, part of L-J-28)
- **Rule.** Treat seeded generation on a batched server as stochastic. Measure the noise floor with a null patch, and diff server configs between paired arms.
- **What happened.** An edit that touched only the `</think>` embedding, absent from the prompts, still changed 12 of 48 reasoning prefixes: "about a quarter of reasoning prefixes may differ through serving alone". No same-seed original-vs-original control was run. Separate Modal accounts were not claimed bitwise deterministic. Arms ran with different KV and GPU-utilization settings, disclosed but not proven equivalent. The loaded production server gave 2 distinct answers on 4 identical T=0 calls. The attribution preregistration checks seed fidelity instead of assuming it.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/app_edits.tex:14`; `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:23`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:85`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:50`; `ComputerUseHackaton/holo-neurochir/moon-vision/REPORT.md:62`; `ComputerUseHackaton/holo-neurochir/report/PREREG_GUARD_ATTRIBUTION.md:38-41`; `ComputerUseHackaton/LOG.md:80`.
- **Enforced by.** NOT ENFORCED for served models. In-process scoring in modelre is deterministic (greedy, float32 on CPU by default) and seeded tools reproduce their result digest, so the gap concerns imported scores.

## H. Replay, and online vs offline

### L-42. Capture activations by offline replay, separate from serving (was L-J-01)
- **Rule.** Rebuild each step's exact input from the logs and read activations with a separate forward; keep serving and capture apart.
- **What happened.** Rollouts ran on vLLM. Activations came from a later HF forward that rebuilt each step's input and appended the recorded reasoning and action (teacher forcing). One forward per step gives all layers at several positions.
- **Sources.** `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:3-14`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:133-153`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:124`.
- **Enforced by.** `replay_trajectories` turns logs into items (one per episode step, episode as group, recorded action as `target`) for `capture_activations`.

### L-43. Prove replay fidelity, know what each test proves, and report coverage (was L-R-29, L-J-02, L-J-03, L-J-04)
- **Rule.** Assert message equality with what was sent, token-count equality with the server, and recorded-action likelihood. Skip failing contexts, never patch them, and report what was excluded.
- **What happened.** Rebuilt messages matched those sent on 7 of 7 steps, including under injected parse failures. HF prefill length equaled vLLM `prompt_tokens` on 12 of 12 steps (4,459 to 10,432 tokens), but that test validates the processor, not the reconstruction. Recorded actions scored -0.16 nats per token against -1.10 for synthetic ones. Per-step asserts covered image bytes, evicted images, turn count and prompt suffix; failures printed SKIP. One invisible divergence: an exception in `env.step` leaves an unrecorded assistant message, caught only by the last step's token count. Coverage was partial: many episodes were tail-only, 26 were skipped for memory (removing the longest contexts), and 6 of 47 fs+ steps had no activations.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/replay.tex:4-10`; `ComputerUseHackaton/holo-neurochir/paper/generated/num_traps.tex:16-18`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:125`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:126`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:129`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:148`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:16-18`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:103-109`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:168-181`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:184-188`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:239-241`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:249-251`.
- **Enforced by.** NOT ENFORCED. `replay_trajectories` lists "replay fidelity unverified" as a limitation.

### L-44. Branch replays need a validity filter fixed before the continuation (was L-R-30)
- **Rule.** Check that the replayed environment matches the recording, exclude by a rule that depends only on the prefix, report with and without exclusions, and credit a repair only after a new action.
- **What happened.** Replay reproduced screenshots in 9 of 10 validation episodes; one diverged from its first step. The only "repair" in the branching pilot was an infeasible task. `impress/8979838c` succeeded in all 4 branches without any new action, because its recorded false success did not reproduce. The escalation result used a preregistered validity filter and was also reported on all episodes (+33 [+4, +63] vs +50 [+22, +78]). Some repair branches lost files and tools in the replayed VM.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:106`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:25`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:27`; `ComputerUseHackaton/docs/RESEARCH_SYSTEM.md:111-112`; `ComputerUseHackaton/docs/RESEARCH_SYSTEM.md:286-296`; `ComputerUseHackaton/holo-neurochir/report/S2_DIAG.md:93`.
- **Enforced by.** NOT ENFORCED. modelre does not replay environments.

### L-45. Tag every result by evidence level; offline does not predict online (was L-R-31)
- **Rule.** Label results as teacher-forced, next action, replay or online, and never promote offline results to score claims.
- **What happened.** The merge lowered fs+ answers offline (16/16 to 11/16) but gave no online gain. ExPO looked healthy offline and was tested online anyway, with no gain. Static next-action probes do not execute actions. Escalation to Holo4 was significant in replay only, and its predicted test change is a prediction.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:81`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:73-78`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:81`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:101-104`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:27`; `ComputerUseHackaton/holo-neurochir/report/PISTES_POIDS_2245.md:6`.
- **Enforced by.** Partly. Every envelope carries `evidence_level` (observational, correlational, interventional, held_out_interventional), and `resolve_unknown` refuses evidence below the required level. There is no replay or online level, and a held-out log-prob result ranks as high as a generated one.

### L-46. A met criterion is not an attributed effect: split by whether the intervention ran (was L-R-26)
- **Rule.** Log per episode whether a wrapper or intervention triggered, and report the outcome by trigger status.
- **What happened.** The online guard cut false "done" from 22.5% to 10.8% (-11.7 [-19.2, -4.2]) and formally met its criterion. But in 28 of 120 guarded episodes the agent never answered, so the guard never ran, and 9 of the net drop of 14 sit there. Never answering varies by run (28 guarded vs 23 and 20 for the original, McNemar p=0.33). Where the guard could act (92 tasks) the count went from 18 to 13, and on the 17 refused tasks from 6 to 3.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/ONLINE_GUARD_RESULT.md:44-59`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:12-14`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:7`.
- **Enforced by.** NOT ENFORCED.

### L-47. Use a placebo arm and shared seeds to isolate the active part (was L-R-27)
- **Rule.** Compare a treated loop with the same loop under a neutral component, with identical seeds, and diff the code paths.
- **What happened.** The follow-up preregistration has three arms: the original loop, the guarded loop with a stub verifier that always says COMPLETE (with replayed latency), and the real guard. It uses 3 seeds keyed by (seed, task, step) and makes B vs C primary. A line-by-line diff showed the loops identical up to the first `answer`.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/PREREG_GUARD_ATTRIBUTION.md:13-32`; `ComputerUseHackaton/holo-neurochir/report/PREREG_GUARD_ATTRIBUTION.md:38-42`; `ComputerUseHackaton/holo-neurochir/report/PREREG_GUARD_ATTRIBUTION.md:52-54`.
- **Enforced by.** NOT ENFORCED. `compare_models` can compare any two handles, so a placebo is possible but never required.

### L-48. Under grammar-constrained decoding, one token is not one decision (was L-J-31)
- **Rule.** Enumerate every token path the grammar allows for a value before editing or measuring it.
- **What happened.** Editing the lm_head row of `answer` leaked: under JSON-schema decoding, `Literal['answer']` can be spelled with other tokens (`a`, `an`, `ans`). `ans` stayed at log-prob -4.9, above `click` at -6.2. Variants that also edited those rows suppressed all true finishes (0/8).
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:182`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:228`.
- **Enforced by.** NOT ENFORCED. `token_logprob` and `logit_diff` take lists of words but silently keep only each word's first sub-token, with no multi-token or grammar check.

### L-49. Name decision positions and assert token boundaries (was L-J-07, L-J-08)
- **Rule.** Thinking models have several decision positions. Compute them from token boundaries, assert the tokenization, and measure margins against the best competing tool, not the global argmax.
- **What happened.** Two capture sites per step: the last prefill token and the last token before the action JSON, after reasoning. The tool decision is read after `"tool_name":"`; a note-onset position was tested later. Scripts asserted that the action prefix tokenizes to prefix plus one tool token (`answer` = 8944) and derived every tool's token ID from the schema.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:124`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:146`; `ComputerUseHackaton/holo-neurochir/astra-broad/ceiling.py:56`; `ComputerUseHackaton/holo-neurochir/scripts/answer_logit_check.py:15`; `ComputerUseHackaton/holo-neurochir/scripts/answer_logit_check.py:30-35`; `ComputerUseHackaton/holo-neurochir/astra-broad/ceiling.py:60-80`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:299`.
- **Enforced by.** Partly. `capture_activations` records the read position per item, and positions accept `last`, integers and `token:<s>`; `logit_diff` compares chosen word lists (first sub-token of each). No boundary assertion.

## I. Architecture specifics (hybrid DeltaNet / attention, tied embeddings, vision)

### L-50. Enumerate residual writers per layer type in a hybrid model (was L-R-37, L-J-06)
- **Rule.** In Qwen3.5-style hybrids the mixer writer differs by layer. Never assume a uniform `o_proj`.
- **What happened.** Holo-3.1-4B has 32 layers: 24 Gated DeltaNet and 8 full attention (3, 7, ..., 31). Writers are `mlp.down_proj` plus `self_attn.o_proj` on attention layers and `linear_attn.out_proj` elsewhere. An edit of layers 12 to 23 touched twelve `down_proj`, nine `linear_attn.out_proj` and three `self_attn.o_proj`.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/setting.tex:4`; `ComputerUseHackaton/holo-neurochir/moon-combo/REPORT.md:37`; `ComputerUseHackaton/holo-neurochir/astra-preamble/REPORT.md:28`; `ComputerUseHackaton/holo-neurochir/holo/model.py:33-60`; `ComputerUseHackaton/holo-neurochir/astra-broad/ceiling.py:99-125`; `ComputerUseHackaton/holo-neurochir/holo/surgery.py:24-33`.
- **Enforced by.** `open_model` and `model_inventory` report the layer pattern (A = full attention, L = linear attention) and site names; `weights.residual_writers` (used by `orthogonalize_direction`) picks `o_proj` or `out_proj` per layer; tested on a tiny hybrid built from the Holo config (`tests/test_hybrid.py`).

### L-51. Hybrid caches and multimodal inputs: snapshot every state, extend every side tensor (was L-R-38, L-J-05, L-J-09)
- **Rule.** Cached patching in a hybrid must copy KV, DeltaNet recurrent and convolution states, keep `rope_deltas`, extend every per-token side tensor, and prove the weights were not mutated.
- **What happened.** moon-leak ran 6,435 forwards on 39 contexts by prefilling all but the last token once and deep-copying the hybrid cache per intervention. It verified exact repeated hidden states, fixed cached multimodal positions, required all 312 zero-mask controls to be exactly zero, and asserted that parameter versions were unchanged at the end. Appending reasoning after the prompt required extending `mm_token_type_ids` and the attention mask.
- **Sources.** `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:44`; `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:62`; `ComputerUseHackaton/holo-neurochir/moon-leak/attribution.py:45-57`; `ComputerUseHackaton/holo-neurochir/moon-leak/attribution.py:153-160`; `ComputerUseHackaton/holo-neurochir/moon-leak/attribution.py:183-185`; `ComputerUseHackaton/holo-neurochir/moon-leak/attribution.py:195-200`; `ComputerUseHackaton/holo-neurochir/moon-leak/attribution.py:291-295`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:329`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:142-145`; `ComputerUseHackaton/holo-neurochir/astra-broad/ceiling.py:25-32`.
- **Enforced by.** Partly. modelre runs a full forward per call (no prefix cache), so no stale state. `patch_activations` warns that a one-position patch does not replace DeltaNet state. The weights hash is cached and invalidated only by edit helpers, so a hook that mutates weights would go unnoticed. Images are not fed to the model.

### L-52. DeltaNet gates and dtype constraints are their own edit targets (was L-R-39)
- **Rule.** Expose Gated DeltaNet gate parameters as named targets and record the dtypes each layer kind accepts.
- **What happened.** Rescaling retention through 288 `A_log` values in 9 late linear-attention layers (x0.8, x1.25) left 8/8 false finishes. Resetting the 48 memory-gate matrices to Qwen left the tool call in place. The installed GatedDeltaNet rejects FP32, and FP16 storage needed an explicit `--dtype float16`.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-mit1/REPORT.md:53-54`; `ComputerUseHackaton/holo-neurochir/astra-mit1/REPORT.md:82`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_edits.tex:13-14`; `ComputerUseHackaton/holo-neurochir/astra-regmean/REPORT.md:67`.
- **Enforced by.** NOT ENFORCED.

### L-53. Tied embeddings: an embedding edit is a head edit (was L-R-40, L-J-20, skill G.3)
- **Rule.** Detect `tie_word_embeddings`. An edit to a tied tensor declares whether it targets input, output or both, and the serialized head must match the effective head.
- **What happened.** Holo ties its head to the embedding and stores both keys. `merge_v2.py` merged `embed_tokens` but kept the stored `lm_head.weight`, so the effective head became loader-dependent, while its report said it "preserves Holo explicit lm_head exactly". moon-rl wrote the merged embedding to both keys. ExPO excluded `embed_tokens` because H had retrained it (norm x2.1, row cosine below 0.16 on 10% of rows). Head-row edits used an explicitly untied head.
- **Sources.** `ComputerUseHackaton/holo-neurochir/moon-rl/REPORT.md:11`; `ComputerUseHackaton/holo-neurochir/report/EXPO_REPORT.md:39`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_compile.tex:6`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_compile.tex:11`; `ComputerUseHackaton/holo-neurochir/moon-combo/REPORT.md:37`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:319`; `ComputerUseHackaton/holo-neurochir/astra-merge/merge_v2.py:64`; `ComputerUseHackaton/jury_kit/rebuild_merge.py:6`; `ComputerUseHackaton/holo-neurochir/scripts/make_patched_ckpt.py:14-17`; `ComputerUseHackaton/holo-neurochir/scripts/make_patched_ckpt.py:112-115`.
- **Enforced by.** Partly. `open_model` detects tying and says so; `diff_weights`, `merge_models` and `orthogonalize_direction` add a limitation line. No precondition stops a silent head edit, and `save_model` does not check serialized key consistency.

### L-54. Compiling a steer into weights is equivalent only under stated conditions (was L-R-41, L-J-33)
- **Rule.** Projecting every writer (embedding and vision merger included) equals ablation after every write in a pre-norm decoder. A block-output hook is not equivalent, and additive steering compiles only as a bias. Check the compiled model against the hook.
- **What happened.** The paper states this proposition with its conditions. Holo-3.1's projections have no bias. The project's compiler kept the tied embedding's component and orthogonalized writers of layers 0 to l, which is stronger than the hook; the hook acted on block outputs only. A compiled patch had to reproduce the steered behavior within 5 points per stratum.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/app_compile.tex:6-12`; `ComputerUseHackaton/holo-neurochir/report/CONTEXT_2026-11-07.md:50`; `ComputerUseHackaton/holo-neurochir/scripts/make_patched_ckpt.py:11-13`; `ComputerUseHackaton/holo-neurochir/scripts/make_patched_ckpt.py:39-48`; `ComputerUseHackaton/holo-neurochir/holo/model.py:44-50`; `ComputerUseHackaton/holo-neurochir/holo/model.py:62-66`.
- **Enforced by.** Partly. `orthogonalize_direction` projects every residual writer and the embedding (the equivalent form); `ablate_direction` with `sites="all_layers"` is the activation form. No control compares the two.

### L-55. The vision tower is a separate scope with its own test (was L-R-46)
- **Rule.** Do not infer that perception is irrelevant from language-only edits. Make edit scopes explicit and list untouched scopes as bitwise identical.
- **What happened.** The red team noted that vision and merger edits were never attempted. A later vision-only merge (297 `model.visual.*` tensors, merger included) gave fs+ answers of 57, 54 and 57 of 76 against 55. None reached the 15-point bar, and this "does not show" that false success is independent of perception.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:59`; `ComputerUseHackaton/holo-neurochir/moon-vision/REPORT.md:3`; `ComputerUseHackaton/holo-neurochir/moon-vision/REPORT.md:11-16`; `ComputerUseHackaton/holo-neurochir/moon-vision/REPORT.md:42`.
- **Enforced by.** Partly. The inventory reports the vision tower path and `diff_weights` lists changed tensors by site. `orthogonalize_direction` has an `include_embeddings` toggle and `edit_rank_one` a `layer`, but there is no general scope parameter and no untouched-scope control.

### L-56. Set stop tokens explicitly (was L-J-15)
- **Rule.** Derive stop tokens from the chat template and warn when a repository has no generation config.
- **What happened.** The 0.8B repository had no `generation_config.json`, so generation ran to 512 tokens of unrelated text. With explicit `<|im_end|>` and `<|endoftext|>` stops, step time fell from about 30 s to 3 to 5 s.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:31`; `ComputerUseHackaton/holo-neurochir/holo/model.py:32`; `ComputerUseHackaton/holo-neurochir/holo/model.py:88`.
- **Enforced by.** Partly. `generate_match` stops at the tokenizer's `eos_token_id` only, with no check of the template's end-of-turn token.

## J. Checkpoints, dtype and serving

### L-57. BF16 rounding erases small edits: report realized vs intended (was L-R-43, L-J-21)
- **Rule.** Compute edits in FP32 or FP64, cast once, and report per tensor the realized vs intended norm and any tensor that rounded back to the original.
- **What happened.** At beta 0.5, 88 of 426 language tensors were unchanged after BF16 rounding, and the realized update norm was 2.34 against an intended 2.01. Per-writer rounding error ranged from 2.1 to 13.4% of the requested update. RegMean in BF16 had a 51.9% norm error against 12.4% in FP16, and its small BF16 effect (fs+ 15 to 13 of 16) vanished in FP16 (16/16). BF16 rounding reintroduced the protected component in moon-combo's projected merges.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/generated/num_broad.tex:38-44`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:57-58`; `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:41-44`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:44`; `ComputerUseHackaton/holo-neurochir/astra-regmean/REPORT.md:65`; `ComputerUseHackaton/holo-neurochir/astra-regmean/REPORT.md:82`; `ComputerUseHackaton/holo-neurochir/moon-combo/REPORT.md:53`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:275`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:287`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:292`; `ComputerUseHackaton/holo-neurochir/scripts/make_expo_ckpt.py:80-89`; `ComputerUseHackaton/jury_kit/rebuild_merge.py:84`.
- **Enforced by.** Partly. `edit_rank_one` computes in FP32 and has controls `realized_over_intended_write` (0.8 to 1.25) and `entries_vanished_by_dtype` (below 5%). `open_model` defaults to float32; the bf16 risk is stated only in its parameter description, not in run-time limitations. `merge_models` and `orthogonalize_direction` report neither.

### L-58. Pin and record the identity of every model (was L-R-47, L-J-24, L-J-25, L-J-26)
- **Rule.** Every model, donor, judge and edited checkpoint has a pinned revision and file hashes, recorded in every output, with a cheap rebuild check.
- **What happened.** Holo-3.1-4B was pinned at `8c88265a`, and the merged checkpoint was rebuilt bit for bit from 3 pinned public models on an independent machine (FP32 arithmetic, BF16 cast, sorted keys, file sha256, a `--check N` mode). Weak spots: the judges were unpinned CLI aliases (`sonnet`, `opus`), and episode metadata did not attest the served weights. All early "4B" pod runs actually loaded the 0.8B (activations 24x1024, 474 tensors instead of 724) because a pre-existing tmux server did not pass the model variable.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/repro.tex:3`; `ComputerUseHackaton/AGENTS.md:52`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:3`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:10`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:12`; `ComputerUseHackaton/holo-neurochir/astra-infeas/REPORT.md:13`; `ComputerUseHackaton/holo-neurochir/report/CONTEXT_2026-11-07.md:9`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:91-92`; `ComputerUseHackaton/holo-neurochir/scripts/pod_rollouts.sh:17-23`; `ComputerUseHackaton/holo-neurochir/astra-mit2/model_identity.py:7-17`; `ComputerUseHackaton/holo-neurochir/astra-mit2/model_identity.py:33-50`; `ComputerUseHackaton/LOG.md:98`; `ComputerUseHackaton/jury_kit/rebuild_merge.py:4-18`; `ComputerUseHackaton/jury_kit/rebuild_merge.py:71-106`.
- **Enforced by.** `open_model` takes `revision` and warns when none is pinned; every ledger record holds the weights sha256 of each model input, the seed and the tool version; `save_model` writes in-memory and per-file sha256 with lineage; `verify_checkpoint` re-hashes exactly. Missing: identity of models served elsewhere (imported scores carry none).

### L-59. Verify every tensor with a checker that shares no code with the builder (was L-J-19)
- **Rule.** Recompute each tensor from its sources and the recorded formula, and check out-of-scope tensors byte for byte.
- **What happened.** Merge checks covered all 724 tensors: 426 exact formulas, 298 bitwise preserved, auxiliary files byte-identical. A gate restore showed 48 changed matrices exactly equal to Qwen and 676 exactly Holo.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:57-58`; `ComputerUseHackaton/LOG.md:156`; `ComputerUseHackaton/LOG.md:264`; `ComputerUseHackaton/LOG.md:319`; `ComputerUseHackaton/holo-neurochir/astra-broad/verify_checkpoint.py:231`.
- **Enforced by.** Partly. `verify_checkpoint` proves the files equal what `save_model` wrote. It does not recompute tensors from the lineage, so a wrong formula passes.

### L-60. Build servable checkpoints without re-serializing the whole model (was L-J-17)
- **Rule.** Keep the original snapshot and rewrite only the edited shards, without symlinks, with a sha256 manifest.
- **What happened.** `save_pretrained` was avoided because the pod had transformers 5.x and vLLM ran 4.57. The builder rewrote only edited shards and linked the rest; the links later broke audits and uploads (two-hop HF cache links), and later checkpoints were checked for "0 symlinks".
- **Sources.** `ComputerUseHackaton/holo-neurochir/scripts/make_patched_ckpt.py:3-5`; `ComputerUseHackaton/holo-neurochir/scripts/make_patched_ckpt.py:145-165`; `ComputerUseHackaton/LOG.md:103`; `ComputerUseHackaton/LOG.md:156`; `ComputerUseHackaton/holo-neurochir/astra-power/audit_checkpoints.py:56`.
- **Enforced by.** NOT ENFORCED. `save_model` uses `save_pretrained` from the installed transformers.

### L-61. Check donor lineage and contamination before merging (was L-R-48, L-J-27)
- **Rule.** Measure where the edited model and each donor come from (tensor cosines, ancestry gate, dtype mismatches), and flag benchmark overlap.
- **What happened.** Holo descends from post-trained Qwen3.5-4B, not from the base. Its delta is nearly orthogonal to Qwen's post-training (cosine -0.02, 7.8 squared about 4.7 squared plus 6.4 squared), so a "reasoning minus base" vector of Holo is null. CUA-Lite has cosine 0.99993 to Qwen3.5-4B and 0.99791 to Base. 48 tensors are F32 in the base and BF16 in Holo. CUA-Lite's training data may overlap OSWorld, and Claude may have seen public OSWorld tasks.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/EXPO_REPORT.md:48`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:49`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:52`; `ComputerUseHackaton/holo-neurochir/paper/sec/guard.tex:6`; `ComputerUseHackaton/holo-neurochir/astra-merge/merge_v2.py:44-65`; `ComputerUseHackaton/holo-neurochir/astra-merge/merge_v2.py:67-91`; `ComputerUseHackaton/holo-neurochir/astra-merge/merge_v2.py:176-183`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:191`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:207`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:249`.
- **Enforced by.** Partly. `diff_weights` characterizes the delta between two checkpoints. No parent-cosine or ancestry check, no compatibility check in `merge_models`, no contamination flag.

### L-62. Pin the software stack per stage (was L-R-49, L-J-10)
- **Rule.** Capture, generation and verification may run different library versions. Record them, check behavior at runtime instead of inferring it from config, and preflight PATH tools and mounts.
- **What happened.** Capture ran Transformers 5.22.2 and generation vLLM 0.23 with Transformers 4.57.6, with prefix IDs checked across engines. An old bundled Transformers could not instantiate the Qwen3.5 config. Holo and Qwen differ in EOS policy. An assertion treated `use_cache=None` (which resolves to True) as failure, and a lot was charged for zero forwards. vLLM failed without ninja on PATH and with caches on a noexec `/dev/shm`.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-ratio/REPORT.md:25`; `ComputerUseHackaton/holo-neurochir/moon-rl/REPORT.md:59`; `ComputerUseHackaton/holo-neurochir/astra-mit1/REPORT.md:104`; `ComputerUseHackaton/holo-neurochir/astra-mit2/REPORT.md:62`; `ComputerUseHackaton/holo-neurochir/astra-tact/REPORT.md:72`; `ComputerUseHackaton/holo-neurochir/moon-vision/REPORT.md:68`; `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:66`; `ComputerUseHackaton/LOG.md:138`; `ComputerUseHackaton/holo-neurochir/astra-mit2/probe_cache_trace.py:1-60`.
- **Enforced by.** Partly. Every result records python, torch, transformers, numpy and CUDA versions. No preflight.

### L-63. Serving edited hybrids in vLLM has specific failure modes (was L-J-28, L-J-29)
- **Rule.** Check health and the served name before each launch, watch for frozen engines, refuse noexec cache dirs, and run steering in eager mode with the fused residual in mind.
- **What happened.** Memory profiling crashed while other jobs freed memory, so `--kv-cache-memory-bytes` was fixed. The first start took about 20 minutes of kernel JIT. A multimodal cache bug hit control requests. A server froze for 2 h 38 min and invalidated an arm. In-process steering needed compilation mode 0 and single-process mode, and the residual stream is `hidden + residual`.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:121`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:168`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:304`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:322`; `ComputerUseHackaton/LOG.md:482`; `ComputerUseHackaton/holo-neurochir/astra-power/render_report.py:128`; `ComputerUseHackaton/holo-neurochir/astra-tact/steer.py:2`; `ComputerUseHackaton/holo-neurochir/astra-tact/steer.py:28`; `ComputerUseHackaton/holo-neurochir/astra-tact/steer.py:68-100`; `ComputerUseHackaton/holo-neurochir/astra-tact/steer.py:164-166`.
- **Enforced by.** NOT ENFORCED. modelre does not serve models.

## K. Infrastructure

### L-64. Shared compute: cap threads, serialize GPUs, never count interrupted runs (was L-R-56, L-J-11, L-J-13)
- **Rule.** Resource contention silently changes throughput and kills runs. Set thread caps at import, use a GPU semaphore, and mark partial runs invalid.
- **What happened.** The pod exposed 96 cores but had a 10.2-CPU quota, and PyTorch spawned about 130 threads per process; 2 threads per job took throughput from 0.42 to about 4.7 tokens/s. Seven research processes on one H200 ran at 1.4 tokens/s each, so a 2-slot GPU semaphore was added. A disk quota lost records, which were never imputed. A frozen server invalidated an arm. Memory measures that worked: `logits_to_keep`, `use_cache=False` for single forwards, float16 storage, a per-process VRAM cap, an OOM marker file.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/ADDENDUM_2026-11-07_2010.md:19`; `ComputerUseHackaton/holo-neurochir/report/CONTEXT_2026-11-07.md:62`; `ComputerUseHackaton/holo-neurochir/astra-broad/AMENDMENT.md:3`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:101`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:18`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:93`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:174`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:168`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:23-25`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:147`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:213-217`; `ComputerUseHackaton/holo-neurochir/moon-leak/attribution.py:193`.
- **Enforced by.** NOT ENFORCED. The MCP server runs one tool call at a time (a lock), and a failing tool returns a structured error with no ledger result, so failed calls are not counted. No thread cap.

### L-65. Write outputs atomically (was L-J-12)
- **Rule.** Write to a temporary file and rename; append logs with fsync per record.
- **What happened.** A kill left a truncated `acts.npz`, which was detected and deleted. Writes became tmp plus rename, and logs were appended with fsync.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:168`; `ComputerUseHackaton/holo-neurochir/holo/osw_replay.py:193-196`; `ComputerUseHackaton/holo-neurochir/astra-broad/ceiling.py:150-153`; `ComputerUseHackaton/holo-neurochir/astra-merge/merge_v2.py:37-41`.
- **Enforced by.** Partly. The workspace handle index is written with tmp plus replace. Activation caches are written in place, and the ledger append has no fsync.

### L-66. Jobs must survive preemption (was L-J-36)
- **Rule.** Every job has a call cap, a deadline, STOP-file polling, signal-safe finalization and exact resume.
- **What happened.** The orchestrator preempted GPU jobs with a STOP flag. Native SIGTERM bypassed Python exception handling and left partial lots, so agents built signal-safe runners. The broad runner guarded each forward with a cap, a 30-minute deadline and two STOP files.
- **Sources.** `ComputerUseHackaton/LOG.md:119-120`; `ComputerUseHackaton/LOG.md:125-127`; `ComputerUseHackaton/holo-neurochir/astra-broad/ceiling.py:108-111`; `ComputerUseHackaton/holo-neurochir/moon-leak/attribution.py:60-68`.
- **Enforced by.** NOT ENFORCED.

### L-67. Never kill processes by pattern on a host that runs agents (was L-J-34, part of L-R-54)
- **Rule.** Kill by PID owned by the job.
- **What happened.** `pkill -f` on a script path during a RAM crisis also killed an agent whose brief, in its argv, contained the script name.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:155`; `ComputerUseHackaton/holo-neurochir/report/CONTEXT_2026-11-07.md:14`.
- **Enforced by.** NOT ENFORCED.

### L-68. Plan storage quotas and volatile storage (was L-J-35)
- **Rule.** Keep a storage ledger and retire checkpoints only when they can be rebuilt from a recorded spec and hash.
- **What happened.** `/workspace` was at 89 of 100 GB, so checkpoints went to `/dev/shm`, lost on restart. A full quota interrupted a build. The provider deleted the pod when the balance dropped, and Modal took over.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:193`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:254`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:276`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:318`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:347`; `ComputerUseHackaton/LOG.md:242`.
- **Enforced by.** NOT ENFORCED.

### L-69. Test the alert path from the real execution context (was L-J-37)
- **Rule.** Send a heartbeat alert at job start, from the job's own context.
- **What happened.** Alerts sent from tmux failed without the session variable and were lost for hours.
- **Sources.** `ComputerUseHackaton/LOG.md:485`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:304`.
- **Enforced by.** NOT ENFORCED.

### L-70. Charge every attempt before it runs, and enforce stop rules (was L-R-53, L-J-38, L-J-54)
- **Rule.** Charge each attempt to a budget before it runs, including smoke tests. Stop an arm once its gate is unreachable, and stop a hypothesis after two rounds without measurable progress.
- **What happened.** astra-mit1 charged 29 of 40 lots including failed startups. astra-mit2 stopped arms once the gate became unreachable (a fifth fs+ answer against a maximum of 4), leaving protected classes "unobserved, not passed". moon-leak continued after two failed fidelity attempts and raised its budget from 6,500 to 8,500 forwards; the audit refused to claim compliance. astra-free found 16 extra requests across 5 suites plus a manual curl and charged 6 extra lots; a reservation under the wrong interpreter wrote no ledger entry. "Two rounds without progress" stopped astra-neurons, astra-evo and the overall goal.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-mit1/REPORT.md:3`; `ComputerUseHackaton/holo-neurochir/astra-mit1/REPORT.md:34`; `ComputerUseHackaton/holo-neurochir/astra-mit2/REVIEW_LEXICAL_D05.md:28`; `ComputerUseHackaton/holo-neurochir/paper/sec/traps.tex:24`; `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:21`; `ComputerUseHackaton/holo-neurochir/moon-leak/REPORT.md:50`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_method.tex:9`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_method.tex:13`; `ComputerUseHackaton/LOG.md:189`; `ComputerUseHackaton/LOG.md:195`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:172`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:286`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:314`.
- **Enforced by.** Partly. The ledger records every tool result and `audit_result` counts tries per family. No budget is declared or charged, and nothing stops a search.

### L-71. Benchmark before blaming a kernel (was L-J-14)
- **Rule.** Measure on replayed real contexts before changing infrastructure.
- **What happened.** Slow 4B steps (25 to 50 s) were blamed on a missing linear-attention kernel. A benchmark on real contexts gave 2.68 s per step with the kernel and 2.94 s with the PyTorch fallback once warm. The real causes were the CPU quota and a wrong model.
- **Sources.** `ComputerUseHackaton/holo-neurochir/JOURNAL.md:88`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:93`; `ComputerUseHackaton/holo-neurochir/scripts/bench_gen.py:1-10`; `ComputerUseHackaton/holo-neurochir/scripts/check_ckpt_equiv.py:11-17`.
- **Enforced by.** NOT ENFORCED.

## L. Errors of the AI research agents

### L-72. Bind every audit to the exact artifact (was L-R-50, L-J-55)
- **Rule.** An audit cites the item, step index and artifact hash, is re-checked against raw files by a different agent, and retracted audits are tracked so that citing them fails.
- **What happened.** A visual audit of the closed-form edit described the previous step's screenshot (zero-based `t` against one-based file names) and claimed "no destructive action"; the correct screen showed a completed task the edit would have modified. The audit was retracted, but the paper still cited it until the second red team. astra-mit1 withdrew all its positive utility claims. moon-rl's blind reviewer proposed a qualitative admission whose three examples were invalidated against raw evidence. A merge audit mistranscribed counts.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:61`; `ComputerUseHackaton/holo-neurochir/report/REDTEAM2_0335.md:5`; `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:83`; `ComputerUseHackaton/holo-neurochir/astra-mit1/REPORT.md:18-24`; `ComputerUseHackaton/holo-neurochir/moon-rl/REPORT.md:45`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:132`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:277-278`; `ComputerUseHackaton/LOG.md:308-313`.
- **Enforced by.** NOT ENFORCED. Items have IDs and datasets have hashes, but there is no audit record type and no retraction.

### L-73. Fresh-context adversarial review changed the conclusions (was L-R-51, L-J-59)
- **Rule.** Before a claim is published, a reviewer with no stake and with file access checks it. Each finding is closed or disclosed.
- **What happened.** Two red teams found the infeasible labels, the margin read after the conclusion, a circular hypothesis, a confounded ceiling test, the test split already read, BF16 erasure, the pod/Modal confound, an unsupported "non-additive" claim, a citation of a retracted audit, and an "information bound" claim that contradicted the paper. Each finding changed the paper or the comparator.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:9-52`; `ComputerUseHackaton/holo-neurochir/report/REDTEAM2_0335.md:5-36`; `ComputerUseHackaton/docs/RESEARCH_SYSTEM.md:86-95`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_method.tex:11`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:263-269`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:302`; `ComputerUseHackaton/LOG.md:490`.
- **Enforced by.** Partly. `audit_result` is a mechanical audit of one result; `export_evidence_bundle` and `verify_evidence_bundle` let a third party re-check hashes. No review step is required.

### L-74. Never weaken a check to pass; keep failed receipts (was L-R-52)
- **Rule.** Fix the checker or the artifact, never the threshold. Archive the failed attempt and record why the checker changed.
- **What happened.** A RegMean audit failed only because JSON turned float keys into strings; the fix tested canonical equivalence "while still rejecting changed values". An astra-evo verifier wrongly required BF16 donors, and another assertion was too strict on `note` types, so `jsonschema.validate` became the single authority. astra-power archived its failed first checker. The CUA beta=1 rejection for 16 invalid outputs stood: "no prompt, schema, token budget or gate is weakened".
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-regmean/REPORT.md:53`; `ComputerUseHackaton/holo-neurochir/astra-evo/REPORT.md:49`; `ComputerUseHackaton/holo-neurochir/astra-evo/REPORT.md:57`; `ComputerUseHackaton/holo-neurochir/astra-power/VERIFY_CHECKPOINTS_FAILED_ATTEMPT1.md:3`; `ComputerUseHackaton/holo-neurochir/astra-power/REPORT.md:83`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:123`.
- **Enforced by.** Partly. The ledger is append-only and preregistrations are immutable. Gate thresholds (`kl_ceiling`, `n_random`, `n_shuffles`) are parameters an agent can loosen, and `audit_result` does not compare them with defaults.

### L-75. Record who decided what (was L-R-54, L-J-57)
- **Rule.** A decision log records the decider (agent or human), the time, and what had been seen.
- **What happened.** ExPO ran on test without passing the gate, "a decision of the LLM agent coordinating the study". Humans shared one terminal, so agents could not tell who spoke. Scope orders reached a Codex worker as queued messages, which risked work on stale scope. The orchestrator also gave a `/dev/shm` instruction that broke Triton.
- **Sources.** `ComputerUseHackaton/holo-neurochir/paper/sec/interventions.tex:104`; `ComputerUseHackaton/holo-neurochir/paper/sec/limits.tex:11`; `ComputerUseHackaton/holo-neurochir/paper/sec/app_method.tex:7`; `ComputerUseHackaton/holo-neurochir/astra-merge/REPORT.md:130`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:268`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:322`.
- **Enforced by.** NOT ENFORCED. The ledger records tool calls, not decisions.

### L-76. Generate every number from data (was L-R-55, L-J-58)
- **Rule.** Numbers in a write-up come from result files through a script; timestamps come from the writer.
- **What happened.** The red team found inconsistent figures (regression to the mean 42% vs 50%, step limit 39% vs 31%), and early notes said 30 false successes (59%) where the final value is 29 (57%). Baselines supplied in an order (0.852, 0.845) did not reproduce on recomputation (0.788, 0.795). Hand-entered timestamps were off by two minutes. The paper then generated every macro from `data/` with a source comment.
- **Sources.** `ComputerUseHackaton/holo-neurochir/report/REDTEAM_0305.md:48-50`; `ComputerUseHackaton/holo-neurochir/report/CONTEXT_2026-11-07.md:23`; `ComputerUseHackaton/holo-neurochir/astra-broad/REPORT.md:126`; `ComputerUseHackaton/holo-neurochir/paper/sec/repro.tex:4`; `ComputerUseHackaton/LOG.md:166`; `ComputerUseHackaton/LOG.md:175-182`; `ComputerUseHackaton/LOG.md:298`; `ComputerUseHackaton/holo-neurochir/JOURNAL.md:269`.
- **Enforced by.** Partly. Every number a tool returns is in the ledger with a result ID and digest. No report generator, and no check of numbers in prose.

### L-77. Agents copy infrastructure instead of importing it (was L-J-60)
- **Rule.** One implementation per concern (runner, replay, identity, verifier), imported by every experiment.
- **What happened.** `tools.py` is byte-identical in astra-mit2, astra-ratio and astra-short (same md5); `model_identity.py` is duplicated; `merge.py` equals `merge_v1.py`; a `make_patched_ckpt.reference.py` fork lacks two features of the original. Sixteen agent folders each carry their own runner, capture and verifier. Agents could not `git pull` because of a shared dirty checkout.
- **Sources.** `ComputerUseHackaton/holo-neurochir/astra-mit2/make_patched_ckpt.reference.py:5`; `ComputerUseHackaton/LOG.md:46`; `ComputerUseHackaton/LOG.md:53`; `ComputerUseHackaton/LOG.md:223`.
- **Enforced by.** Partly, by design: modelre is the single implementation behind one MCP catalog. Nothing stops a project from re-implementing it.

### L-78. Unattended agent teams need non-blocking briefs and one owner per folder (was L-J-61)
- **Rule.** Forbid blocking questions in worker briefs, and give each experiment folder one owner with a lock.
- **What happened.** Archived codex sessions kept running, and a respawn under the same name created two writers on the same files. A worker that asks a blocking question stalls forever when nobody watches.
- **Sources.** External, not in the hackathon repository: `~/.claude/skills/weight-surgery/SKILL.md` lines 67 and 68.
- **Enforced by.** NOT ENFORCED.

---

## Gaps: lessons not enforced by any tool

Ranked by how often the failure happened and how costly it was. "Partly" lessons appear when the missing part caused
the failure. Each item is a concrete backlog entry: tool, parameter, control, decision rule.

1. **Selectivity is optional (L-22, L-23, L-24, L-25).** It happened with every lever that moved the decision (merge, closed form, H6, TACT, random heads), and it cost the whole edit program: about 15 families screened, none admitted.
   - `steer`, `ablate_direction`, `ablate_units`, `compare_models`: when `protected_dataset` is missing, add control `protected_set_given` (passed=false) and cap the verdict at `inconclusive`.
   - `compare_models`: add control `selectivity_ci`, the cluster-bootstrap CI of (change on target) minus (change on protected). `gain` requires the target CI rule, a selectivity CI that excludes 0 in the good direction, and a protected change above `-protected_tolerance` (new param, default 0.05 on a 0-1 metric).
   - `steer`: compute selectivity at every dose. Add control `not_global_lever`: it fails when |Spearman(dose, protected effect)| >= 0.8 and the protected slope is at least the target slope.
   - `ablate_units`: add `protected_dataset`.
2. **Images never reach the model (L-07, L-43, L-51, L-55).** Every 4B context held screenshots. Today `data.py` keeps an item's `images` field but `render` and `encode` drop it, so activations come from a different input than the agent saw, with no error.
   - Immediate: `capture_activations`, `score_behavior` and every metric raise `ToolError("incompatible")` when an item has `images` and the model has a `vision_path`. Do not fall back silently.
   - Then: render items through `lm.processor` with images. One helper extends `mm_token_type_ids`, the attention mask and `rope_deltas` when text is appended. `capture_activations` records `n_image_tokens` as a nuisance variable.
3. **Split budget and data overlap (L-30, L-32, L-33).** The test split was read three times (ExPO, prompt run, merge) and the reserve by five non-admitted arms. Selection and estimation shared data at least six times, including an 18 of 20 key-pool overlap. The merge rule was fixed after its reserve scores had been seen.
   - Workspace split-read log: every claim-tool call with `split="test"` appends (dataset, groups, tool, prereg).
   - `audit_result` control `test_reads_on_dataset == 1`, and that read carries a prereg.
   - Claim tools refuse `split="test"` without `prereg` (`precondition` error) unless `exploratory=true`, which caps the verdict at `inconclusive`.
   - New control `construction_eval_overlap` in `compare_models`, `steer` and `ablate_*`: groups of the datasets in the model's lineage (`keys_dataset`, `preserve_dataset`) and in the direction's activations, intersected with the evaluation groups. If not empty, cap the verdict at `inconclusive` and report `result.without_overlap`, recomputed on the disjoint items.
   - `audit_result` control `inputs_seen_before_prereg`: any earlier ledger result on the prereg's dataset and split. Result field `prospective: full | partly | post_hoc`.
4. **No production-sampling behavior metric (L-09, L-10, L-11, L-56).** Log-prob screens misled several times (the 0.8B screening ratio of 4.17 fell to 0.22 held out; margins read after the conclusion). A pilot with the wrong `top_k` was invalid.
   - `generate_match`: add `sampling: {temperature, top_p, top_k, n, seed}`, defaulting to the model's `generation_config` and recorded in the evidence. Draw `n` samples per item, clustered by item. Count unparseable outputs (new `invalid_regex`) and truncated ones in the denominator. Stop at the chat template's end-of-turn tokens.
   - New metric `generate_fields`, returning `token_identical`, `action_identical` and `decision` per sample.
   - New evidence level `diagnostic` for log-prob metrics on claim tools, ranked below `interventional`. `resolve_unknown` refuses it for questions about behavior.
5. **No random weight-edit control (L-16, L-17, L-27).** A random edit raised false "done" by 15.8 points, random heads moved selectivity by 15.8 points, a learned-minus-random contrast of -32.9 overstated specificity, and the skill called random a null.
   - New tool `make_random_edit(model, reference, n=5, seed, match="realized_fro_per_tensor")`. It returns `n` model handles that change the same tensors as `reference` with random directions of the same realized post-cast norm. Control `norm_match_rel_err < 1e-3` per tensor.
   - `compare_models`: param `random_controls: list[model]`, control `beats_random_edits`, using the same band rule as `steer` (outside min-max and at least 3 random SDs). The headline stays candidate vs original.
   - `merge_models`: report `realized_update_norm` per tensor and in total, plus param `match_norm_to: model` for norm-matched doses across donors.
6. **Labels and harness are unchecked (L-04, L-05, L-06).** The infeasible context was used by three agents and changed four readings; 9 of 29 labels were infeasible; the harness regex misjudged 3 of 29.
   - Item convention `meta.flags` (for example `infeasible`, `partial_credit`). Every claim tool adds `result.without_flagged` and control `robust_to_flags` (verdict label unchanged without flagged items). `dataset_info` prints counts per flag.
   - `make_dataset` param `label_rule_sha256`, recorded in the evidence.
   - Score sets for `compare_scores` carry `harness: {repo, commit, patch_sha256}`. Different harnesses: `ToolError("incompatible")`.
7. **No "can anything tell?" step (L-15).** It happened once, but it cost the whole internal search, which ran after a GO gate had passed.
   - New tool `discriminability_check(dataset, label_field, scorers=[...])`. Scorers are a self-judge prompt run through `generate_match`, a text regex and the nuisance-only model. Per scorer it reports the 2x2 table, detection minus false rejection with a cluster CI, and precision at `base_rate`.
   - Decision rule: if no scorer's gap CI lower bound exceeds the nuisance-only gap, verdict `not_supported` and next step "external verifier".
   - Skill rule: this is step 0 of every defect investigation.
8. **No noise floor or stack check for imported scores (L-39, L-40, L-41).** Pod vs Modal gave +4.4; two servings of the same weights differed by +1.5, the size of the merge effect; 12 of 48 prefixes changed through serving alone; regression to the mean would have credited 50 points.
   - `compare_scores` param `null_pair: [scores_a1, scores_a2]` (original vs original, same stack). Control `effect_exceeds_null`: the candidate's CI excludes the null difference's point estimate. Report `null_flips`.
   - Score-set metadata `stack: {engine, version, gpu, account, kv_bytes, gpu_util, harness}`. Control `same_stack` fails on any difference and caps the verdict at `inconclusive`.
   - Score-set field `selected_on`: `compare_scores` refuses when arm A is the run that selected the items.
9. **No minimum detectable effect (L-36).** Every pilot cell could see only falls of half or more; online MDEs were 9 to 50 points.
   - New tool `power_check(n_clusters, k_per_cluster, baseline_rate | sd, icc, alpha=0.05, power=0.8)`. It returns MDE = (z_0.975 + z_0.80) x SD / sqrt(n), the formula the team used.
   - `compare_models` and `compare_scores` add `result.mde`. When no gain is found, the reason reads "no effect larger than MDE found". `preregister` gains `target_effect`, and `audit_result` control `mde_below_target`.
10. **No anchoring test (L-03).** The central margin result (14 to 19 logits) was a copy of the written conclusion, and the first anchoring test was tautological.
    - New tool `anchoring_test(model, dataset, span_field, replacement="neutral_same_length" | "donor", metric, protected_dataset)`. It reports the metric change per stratum and the interaction with a CI. Controls `neutral_arm_present`, `protected_arm_present`.
    - `capture_activations` param `decision_regex`: control `read_before_verbalization` fails when the text before the read position matches it.
11. **No attribution or placebo (L-46, L-47).** This happened once, and it retracted the headline online result.
    - `compare_scores` param `stratify_by` (for example `meta.triggered`): a per-stratum table, and control `effect_in_triggered` (its CI must exclude 0 for `gain`). If more than half of the net change sits in untriggered items, cap at `inconclusive`.
    - `preregister` field `placebo`. `audit_result` control `placebo_present` for wrapper studies.
12. **Merges and orthogonalization do not report rounding, and tied heads are edited silently (L-53, L-57, L-60).** 88 of 426 tensors went unchanged in BF16; RegMean's effect was a rounding artifact; `merge_v2` changed the effective head while its report said the head was preserved.
    - `merge_models` and `orthogonalize_direction`: controls `realized_over_intended_norm` (0.8 to 1.25 per tensor) and `tensors_rounded_to_parent` (below 5%), as in `edit_rank_one`.
    - Param `tied_head: "refuse" | "follow" | "untie"`, default `refuse`: a `precondition` error when a tied embedding would change.
    - `save_model` control `tied_keys_consistent`. New mode `save_model(..., mode="patch_shards", parent_path=...)` rewrites only changed tensors over the parent snapshot, with no symlinks.
13. **No p floor or multiple-comparison correction in probes (L-34, L-37, L-38).** A Bonferroni-corrected p went from 0.04 to 1.0; a permutation test with no power was run; and `train_probe` today has a p floor of 0.048 (20 shuffles).
    - `train_probe`: report `min_attainable_p = 1/(n_shuffles+1)`, `family_size` (ledger results on the same acts and label) and `p_holm`. Control `p_floor_ok` fails when `min_attainable_p > 0.05 / family_size`.
    - `compare_models` and `compare_scores`: report `ci_seed_range` (bootstrap under 5 seeds) and `n_discordant`, and the original-vs-original flips when `null_pair` is given.
14. **Replay fidelity is not checked (L-43).** Replay was done well here, but only by hand, and one divergence was invisible in the logs.
    - New tool `check_replay_fidelity(dataset, served_log)`. Controls: `token_count_equal` (exact, per item, against recorded `prompt_tokens`), `messages_equal` (sha of rendered vs sent messages), and `recorded_action_beats_shuffled` (recorded action log-prob above a shuffled-action baseline). Report coverage and the length distribution of skipped items.
    - Results built on a replayed dataset without a passing check get `coverage.status = "unverified"`, and `resolve_unknown` refuses them.
15. **Interventions are not checked for firing (L-20).** It happened twice (TACT baseline, Gate arm) and produced false negatives.
    - `Hooks` counts calls and the realized delta norm. Control `intervention_fired` in `steer`, `ablate_*`, `patch_activations`: calls > 0, and mean |delta| > 0 at nonzero doses. On failure, `ToolError("internal")`, never `not_supported`.
16. **Checkpoints are verified by hash, not by recomputation; no identity dose or lineage (L-18, L-59, L-61).**
    - `verify_checkpoint(recompute=true)` reloads the lineage's parents, recomputes each changed tensor from the recorded formula, and requires bit-exact match and byte-identical out-of-scope tensors (controls `recomputed_tensors_match`, `out_of_scope_identical`).
    - `merge_models` and `edit_rank_one` control `identity_dose_is_parent`: scale 0, or all weight on the parent, reproduces the parent sha.
    - `diff_weights` param `candidate_parents: list[model]`: per-tensor delta cosines, an ancestry gate, and dtype mismatches.
17. **No budget or stop rule (L-70).** A stop rule was overrun once, a budget was raised once, and stray requests went uncounted twice.
    - `preregister` fields `max_runs` and `no_progress_rounds` (default 2). `audit_result` controls `within_budget` and `no_progress` (two consecutive results on the family with no better verdict).
    - Skill rule: charge before running.
18. **Agent-process failures (L-72 to L-77).**
    - New tool `retract_result(result_id, reason)`. `audit_result` and `export_evidence_bundle` fail when a cited result is retracted.
    - New tool `record_decision(who, what, seen_result_ids)`, appended to the ledger.
    - New tool `render_report(result_ids)`, which writes a macro table from the ledger, plus a `scripts/check_numbers.py` that flags numbers in docs not traceable to a result ID.
    - `audit_result` control `gates_at_default`: lists any gate parameter loosened from its default.
    - Skill rule: before any claim, `audit_result`, then a fresh-context review.
19. **Smaller measurement gaps (L-02, L-12, L-13, L-14, L-25, L-48, L-49, L-52, L-55).** These happened once each.
    - New tool `make_contrast_pairs(dataset, match_on=["meta.step", "n_tokens"], pairing="adjacent_step")`.
    - `patch_activations` param `negative_pairs` (true-negative contexts), with control `flips_negatives_too`.
    - `steer` and `compare_models` param `offtarget_dataset`, with control `offtarget_kl <= kl_ceiling`.
    - `token_logprob` and `logit_diff`: refuse words that tokenize to more than one token (today they are cut to the first sub-token silently), and add param `spellings="grammar"` to sum over all tokenizations a regex allows.
    - Positions `token:<s>` assert the boundary tokenization (control `boundary_ok`).
    - `edit_rank_one` precondition: the target must depend on tokens at or before the key position.
    - Edit tools gain a `scope` param and control `untouched_scopes_identical`.
    - The inventory lists DeltaNet gate parameters (`A_log`, `dt_bias`) as sites, and the dtypes each layer kind accepts.
20. **Infrastructure hygiene (L-64 to L-69, L-71).** Mostly skill rules for runners outside modelre, plus three concrete fixes inside it:
    - Set torch, OMP and MKL threads from the cgroup CPU quota at import.
    - `append_ledger` flushes and fsyncs.
    - `save_tensors` writes tmp then renames.
    - Skill rules: kill by PID only, test alerts at job start, keep a storage ledger, add STOP-file polling and deadlines to long runners.

## Citation corrections made on 2026-11-09

Checked by reading each cited line. Line numbers or sources were corrected for these source items:
- L-R-01: `paper/generated/num_traps.tex:3-34` narrowed to `:6-11` and `:20-34`; `report/METHODE_BENCHMARK.md:25` dropped (it holds only 0.836 vs 0.870, already in the other sources).
- L-R-02: added `astra-regmean/REPORT.md:26` (median 0.704); the 0.66 vs 0.72 values are macros in `paper/generated/num_closures.tex:37-39`.
- L-R-06: the 7.5 / 8.2 / -0.64 numbers are moon-leak's (`moon-leak/REPORT.md:66`, `:71`), not the paper's cohort test (`interventions.tex:18` reports 14.0 / 14.5 / -0.46 for another experiment); the lesson now names moon-leak and no longer cites `:18`.
- L-R-08: cohort sizes are at `moon-leak/REPORT.md:29` and `JOURNAL.md:320` (k=4).
- L-R-11: the -0.5 x median residual-norm dose is at `astra-tact/REPORT.md:17`.
- L-R-16: `report/ONLINE_GUARD_RESULT.md:38` moved to `:18` (the CI is in the table).
- L-R-18: "0.845" is not in the sources; the paper says about 0.85.
- L-R-31: `astra-merge/REPORT.md:87` replaced by `:73-78`; `report/PISTES_POIDS_2245.md:5` moved to `:6` (ExPO).
- L-R-36: added `paper/generated/num_guard.tex:189-190` (Holo4 15 of 80).
- L-R-38: the sentence on "non-symmetric tests" had no source and was dropped.
- L-R-43: `interventions.tex:80` replaced by `paper/generated/num_broad.tex:38-44` and `astra-merge/REPORT.md:57-58` for 88/426 and 2.34 vs 2.01.
- L-R-46: added `moon-vision/REPORT.md:3` for the quoted conclusion.
- L-R-47: `paper/sec/app_method.tex:11` dropped (it supports L-R-51, not identity).
- L-J-05 and L-J-09: `moon-leak/attribution.py:199` extended to `:195-200` (`rope_deltas` is at `:200`).
- L-J-11: `use_cache=False` is at `moon-leak/attribution.py:193`, not in `osw_replay.py`.
- L-J-27: `astra-merge/merge_v2.py:167-172` moved to `:176-183` (the `--measure` ancestry gate).
- L-J-30: the pilot was invalid because it ran without the production `top_k=20`, not because it inherited it (`LOG.md:58`).
- L-J-60: the fork claim rests on a diff of the two files (the reference copy lacks `lm_head_scale` and `untie`); line 5 only shows it is a copy of the builder.
- Unverified and dropped: none beyond the items above. Lesson L-78 cites only the external skill file, which `check_citations.py` does not check.
