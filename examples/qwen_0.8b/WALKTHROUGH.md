# Walkthrough: Qwen3.5-0.8B on a CPU

`run.py` runs one investigation through the same tool calls an agent makes over MCP. Every envelope is saved in
`outputs/<step>_<tool>.json`. `summarize.py` rebuilds the table below from those files. Paths in the saved envelopes
are shown relative to the repository root (the original envelopes, with absolute paths, stay in the local workspace).

- Model: `Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`, float32. 24 layers in the pattern
  `LLLA` repeated (18 Gated DeltaNet layers, 6 attention layers), a vision tower, 852,985,920 parameters
  (`outputs/01_open_model.json`).
- Data: `cities.csv` and `neg_cities.csv` from Geometry of Truth (Marks and Tegmark, 2023), commit `a65a07f`, checked
  by sha256 before use. 200 cities, each once true and once false ("The city of Lodz is in Poland." / "... in the
  Dominican Republic."), followed by " This statement is". The cluster is the city, so a city never sits in two
  splits: 240 train, 80 validation, 80 test statements (`outputs/04_split_dataset.json`).
- Machine: 16 CPU cores, no GPU. The full run took 15 min 28 s. It used about 7 GB of RAM for the analysis stages and
  about 15 GB at peak in the edit and weight-diff stages (`/usr/bin/time -v`).

```bash
pip install -e ".[vision]"
python examples/qwen_0.8b/run.py          # all stages; or name some: open data capture lens probe steer ablate edit diff image
python examples/qwen_0.8b/summarize.py
```

## Results

| Question | Tool | Verdict | Numbers |
|---|---|---|---|
| Behavior: logit(true) - logit(false) separates true from false statements | `score_behavior` | `descriptive` | AUC 0.97 [0.95, 0.98] |
| Same on negated statements ("is not in") | `score_behavior` | `descriptive` | AUC 0.64 [0.56, 0.71] |
| Layer choice on the validation split | `probe_sweep` | `descriptive` | best L10.resid_post; random-direction AUC p95 up to 0.95 in mid layers |
| Truth is linearly decodable at L10.resid_post (test split) | `train_probe` | `supported` | AUC 0.99 [0.97, 1.00]; nuisance-only 0.39; random directions p95 0.84 |
| Same direction for affirmative and negated statements? | `compare_directions` | `descriptive` | cos -0.01 (chance p99 0.08) |
| Adding the direction makes the model say "true" | `steer` | `inconclusive` | dose +0.25: +1.77 (z 8.1 vs 5.2); dose +0.5: +3.10 (z 6.9 vs 5.2); Spearman +0.77 < 0.8 |
| Removing it, metric pooled over labels | `ablate_direction` | `not_supported` | effect +0.10 [+0.06, +0.14]; random band [-0.26, +0.20]; KL 0.028 |
| Removing it, margin toward each label (`sign_by_label`) | `ablate_direction` | `supported` | effect -0.18 [-0.22, -0.15]; random band [-0.02, +0.03]; KL 0.028 |
| Rank-one AlphaEdit "Paris is in Italy" at layer 6 | `edit_rank_one` | `descriptive` | realized/intended 0.95; preserve drift 0.016 |
| log p(" Italy") on 12 held-out paraphrases | `compare_models` | `gain` | +1.75 [+1.07, +2.60] nats; 20 other cities -0.04 [-0.12, +0.03] |
| Generated answer mentions Italy | `compare_models` | `no_detectable_gain` | 0.00 -> 0.00 of paraphrases |
| Saved edited checkpoint re-hashes | `verify_checkpoint` | `supported` | file and reloaded-weight sha256 match |
| Base vs instruct weights | `diff_weights` | `descriptive` | 303/473 tensors changed; largest: L12.mlp.up_proj (relative 0.11, top singular share 0.01); rank-one: 0 |
| Instruct vs Holo-3.1-0.8B (a public fine-tune) | `diff_weights` | `descriptive` | 433/473 tensors changed; largest: embed (relative 1.41, top singular share 0.37); rank-one: 0 |
| Screenshots: browser (A) vs spreadsheet (B), 12 images | `score_behavior` | `descriptive` | AUC 1.00 with the image, 0.50 without it |

## What each step says

**The model's own answer tracks truth on affirmative statements, much less on negated ones.** Before looking
inside, `score_behavior` scores logit(" true") - logit(" false") after each statement. On the 400 affirmative
statements it separates true from false with AUC 0.97. The model leans to "true" overall (mean +0.90 on true
statements, +0.20 on false ones). On 120 negated statements ("The city of X is not in Y.") the AUC falls to 0.64
(`07_score_behavior.json`, `07b_score_behavior.json`).

**Truth is linearly decodable from layer 5 on, and random directions are a serious baseline here.**
`probe_sweep` on the validation split peaks at L10 (AUC 0.99). A probe along a *random* direction already reaches
AUC 0.82 at L10 and up to 0.95 at L15 (95th percentile of 20 random directions), so "beats chance" would mean little
here. `train_probe` at L10 on the test split: AUC 0.99 [0.97, 1.00], above the shuffled-label null (p95 0.62),
the random-direction null (p95 0.84) and the nuisance model (token count, character count, read position: 0.39).
Verdict `supported`, evidence level `correlational`: decodable, not yet shown to be used.

**The direction does not carry over to negation.** The difference-of-means direction on the negated statements has a
cosine of -0.01 with the affirmative one (chance level p99 0.08). In this model, at this layer, "true after
negation" is not the same direction as "true".

**Steering: strong, but `inconclusive` under the rule.** Adding the direction at L10 at 0.25 and 0.5 times the mean
residual norm raises logit(true) - logit(false) by +1.77 and +3.10, which is 8.1 and 6.9 standard deviations beyond
8 random directions at the same dose (threshold 5.2, Bonferroni over 6 doses). Next-token KL on neutral sentences
stays at or below 0.68. The verdict is still `inconclusive` because the dose response bends: +1.0 gives less than
+0.5, and -1.0 less than -0.5 (Spearman 0.77 < 0.8). The tool says so and points to the next step: a narrower sweep,
declared with `preregister` before it runs, would be a new test. We did not run it.

**Ablation: the first call said `not_supported`, and that was the metric's fault.** Projecting the direction out of
the whole residual stream with the metric averaged over true and false statements gives +0.10 [+0.06, +0.14], inside
the band of 20 random ablations [-0.26, +0.20]. Removing truth information should push true statements toward
"false" and false ones toward "true", and an average over both cancels. This run is what led to the `sign_by_label`
option and to the warning that `ablate_direction` now prints in its reasons. With the margin toward each statement's
label, the same ablation lowers the margin from 0.40 to 0.22 logits: -0.18 [-0.22, -0.15], 14.9 standard deviations
beyond random ablations (band [-0.02, +0.03]), KL 0.028 on neutral text. Verdict `supported`,
`held_out_interventional`.

Read this one with care. It is the second ablation test on the same split, and we chose its metric after seeing the
first. The measured false-positive rate of `ablate_direction` on random directions is 3 in 80. The next step would be
a fresh split of cities with a protected set, preregistered.

**A closed-form edit moves log-probabilities, not answers.** A rank-one AlphaEdit at layer 6 writes the output
embedding of " Italy" at the token " Paris" in 8 key sentences, while protecting the keys of 20 other cities. The write
lands (realized/intended 0.95, drift on protected keys 0.016). On 12 held-out paraphrases, log p(" Italy") rises by
+1.75 nats [+1.07, +2.60] (verdict `gain`), and the 20 other cities are not harmed (-0.04 [-0.12, +0.03]). But
greedy generation never says Italy, before or after (0 of 12, `no_detectable_gain`), and the edited model still
says France in 7 of 12 ("Paris is located in" -> " the south of France, and"; `generate_match` mean 0.58 over 12 items in
`20c_score_behavior.json`). This is the same pattern as in our
study of Holo-3.1-4B, where about fifteen edits moved log-probs and not decisions (docs/LESSONS.md).
`save_model` then `verify_checkpoint` re-hash the file and the reloaded weights: exact match.

**Weight diffs tell a fine-tune from an edit.** Base vs instruct: 303 of 473 tensors changed, by about 11% relative
norm in the largest (L12 MLP), with no rank-one change (the top singular value holds 1% of the change energy). That is
the signature of full fine-tuning. Instruct vs Holo-3.1-0.8B (H Company's computer-use fine-tune of the same base):
433 of 473 tensors changed. The largest change is in the token embeddings (relative norm 1.41), and one direction holds
37% of that change. The vision tower changed too. We report this as measured and do not interpret it further.

**Image inputs work end to end.** Twelve OSWorld screenshots (6 Chrome, 6 LibreOffice Calc, downscaled to 960x540,
552 tokens each with the question) go through the model's own processor. Asked "A if a web browser, B if a
spreadsheet", the A-minus-B logit separates the two apps perfectly (AUC 1.00). Without the image, the same question
gives the same score for every item (AUC 0.50). Activations of the image items are captured like any other
(`33_capture_activations.json`).

## What broke on the real model and was fixed

None of these showed up on the toy models. Each has a regression test in `tests/test_real_model_regressions.py` that
fails on the code before the fix (checked by running the test file against the previous commit).

1. `score_behavior` returned only a pooled mean. It now gives the mean per label and the AUC of the score against a
   0/1 label, so you can see whether the behavior tracks the concept before probing.
2. On a vision-language model without pillow and torchvision installed, `open_model` silently dropped the image
   processor. `model_inventory` now says `image_inputs: unavailable: ...` with the install command, and items with
   images are refused with that reason. New `vision` extra.
3. Image inputs were not wired. They now go through the model's processor (Qwen-VL format), in captures, lenses,
   scoring, generation, target log-probs and every intervention. Image files are hashed into the dataset, and a file
   that changed afterwards is refused. `replay_trajectories` keeps each step's screenshots.
4. `steer` said "effects beat the random band only at incoherent doses or without a monotone dose response" when every
   dose was coherent. It now names the failing condition, says where the effect peaks, and lists doses that lie
   outside every random draw but short of the t bound.
5. A metric averaged over two labels hid a necessary direction (ablation above). New metric option `sign_by_label`,
   and `ablate_direction` and `steer` warn when a pooled metric runs on labelled items.
6. `drop_handle("qwen_base")` failed although every other tool accepts bare names, and its hint was empty.
7. `make_direction` on a dataset without splits failed with an empty hint. It now says the dataset has no splits and
   what to pass.
8. `diff_weights` used an unseeded randomized SVD on large matrices: two runs of the Holo diff gave different 4th to
   8th singular values (up to 5% apart), so the result digest changed. It is now seeded, with oversampling.

Also seen, not a bug: two jobs running torch with all 16 threads on 16 cores slowed each other down several times
over. Run one heavy job at a time on a CPU box.

## Determinism

Rerunning the edit, diff and image stages reproduced the same `result_digest` for every envelope (after fix 8).
`evidence_id` changes between runs because the envelope records timestamps and durations.
