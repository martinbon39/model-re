<h1 align="center">modelre</h1>

<p align="center">
  <b>Interpretability tools for open-weight LLMs, built for AI agents.<br>
  No result comes back without its controls, a verdict and a hash you can audit.</b>
</p>

<p align="center">
  <a href="https://github.com/martinbon39/model-re/actions/workflows/tests.yml"><img src="https://github.com/martinbon39/model-re/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue" alt="python">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="license"></a>
  <img src="https://img.shields.io/badge/MCP-Claude%20Code%20%7C%20Codex-8A2BE2" alt="MCP">
  <a href="https://doi.org/10.5281/zenodo.24061167"><img src="https://img.shields.io/badge/paper-Zenodo-1682D4" alt="paper"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#plug-it-into-your-agent">Agents</a> ·
  <a href="#a-real-model-qwen35-08b-on-a-cpu">Real run</a> ·
  <a href="#how-we-know-it-works">Validation</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="docs/DESIGN.md">Design</a>
</p>

<p align="center"><img src="docs/assets/hero.svg" width="820" alt="The same probe scores AUC 1.000. A bare pipeline reports it as a finding; modelre returns 'confounded' because a length-only baseline scores 1.000 too."></p>

Interpretability produces confident false findings, and agents produce them faster. We learned it the hard way while
studying a computer-use agent that says "done" when it isn't ([paper](https://doi.org/10.5281/zenodo.24061167)):

- A probe for false "done" looked great, until the **step number alone** predicted it better.
- A steering direction looked causal, until a **random direction of the same norm** moved behavior just as much.
- About **fifteen weight edits** moved log-probabilities and never changed a single decision.

modelre turns each of those traps into a control that **always runs**. An agent (Claude Code, Codex, any MCP
client) gets 44 tools to probe, steer, ablate, patch, train SAEs, diff checkpoints, edit and merge weights. Every
call returns a verdict (`supported`, `confounded`, `inconclusive`...), the rule behind it, the controls it passed or
failed, an evidence level, and a sha256 of the whole record. You cannot get the number without its null.

## Quickstart

Python 3.10+, CPU, no model download. About a minute to install, 5 seconds to run:

```bash
git clone https://github.com/martinbon39/model-re && cd model-re
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision   # or your CUDA build
pip install -e ".[mcp]"
python examples/quickstart.py
```

It trains two probes on a toy GPT-2. One label is real (does the sentence end with "paris"). The other is secretly
sentence length. **Both probes score AUC 1.000.** Only one survives:

```text
ends_with_paris: verdict = supported  (evidence level: correlational)
  probe AUC 1.000 [1.000, 1.000] beats nulls and adds +0.368 [+0.190, +0.558] over nuisances
  PASS  beats_shuffled_labels       PASS  beats_random_directions     PASS  beats_nuisance_model
  PASS  increment_over_nuisance_ci_lo   PASS  within_strata_auc   PASS  p_floor_ok   PASS  held_out_split

long_sentence: verdict = confounded  (evidence level: correlational)
  nuisance-only AUC 1.000 vs probe 1.000; increment of probe over nuisances +0.000 CI [+0.000, +0.000]
  PASS  beats_shuffled_labels       PASS  beats_random_directions     FAIL  beats_nuisance_model
  FAIL  increment_over_nuisance_ci_lo   PASS  within_strata_auc   PASS  p_floor_ok   PASS  held_out_split
```

(Output regrouped onto fewer lines here; the script prints one control per line and the evidence id of each result.)

## Plug it into your agent

```bash
pip install -e ".[mcp,vision]"                                          # vision: image inputs for VLMs
claude mcp add modelre -- modelre-mcp --workspace "$PWD/.modelre"      # Claude Code
codex mcp add modelre -- modelre-mcp --workspace "$PWD/.modelre"       # Codex
```

Any other MCP client takes the standard config:

```json
{ "mcpServers": { "modelre": { "command": "modelre-mcp", "args": ["--workspace", "/abs/path/.modelre"] } } }
```

Then ask: *"Open Qwen/Qwen3.5-0.8B and find out whether it represents the truth of the statements in cities.jsonl.
Use the investigate-model skill."* Handles (`model:qwen`, `acts:cities_last`) persist in the workspace, so a long
investigation survives restarts, and the ledger keeps every result.

Eight skills ship with it, in `.claude/skills/` (Claude Code) and mirrored in `.agents/skills/` (Codex and others).
The test suite fails if a skill names a tool, parameter or result key that does not exist, so a renamed tool breaks
the build instead of misleading an agent.

| Skill | Use it to |
|---|---|
| `investigate-model` | start here: open, map, pick the recipe |
| `find-direction` | find a direction for a concept with probes and their baselines |
| `prove-causal` | test a direction with steering and ablation against random controls |
| `diff-checkpoints` | find what changed between a base model and a fine-tune, merge or edit |
| `edit-weights` | compile a hypothesis into the weights and check it held |
| `audit-claim` | check a result against its preregistration, held-out use and the number of tests run |
| `replay-agent` | rebuild what an agent saw at each step (text and screenshots) and probe its decisions |
| `interp-guardrails` | the list of traps, each with the lesson it comes from |

<details>
<summary><b>Use it as a CLI or a Python library</b></summary>

```bash
modelre tools                                  # the catalog
modelre schema steer                           # description and JSON schema of one tool
modelre call open_model '{"source": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17", "allow_download": true, "name": "qwen"}'
modelre ledger                                 # recent results
```

```python
import modelre
from modelre.registry import call
from modelre.workspace import Workspace

modelre.load_tools()
ws = Workspace(".modelre")
env = call(ws, "open_model", {"source": "Qwen/Qwen3.5-0.8B", "allow_download": True, "name": "qwen"})
print(env["result"]["layer_pattern"])          # LLLALLLALLLALLLALLLALLLA (Gated DeltaNet and attention)
```

</details>

## What's in the box

| Family | Tools |
|---|---|
| models, session | `open_model`, `model_inventory`, `list_handles`, `drop_handle`, `list_tools` |
| data | `make_dataset`, `replay_trajectories`, `split_dataset`, `dataset_info` |
| capture, lens | `capture_activations`, `import_activations`, `logit_lens` |
| probes, directions | `train_probe`, `probe_sweep`, `make_direction`, `compare_directions` |
| causal | `steer`, `ablate_direction`, `ablate_units`, `patch_activations`, `attribution_patching` |
| neurons, SAE | `top_activating`, `unit_logit_attribution`, `token_scan`, `train_sae`, `sae_features` |
| weights, edits | `diff_weights`, `edit_rank_one` (plain, ROME-style, AlphaEdit), `orthogonalize_direction`, `merge_models` (linear, task arithmetic, TIES, SLERP), `save_model`, `verify_checkpoint` |
| evaluation | `score_behavior`, `compare_models`, `compare_scores`, `power_check` |
| rigor | `preregister`, `audit_result`, `list_results`, `export_evidence_bundle`, `verify_evidence_bundle`, `record_unknown`, `resolve_unknown`, `list_unknowns` |

Works on dense transformers (GPT-2, Llama-style), hybrids of linear attention and attention (Qwen3.5, Holo-3.1)
and vision-language models (Qwen3.5 family, with image inputs). Sites are named the same way on all of them:
`embed`, `L{i}.resid_pre`, `L{i}.resid_post`, `L{i}.mixer_out`, `L{i}.mlp_out`, `L{i}.mlp_hidden`, `final_norm`.

### Controls you don't have to ask for

- **Probes:** nuisance baselines (token count, read position, every numeric `meta` field such as a step index),
  shuffled labels, random directions, AUC within bins of the strongest nuisance, a held-out split.
- **Steering:** random directions at the same doses (band edges and a t prediction bound corrected over doses), dose
  response, next-token KL on neutral text, selectivity on a protected set.
- **Ablation:** 20 random directions by default, a 2x margin over the most extreme one, KL on neutral text.
- **Comparisons:** paired cluster bootstrap, exact McNemar for binary metrics, at least 10 independent groups before
  any `supported` or `gain`, a harm check on a protected set.
- **Edits:** realized against intended write, drift on preserved keys, dtype losses. **Checkpoints:** exact hashes
  of files and reloaded weights.
- **Every intervention checks that its hook actually fired.** Inputs that would silently give wrong numbers are
  refused: multi-token words in next-token metrics, items longer than the context budget, image items on a model
  without an image processor, image files that changed since the dataset was made.

## A real model: Qwen3.5-0.8B on a CPU

[examples/qwen_0.8b/](examples/qwen_0.8b/) runs a full investigation through the same calls an agent makes:
does Qwen3.5-0.8B represent whether "The city of Lodz is in Poland." is true, and does it *use* that
representation? Data: the cities set of Geometry of Truth (Marks and Tegmark, 2023), pinned by sha256, 200 cities
each once true and once false, split by city. Every number below is committed in `examples/qwen_0.8b/outputs/`.

| Question | Tool | Verdict | Numbers |
|---|---|---|---|
| logit(true) − logit(false) separates true from false statements | `score_behavior` | `descriptive` | AUC 0.97 [0.95, 0.98] |
| Same on negated statements ("is not in") | `score_behavior` | `descriptive` | AUC 0.64 [0.56, 0.71] |
| Truth is linearly decodable at L10.resid_post (test split) | `train_probe` | **`supported`** | AUC 0.99 [0.97, 1.00]; nuisance-only 0.39; random directions p95 0.84 |
| Same direction for affirmative and negated statements? | `compare_directions` | `descriptive` | cos −0.01 (chance p99 0.08) |
| Adding the direction makes the model say "true" | `steer` | `inconclusive` | z 8.1 vs random 5.2 at dose +0.25, but dose response bends (Spearman 0.77 < 0.8) |
| Removing it, metric pooled over labels | `ablate_direction` | **`not_supported`** | effect +0.10; random band [−0.26, +0.20] |
| Removing it, margin toward each label | `ablate_direction` | **`supported`** | effect −0.18 [−0.22, −0.15]; random band [−0.02, +0.03]; KL 0.028 |
| Rank-one AlphaEdit "Paris is in Italy" | `edit_rank_one` → `compare_models` | **`gain`** | log p(" Italy") +1.75 [+1.07, +2.60] nats on 12 held-out paraphrases; 20 other cities −0.04 [−0.12, +0.03] |
| …but does the generated answer say Italy? | `compare_models` | **`no_detectable_gain`** | 0.00 → 0.00 of paraphrases |
| Base vs instruct weights | `diff_weights` | `descriptive` | 303/473 tensors changed; largest L12.mlp.up_proj |
| Screenshots: browser vs spreadsheet, 12 images | `score_behavior` | `descriptive` | AUC 1.00 with the image, 0.50 without |

Look at the edit: log-probabilities move by 1.75 nats and the model still never *says* Italy. That is exactly the
trap from our paper, caught by default. The negatives are part of the result; the
[walkthrough](examples/qwen_0.8b/WALKTHROUGH.md) explains each verdict and what to run next. The script took
15.5 minutes on 16 CPU cores, about 15 GB of RAM at peak.

## What a result looks like

Every tool returns the same envelope. `evidence_id` is the sha256 of the whole envelope, so an edited result is
detected by `verify_evidence_bundle`.

<details>
<summary><b>The truth probe above, as an agent receives it</b> (<code>examples/qwen_0.8b/outputs/12_train_probe.json</code>, trimmed)</summary>

```json
{
 "ok": true,
 "tool": "train_probe",
 "result": {
  "probe_metrics": { "auc": 0.9925, "lo": 0.973125, "hi": 1.0, "balanced_acc": 0.975 },
  "nuisance_auc": 0.389688,
  "random_direction_auc": { "mean": 0.648063, "p95": 0.837125, "n": 50 },
  "n_test": 80,
  "n_test_clusters": 40,
  "direction": "direction:truth"
 },
 "verdict": {
  "label": "supported",
  "rule": "supported iff test AUC lower bound > 0.5, AUC > p95 of shuffled-label and random-direction nulls, ...",
  "reasons": ["probe AUC 0.993 [0.973, 1.000] beats nulls and adds +0.603 [+0.527, +0.684] over nuisances"]
 },
 "controls": [
  { "name": "beats_shuffled_labels", "value": 0.9925, "threshold": 0.615812, "passed": true },
  { "name": "beats_random_directions", "value": 0.9925, "threshold": 0.837125, "passed": true },
  { "name": "beats_nuisance_model", "value": 0.9925, "threshold": 0.389688, "passed": true,
    "detail": "nuisances: ['n_chars', 'n_tokens', 'read_pos']" },
  "... 4 more"
 ],
 "evidence_level": "correlational",
 "limitations": ["a decodable direction need not be used by the model: test it with steer / ablate_direction"],
 "next_steps": [
  { "tool": "steer", "why": "dose-response along direction:truth with random controls" },
  { "tool": "ablate_direction", "why": "remove direction:truth and measure behavior and selectivity" }
 ],
 "evidence": {
  "inputs": {
   "acts": { "handle": "acts:cities_last", "sha256": "3ea80c7696365743738c8e5d877918666bc3438f6b79f161322cb6fd39cdbf6d" },
   "dataset": { "handle": "dataset:cities", "sha256": "e6b4b5904608e44a14285ec1debcb7e6f09d03340ee7b5a1f9d38e8b5d8969db" }
  },
  "seed": 0,
  "profile": { "python": "3.12.15", "torch": "2.15.0+cpu", "transformers": "5.22.2", "numpy": "2.5.4" },
  "result_digest": "05c4a8bf78e5eb1ee9490bb95e9ac13517004d2878dff1973c4e141c03fcad34"
 },
 "evidence_id": "df83aa4ef344e08f763b65e86be3bd00b0ec20b5427f62ec07d6beb0e810c9e3"
}
```

</details>

| Evidence level (weakest to strongest) | Comes from |
|---|---|
| `observational` | looking: inventories, lenses, top activations |
| `correlational` | a probe or a correlation |
| `interventional` | steering, ablation, an edit |
| `held_out_interventional` | an intervention measured on a held-out split |

Verdicts: `supported`, `not_supported`, `confounded`, `inconclusive`, `gain`, `no_detectable_gain`, `descriptive`.
The exact rule for each is in [docs/DESIGN.md](docs/DESIGN.md#decision-rules). Errors are structured too:
`{code, message, hint, next_tools, retryable, do_not_repeat}`, so an agent knows whether to retry.

## How we know it works

- **Planted mechanisms.** 119 tests (`pytest -q`, CPU, offline, about 75 s). A mechanism is written into a toy Llama
  and a toy Qwen3.5 hybrid with raw torch, no modelre code. The tools must find the edited tensor, recover the
  direction by probing, name the trigger token from the weight diff alone, and show a dose response and an ablation
  effect beyond random bands. Fake effects must be rejected: 10 random directions over 6 doses are never
  `supported`, a length-defined label is `confounded`, score noise gives `no_detectable_gain`.
- **A measured false-positive rate** (`scripts/measure_false_positives.py --n-ablate 80 --n-steer 40`): 3 of 80
  random directions get `supported` from `ablate_direction`, 0 of 40 from `steer`. So a supported ablation is a strong hint, not proof:
  confirm it on held-out items with a protected set.
- **A real model.** The Qwen3.5-0.8B run above found eight problems toy models never showed. Each is fixed with a
  regression test in `tests/test_real_model_regressions.py`.
- **Fresh agents can use it.** In `evals/agent_usability/`, a new Claude session with only the MCP server and the
  skills gets a mystery checkpoint with one planted mechanism and must find it: 3 of 3 runs passed after the review
  fixes (1 Opus 5.5, 2 Sonnet 5.5; 38 to 78 s, $0.26 to $0.83 per run), before the last tightening of the ablation
  rule (alpha 0.01, 2x margin). Earlier runs, failures included, are in
  [RESULTS.md](evals/agent_usability/RESULTS.md).
- **Blind replication.** Fresh Claude sessions given only a prose spec reproduced two analyses from our hackathon
  to 1e-6, in 3 of 4 runs ([docs/ASTRA_BENCH.md](docs/ASTRA_BENCH.md)). The fourth rounded two baselines.
- **Independent review.** Two fresh-context code reviews found 9 issues (two high: a random direction could pass
  with few random controls, and ablation had no coherence gate). All are fixed with tests
  ([docs/DEVELOPMENT_NOTES.md](docs/DEVELOPMENT_NOTES.md)).
- **78 lessons, one control each.** [docs/LESSONS.md](docs/LESSONS.md) lists every methodological mistake from our
  study, cited to the line, with the control that now enforces it.

## Limitations

A `supported` verdict means "passed every control we know how to run", not "true". Also:

- **CPU only so far.** Multi-GPU loading (`device="auto"`) is implemented and untested. The largest model run end
  to end is 0.85B parameters.
- **Residual false positives.** 3/80 random directions pass `ablate_direction` (above). The rules also cost power:
  on Qwen, a truth direction that moves the answer 8 standard deviations beyond random directions is still
  `inconclusive` because its dose response bends at large doses.
- **Slow generation.** `generate_match` runs a greedy loop without a KV cache: fine for short answers on small
  models, slow beyond that. A vLLM or nnsight backend is planned.
- **Small agent evaluation.** 3 to 4 runs per configuration, toy models, and every mystery checkpoint has a planted
  mechanism (no negative case yet).
- **Not built in:** loading public SAEs or transcoders (SAELens), edits on MoE experts (MoE layers are detected and
  refused), in-place edits for models larger than about 27B (edits copy the model), image preprocessing options.
- **Envelopes contain absolute paths** of artifacts on your machine. Check them before sharing a bundle.
- **Not tested:** Windows and macOS, Python 3.13+, MoE models, layouts other than GPT-2, Llama and Qwen3.5.

## How it relates to other tools

[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens),
[nnsight](https://github.com/ndif-team/nnsight), [pyvene](https://github.com/stanfordnlp/pyvene) and
[SAELens](https://github.com/decoderesearch/SAELens) give you the methods, with more depth and scale. modelre does
not compete with them on methods. It is the audit layer: it wraps methods behind controls and an evidence record so
that an agent's claims can be checked. The agent interface (one envelope with evidence and limitations, evidence
ids, a ledger of open questions, untrusted-content marking) comes from [REA](https://github.com/morluto/rea),
reverse-engineering tools for agents on binaries and apps. [docs/FIELD_SURVEY.md](docs/FIELD_SURVEY.md) compares
modelre with seven existing interpretability MCP servers.

## Documents

- [docs/DESIGN.md](docs/DESIGN.md): envelope, evidence levels, decision rules, backend choice, what is left out.
- [docs/LESSONS.md](docs/LESSONS.md): what went wrong in our own study, and which control enforces each lesson.
- [docs/FIELD_SURVEY.md](docs/FIELD_SURVEY.md): methods and software as of November 2026, and where modelre sits.
- [docs/REA_STUDY.md](docs/REA_STUDY.md): what we took from REA.
- [docs/ASTRA_BENCH.md](docs/ASTRA_BENCH.md): can a Claude session reproduce an AI research agent's numbers?
- [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md),
  [AGENTS.md](AGENTS.md) (for agents working on this repository).

Found a verdict that is wrong? That is the most useful bug report there is:
[open a "false finding" issue](https://github.com/martinbon39/model-re/issues/new?template=false_finding.md).

## Citation

modelre came out of the study below. If you use it, please cite the paper:

```bibtex
@misc{jouannet2026cogito,
  title     = {Cogito, Ergo Feci: False Success, the Limits of Weight Surgery, and What an External Verifier Catches in a Computer-Use Agent},
  author    = {Jouannet, {\'E}mile and Boukhedenna, Souad and Bonan, Martin},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24061167},
  url       = {https://doi.org/10.5281/zenodo.24061167}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
