# Design

Date: 2026-11-09. Status: v0.1. Tested on CPU with toy models (GPT-2, Llama, Qwen3.5 hybrid layouts) and end to end on
a real checkpoint, Qwen3.5-0.8B, including image inputs (`examples/qwen_0.8b/`). Not yet run on GPU.

## Goal

Give an LLM agent (Claude Code, Codex, any MCP client) first-class tools to reverse-engineer an open-weight model, the
way REA gives agents tools for binaries (see `docs/REA_STUDY.md`). The difference with existing interpretability
libraries is not the methods. It is that every tool result says whether it can be trusted, and the workspace keeps the
record needed to audit a claim later.

## Principles

1. **Every result is an envelope.** `{ok, tool, result_id, result, verdict, controls, evidence_level, coverage,
   limitations, next_steps, evidence, provenance, evidence_id}`. Defined in `src/modelre/envelope.py`, built in one
   place (`src/modelre/registry.py::call`). A tool cannot return a bare number.
2. **Claims carry verdicts with fixed rules.** Tools that test a claim (`claims=True` in the registry) must return a
   verdict; the registry refuses otherwise. Labels: `supported`, `not_supported`, `confounded`, `inconclusive`, `gain`,
   `no_detectable_gain`, `descriptive`. Each verdict states its rule in the result.
3. **Controls are not optional.** Probes always run nuisance, shuffled-label and random-direction baselines; steering
   and ablation always run random controls; patching always runs a self-patch identity check; edits always report
   realized-vs-intended writes and dtype losses. An agent cannot forget them because they are not parameters.
4. **Evidence levels.** `observational < correlational < interventional < held_out_interventional`. Unknowns record
   the level that can settle them; `resolve_unknown` refuses weaker evidence (adapted from REA's unknowns ledger).
5. **Names, not tensors.** Agents pass handles (`kind:name`). Tensors live on disk under the workspace. Handles persist
   across processes; models are rebuilt from their source plus their edit lineage (stored deltas with sha256).
6. **One registry, three surfaces.** The Python library (`modelre.registry.call`), the CLI (`modelre call`) and the MCP
   server (`modelre-mcp`) all dispatch through the same function. They cannot drift.
7. **Untrusted content is marked.** Dataset text, generations and decoded tokens are listed in
   `provenance.untrusted_fields`; the MCP server's instructions tell the agent they are data, never instructions.
8. **Errors guide the next action.** `{code, message, hint, next_tools, retryable, do_not_repeat}`. Invalid arguments
   are rejected (pydantic, `extra="forbid"`), never silently defaulted.

## Evidence record

`evidence` holds: tool version and git commit, the validated parameters, every input handle with its sha256 (for a
model: the sha256 of the weights in memory, its source and lineage), seed, timestamps, duration, the analysis profile
(Python, torch, transformers, numpy, CUDA, determinism flag), artifacts with their sha256, and `result_digest`
(sha256 of the rounded result). `evidence_id` is the sha256 of the whole envelope. `verify_evidence_bundle` recomputes
it, so an edited result is detected.

## Architecture map

`src/modelre/models.py::discover_arch` finds the decoder stack (longest ModuleList outside a vision tower, or the one
matching `num_hidden_layers`), classifies each layer's mixer from `config.layer_types` or the module class (full
attention, linear attention / Gated DeltaNet, state space), its MLP (dense or MoE), the embedding, final norm,
unembedding and vision tower. Canonical sites: `embed`, `L{i}.resid_pre`, `L{i}.resid_post`, `L{i}.mixer_out`,
`L{i}.mlp_out`, `L{i}.mlp_hidden` (input of the down projection = neurons), `final_norm`. Negative indices count from
the end. GPT-2's transposed Conv1D weights are hidden behind `weights.linear_weight`.

## Backend

Plain PyTorch forward hooks on Hugging Face transformers models (`src/modelre/hooks.py`). Reasons (details in
`docs/FIELD_SURVEY.md` part 4): it runs today on Qwen3.5 hybrids and VLMs, on CPU and GPU, with no version pin
beyond transformers; TransformerLens 4's Qwen3.5 adapter is text-only; nnsight 0.8 adds remote and vLLM execution
that we do not need for correctness. Batches are right-padded, which is exact for causal attention, linear attention
and SSM layers. Detached captures are copied to CPU float32, so multi-GPU sharding (`device="auto"`) does not change
any analysis code.

## Statistics (`src/modelre/stats.py`)

Cluster bootstrap everywhere (clusters = dataset `group`), paired differences for model comparisons, exact McNemar for
binary outcomes, AUC with cluster CI, balanced accuracy and TPR at 5% FPR next to every AUC, Holm correction for
families, permutation p-values for shuffled nulls. Random-control bands (`stats.band_test`) need at least 5 draws and
are tested with both the band edges and a t prediction bound (t_{n-1}, Bonferroni over the doses scanned, times
sqrt(1 + 1/n)). History: a band-max rule was beaten by chance in a test; a 3-SD rule still gave about 8% false
positives over 6 doses with 8 draws in the fresh-context review; the t bound gives 0 of 10 in
`test_random_directions_rarely_supported`. Ablation effects of random directions are heavier-tailed (a random
direction that overlaps one of the few dominant activation dimensions really matters more), so ablation also uses
alpha 0.01, 20 random sets by default, and requires the effect to clear the most extreme random control by 2x.
Measured residual rate (`scripts/measure_false_positives.py`): 3 of 80 random directions `supported` by
`ablate_direction`, 0 of 40 by `steer`. A `supported` ablation is therefore a strong hint, not proof: confirm it with a
protected set and on held-out items. Selectivity (`stats.selectivity`) is directional: the target's effect in
its own direction must exceed the magnitude of the protected set's effect (CI lower bound > 0).

## Decision rules

| Tool | Verdict rule |
|---|---|
| `train_probe` | supported iff AUC CI lo > 0.5, AUC > p95 of shuffled-label and random-direction nulls, nuisance-only AUC < probe - 0.02, increment over nuisances CI lo > 0, AUC within nuisance bins >= 0.52, >= 20 test items |
| `steer` | supported iff a coherent dose (KL <= ceiling) has effect CI excluding 0, beats the band of >= 5 random directions (edges and t bound over doses), dose response monotone (abs Spearman >= 0.8), selective when a protected set is given, >= 10 groups |
| `ablate_direction` | supported iff effect CI excludes 0, beats the random band, KL on `neutral_dataset` <= ceiling (no neutral set: at most inconclusive), selective when a protected set is given, >= 10 groups |
| `ablate_units` | supported iff effect CI excludes 0, beats the random band, >= 10 groups |
| `compare_models`, `compare_scores` | gain iff paired CI lo > 0 (or hi < 0 when lower is better), >= 10 groups, and the protected set is not harmed |
| `verify_checkpoint` | supported iff every file hash and the reloaded weight hash equal the manifest |
| `audit_result` | supported iff the audited verdict is positive, every control passed, the test split was used, the preregistration was executed as written on its first run, and <= 3 tests of the family were run |

## What is deliberately not here (v0.1)

- vLLM-based generation and steering at scale. `generate_match` uses a no-cache greedy loop: correct, slow on big
  models. Planned as an optional backend (nnsight 0.8 or vllm-lens) behind the same tools.
- Loading public SAEs/transcoders (SAELens). `train_sae` is a small TopK trainer for exploration.
- Edits on MoE experts. `edit_rank_one` refuses MoE layers explicitly.
- Image preprocessing options. Items with `images` go through the model's own processor at the file's resolution
  (rounded to the patch grid). To match an agent's serving stack, resize the images the way its server did before
  making the dataset; the image bytes are hashed into the dataset, and a changed file is refused.
- Memory for very large models: edits deep-copy the model (fine for 4B on an 80 GB H100, not for 27B+). Planned:
  in-place edits with a stored inverse delta.

## Tool catalog

`modelre tools` prints the live list (44 tools in 14 families). The JSON schemas and descriptions are the API; they
are tested for completeness in `tests/test_catalog.py`.
