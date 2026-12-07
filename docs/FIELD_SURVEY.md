# Field survey: interpretability methods, software and agent servers

Date: 2026-11-09

Sources: two research passes (methods, software), merged here. Every URL and arXiv id keeps the date the pass gave. Items marked "unverified" were not confirmed from a primary source. The modelre column in Part 3 was filled by reading `src/modelre/`, not from the parts.

## Executive summary

1. Methods are mature but fragile. Each method has a known way to mislead: lenses can be blind, probes can memorise, patching can hit a dormant pathway, steering varies per input, SAE features change with the seed.
2. For every method family the literature names controls (random baselines, held-out splits, dose sweeps, causal follow-ups). Part 1 lists them with the fields a result must report.
3. No dedicated interpretability method paper was found for Gated DeltaNet or Qwen3.5 hybrids, or for computer-use agent internals (unverified absence).
4. Libraries are plentiful. TransformerLens 4.3.0 (2026-10-23) and nnsight 0.8.2 (2026-11-02) are the two main backends. nnterp names modules of hybrids.
5. vLLM capture and steering tools exist (vllm-lens, vLLM-Hook, nnsight VLLM, TL RemoteBridge) but each pins a different vLLM version.
6. Interpretability MCP servers exist but are small, Apple-Silicon only, or tutorial grade. None found combines hybrid architectures, weight edits and an evidence schema.
7. Closest in spirit: openinterp-mcp (mandatory causality verdict) and interp-playground (random-direction control). Both are tiny.
8. The best published agent design is Anthropic auditing-agents (AuditBench, arXiv 2602.22755), but its task is auditing quirks and it has no license file.
9. AuditBench found that tools good alone did not reliably help the agent. Caveats must travel with each result.
10. modelre (44 tools, HF forward hooks, Apache-2.0) puts controls, verdict, limitations and a hashed evidence id in every result, with preregistration audits and weight tools.
11. modelre is early (version 0.1.0). Its tests use tiny random models. It has no SAE loading, no circuit tracing, no vLLM path and no remote execution.
12. Backend decision: stay on plain HF hooks now. Add nnsight, TransformerLens or vllm-lens only when a trigger in Part 4 is met.

## Part 1. Methods

### 1.1 Logit lens, tuned lens, Patchscopes, SelfIE

- Measures: what token distribution a mid-layer residual would produce if decoded now. Logit lens reuses the unembedding. Tuned lens (arXiv 2303.08112, 03/2023) trains one affine translator per layer to remove the basis mismatch.
- Patchscopes (arXiv 2401.06102, 01/2024) generalises this. It patches a hidden state into a different prompt and lets the model describe it. SelfIE (arXiv 2403.10949, 03/2024) does the same idea with an interpretation prompt.
- Protocol: pick layer and position, decode, compare with the final-layer output (KL, top-k overlap). For Patchscopes also choose a target prompt and a target layer, then score the description.
- Failure mode: the lens can be blind. "Steerable but Not Decodable" (arXiv 2604.02608, 04/2026) finds function vectors that steer well while no layer decodes the answer through the logit lens. A diagonal tuned lens fixed 1 of 14 such cases. Reverse case (decodable, not steerable) was rare (3 of 72).
- Failure mode: a decoded token shows what the state correlates with, not what the model uses. Early layers are poorly decoded by the raw logit lens, which is the reason tuned lens exists. Modern-model extensions exist (LogitLens4LLMs, arXiv 2503.11667, 02/2025; quality not assessed).
- Patchscopes and SelfIE outputs are generated text. They can reflect the decoder model's priors or hallucinate. Their faithfulness limits are not quantified in the sources I fetched (unverified).
- Cost: logit lens is free. Tuned lens needs a short training run per layer (cheap, hours on one GPU at most; exact figure unverified). Patchscopes needs one forward pass per (layer, position, prompt).

Controls a tool must enforce
- Report the lens variant, layer, position, and the final-layer reference distribution.
- Run a shuffled-state control: decode a state from a different prompt or position. Report how often the same top token appears.
- For Patchscopes: run the same target prompt with a random or mean activation patched in. Compare description scores.
- Never present "not decodable" as "not represented". Pair with a causal test (steering or patching).

What the result must report
- Lens type, translator training data, layer, position, top-k with probabilities, KL to final output, number of prompts, control scores, and the sentence "decoding is correlational".

### 1.2 Linear probes, representation engineering

- Measures: whether a property is linearly readable from activations. Representation engineering (RepE, arXiv 2310.01405, 10/2023) uses such directions for reading and control.
- Standard protocol: fixed train/validation/test split by prompt or by source (not by token), regularisation chosen on validation, report accuracy and AUC with CIs.
- Hewitt and Liang (arXiv 1909.03368, 09/2019) introduced control tasks and selectivity: probe accuracy minus accuracy on a task with random labels per word type. A high-capacity probe can memorise. The review "Probing Classifiers: Promises, Shortcomings, and Advances" (arXiv 2102.12452, 02/2021) covers the causal gap.
- Probe is not mechanism. A probe finds readable information, not information the model uses. Example in a 2026 state-space study: the probe-selected units were not uniquely causal; a nearly disjoint set matched the ablation effect (arXiv 2606.00930, 05/2026).
- Confounds: position, prompt length, token identity, dataset artefacts, label leakage between near-duplicate prompts. AUC hides calibration and prevalence problems (general statistical point, no single source fetched).
- Out-of-distribution test is the honest bar. DeepMind's SAE negative-results post found linear probes beat SAE-based probes on out-of-distribution harmful-intent detection (LessWrong/Alignment Forum, 03/2025, post id 4uXCAJNuPKtKBsi28).
- Sparse probing study: SAE features did not consistently beat baseline probes under data scarcity, imbalance, noise, covariate shift (arXiv 2502.16681, 02/2025).
- Cost: seconds to minutes per probe. Cheapest method in the kit, so it must carry the strictest controls.

Controls a tool must enforce
- Split by source document or task instance. Reject token-level random splits.
- Control task (random labels) and selectivity. Shuffled-label and random-feature baselines.
- Baselines that use no activations: length, position, token-count, bag-of-words.
- Layer-0 / embedding-only probe to expose lexical shortcuts.
- Out-of-distribution held-out set when one exists. Otherwise flag "in-distribution only".
- A causal follow-up (ablate or steer along the probe direction) before any claim of "used by the model".

What the result must report
- Split rule and sizes, class balance, accuracy and AUC with bootstrap CI, selectivity, non-activation baselines, layer sweep (not only the best layer), and the number of layers and hyperparameters tried.

### 1.3 Activation patching, causal tracing, attribution patching, path patching

- Measures: causal effect of replacing a component's activation (clean to corrupted or the reverse) on a metric.
- Best practice sources: Zhang and Nanda (arXiv 2309.16042, 09/2023) on metrics and methods. Heimersheim and Nanda "How to use and interpret activation patching" (arXiv 2404.15255, 04/2024) on interpretation and metric pitfalls. The abstracts only confirm scope. Details are in full texts (not read).
- Attribution patching (AtP, arXiv 2310.10348, 10/2023) is a gradient approximation. AtP* (arXiv 2403.00745, 03/2024) fixes two classes of false-negative failure modes and bounds the residual false-negative probability.
- AtP can still lie. "When Attribution Patching Lies" (arXiv 2606.09899, 06/2026) blames downstream non-linearities and offers a reliability score and a Hessian-vector correction. A 10/2026 paper proposes correction with a few exact measurements (arXiv 2610.27393; abstract not read).
- Proxy reliability varies by model. In a vision-language-action study, attribution patching tracked activation patching on GR00T N1.7 but not on pi0.5 (arXiv 2610.10178, 10/2026).
- Subspace patching illusion (Makelov et al., arXiv 2311.17030, 11/2023): a patch can change the output through a dormant parallel pathway, so the patched subspace need not hold the feature. Success of an intervention does not prove localisation. A reply disputes parts of the earlier BERT illusion paper (arXiv 2401.12631, 01/2024).
- Circuits are not unique. "A Circuit, Not The Circuit" (arXiv 2606.00930, 05/2026) shows near-disjoint sets matching ablation effects in Mamba-2.
- Cost: exact patching is one forward pass per component and prompt pair (linear in components). AtP is about one backward pass. AtP* is a small multiple of that.

Controls a tool must enforce
- State the corruption type (noise, counterfactual prompt, mean, resample). Report results for at least two when feasible, since conclusions change with corruption.
- Report both denoising and noising directions and the normalised metric (logit difference or probability, with its baseline values).
- Random-component and random-subspace patch baselines. Same-norm random vector baseline for subspace patches.
- For attribution patching: verify top-k components with exact patching before reporting. Report the AtP* check or a reliability flag.
- Many prompt pairs, not one. Report the distribution of effects, not only the mean.
- Mark any subspace result "behavioural effect only" unless a faithfulness test passes.

What the result must report
- Corruption method, metric and its clean/corrupt reference values, number of prompt pairs, per-component effect with CI, exact-vs-approximate status, random baselines, and the illusion warning for subspace claims.

### 1.4 Steering, dose response, directional ablation

- Measures: whether adding or removing a direction changes behaviour. Methods: ActAdd (id unverified, 2023), CAA (arXiv 2312.06681, 12/2023), mean-centring (arXiv 2312.03813, 12/2023), directional ablation and weight orthogonalization of the refusal direction (Arditi et al., arXiv 2406.11717, 06/2024).
- Protocol: build direction from contrast pairs, add at a layer with coefficient alpha, sweep alpha, judge behaviour change and fluency.
- Reliability is poor. Braun et al. (arXiv 2407.12404, 07/2024): effect varies a lot per input, fragile off-distribution. Tan et al. (arXiv 2505.22637, 05/2025): effect is unreliable, and cosine agreement of training differences and class separation predict success. A 2026 follow-up gives geometric predictors (arXiv 2602.17881, 02/2026; abstract not read).
- Evaluation: AxBench (arXiv 2501.17148, 01/2025) found simple baselines beat SAE features for steering. Details beyond the title come from my recall (prompting and fine-tuning style baselines won), so treat as unverified.
- Side effects are real. "Activation Steering Induces Emergent Misalignment" (arXiv 2606.08682, 06/2026; abstract not read). Steering can also fail to generalise for chain-of-thought faithfulness (arXiv 2607.29062, 07/2026; not read).
- Narrow fine-tuning leaves activation-difference traces that steering can reproduce (arXiv 2510.13900, 10/2025). Mixing pretraining data into the fine-tune largely removes them.
- Cost: one forward pass per alpha per prompt for evaluation. Building the vector is one pass over contrast pairs.

Controls a tool must enforce
- Dose response: at least 5 alpha values including zero and negative. Report the monotonic region and the point where fluency breaks.
- Random-direction baseline with matched norm, many draws (for example 20). Report where the target direction sits in that null.
- Orthogonal-to-direction and shuffled-pair-label directions.
- Held-out prompts for evaluation, disjoint from the pairs that built the vector.
- Side-effect panel: perplexity or fluency, an unrelated capability set, and a safety set.
- A prompting baseline for the same concept (AxBench lesson).
- For ablation or orthogonalization: report the same ablation of a random direction and the capability delta.

What the result must report
- Layer, alpha grid, direction construction data and size, judge and its agreement with humans, effect with CI per alpha, random null, side-effect numbers, per-input variance.

### 1.5 Sparse dictionaries: SAEs, transcoders, crosscoders, attribution graphs

- SAE variants: TopK (arXiv 2406.04093, 06/2024), JumpReLU (arXiv 2407.14435, 07/2024), BatchTopK (arXiv 2412.06410, 12/2024), Matryoshka (arXiv 2503.17547, 03/2025). Open SAEs: Gemma Scope (arXiv 2408.05147, 08/2024).
- Transcoders approximate MLPs and give feature circuits (arXiv 2406.11944, 06/2024). Attribution graphs from "On the Biology of a Large Language Model" (Anthropic, 2025, https://transformer-circuits.pub/2025/attribution-graphs/biology.html) use a replacement model.
- Biology paper limits (fetched text and summaries): useful insight on roughly a quarter of prompts, graphs are hypotheses about a replacement model, supernodes are grouped by hand, hours of human analysis per example. Perturbation tests are required to confirm.
- Seed instability: SAEs with different seeds share only about 30% of features at 131K latents on Llama 3 8B (arXiv 2501.16615, 01/2025). TopK was more seed dependent. Features are a decomposition, not a complete list.
- Evaluation: SAEBench (arXiv 2503.09532, 03/2025), more than 200 SAEs, 8 metrics. Proxy metric gains do not reliably transfer to practical tasks. Matryoshka scores lower on proxies but wins on disentanglement.
- Negative results: DeepMind team deprioritised fundamental SAE research after SAEs lost to linear probes out of distribution (03/2025, see Section 2). Open Problems review: arXiv 2501.16496, 01/2025. Feature-consistency position paper: arXiv 2505.20254, 05/2025.
- Crosscoders and model diffing: standard L1 crosscoders misattribute concepts as chat-specific because of training-loss artefacts. Latent Scaling flags them and a BatchTopK crosscoder reduces them (arXiv 2504.02922, 04/2025). Later work: Delta-Crosscoder for narrow fine-tunes (arXiv 2603.04426, 02/2026), cross-architecture diffing (arXiv 2602.11729, 02/2026), MoE vs dense (arXiv 2603.05805, 03/2026). I did not read these abstracts.
- Cost: SAE training is the expensive step (many GPU days at scale; exact numbers unverified). Using a pretrained SAE is one forward pass plus encoder.

Controls a tool must enforce
- Report reconstruction loss recovered (spliced-in cross-entropy) and L0 for the exact SAE. Compare with a mean-ablation and a zero-ablation floor.
- Random or untrained-SAE baseline and a probe baseline for any "feature X encodes Y" claim.
- Seed or second-SAE replication check for key features, or a flag "single SAE only".
- Feature claims need top-activating examples across the whole activation range (not only the top), plus an intervention (steer or ablate) with a random-feature control.
- For crosscoder diffing: Latent Scaling or equivalent, and base-model-present check for each "new" latent.
- For attribution graphs: perturbation validation of at least the key edges, and the replacement-model error (unexplained fraction) printed.

What the result must report
- SAE identity (model, layer, width, L0, source), loss recovered, feature id with explanation and its detection score, seed status, intervention effect with random-feature null, and unexplained error mass.

### 1.6 Weight-space methods

- Task vectors and arithmetic (arXiv 2212.04089, 12/2022), TIES (arXiv 2306.01708, 06/2023), DARE (arXiv 2311.03099, 11/2023), Model Breadcrumbs (arXiv 2312.06795, 12/2023). SLERP has no single paper I verified (unverified).
- Measures: what a fine-tune changed (delta weights), and whether a delta transfers or composes. LoRA delta SVD checks rank structure. "LoRA vs Full Fine-tuning: An Illusion of Equivalence" (arXiv 2410.21228, 10/2024) shows LoRA and full fine-tuning can have different weight structure at equal accuracy (abstract not read in full).
- Knowledge editing: ROME (arXiv 2202.05262, 02/2022), MEMIT (arXiv 2210.07229, 10/2022), AlphaEdit with null-space projection (arXiv 2410.02355, 10/2024). A reproducibility study of AlphaEdit exists (arXiv 2606.26783, 06/2026; abstract not read).
- Sequential editing collapses. See "Model Editing at Scale leads to Gradual and Catastrophic Forgetting" (arXiv 2401.07453, 01/2024), "Rebuilding ROME" (arXiv 2403.07175, 03/2024), and a spectral account (arXiv 2601.11042, 01/2026). Editing evaluation also needs ripple-effect tests (arXiv 2307.12976, 07/2023).
- Localisation versus editing disagree. The subspace illusion paper links this to rank-1 fact editing (arXiv 2311.17030).
- 2026 weight-space programming (WSP), very new, preprints from 11/2026, not peer reviewed: agents edit weights directly. One study used 16 trajectories on Qwen3.5-0.8B and 9B, gains up to 29.45 points on MATH-500 from 1,023 parameters, 6 of 16 trajectories kept the original weights because gains were not validated (arXiv 2611.09382, 11/2026). Another study found an LLM reading raw weights did local arithmetic plus dataset priors, with memorisation checks by label permutation (arXiv 2611.08070, 11/2026). Others (2611.07319, 2611.09271, 2611.05341) were seen by title only.
- Cost: merging and delta SVD are minutes on CPU or one GPU. Editing is minutes to hours. Evaluation dominates cost.

Controls a tool must enforce
- Random-delta and same-norm shuffled-delta baselines for any "this delta carries X" claim.
- Held-out split for edit selection versus edit evaluation (WSP papers differ on this). Never select and report on the same set.
- Locality and capability regression: unrelated facts, general benchmarks, perplexity.
- Sequential-edit curve if more than one edit. Report the count at which damage starts.
- Merge: report interpolation curve and the single-parent baselines. Verify weights by hash when rebuilding a checkpoint.

What the result must report
- Edited parameter set and count, selection data, evaluation data (disjoint), efficacy, generalisation, locality, capability deltas with paired CI, number of trajectories attempted including failures and reverts.

### 1.7 Automated interpretability agents and auditing

- MAIA (arXiv 2404.14394, 04/2024) is an agent with experiment tools for vision models. Anthropic's auditing agents (blog 07/2025, https://alignment.anthropic.com/2025/automated-auditing): investigator agent found the root cause in about 10 to 13% of runs, and 42% when a super-agent aggregated many investigations. Failures were early hypothesis fixation and ignoring pretraining data. Earlier auditing game: arXiv 2503.10965, 03/2025.
- AuditBench (arXiv 2602.22755, 02/2026): 56 models with 14 hidden behaviours. Tools that did well standalone did not reliably help the agent (tool-to-agent gap). Black-box tools worked best. Scaffolded calls to auxiliary models that generate diverse prompts were most useful.
- "Pitfalls in Evaluating Interpretability Agents" (arXiv 2603.20101, 03/2026): replication against human explanations is weak because references are subjective or incomplete, the process is hidden, and memorisation can fake discovery. It proposes an unsupervised intrinsic test based on functional interchangeability of components.
- Narrow fine-tuning paper (arXiv 2510.13900) built an agent that identifies the fine-tuning domain with and without an activation-difference tool, a clean agent ablation design.
- Implication for the toolkit: tools must be evaluated inside the agent loop, not only alone. The agent can be fooled by tool output without caveats, so the caveats must travel with the result.

Controls a tool must enforce
- Blind and counterfactual evaluation: planted behaviours the agent cannot have memorised.
- Run each task multiple times. Report the single-run rate and the aggregate rate separately.
- Tool-ablation arms: black-box only, plus the tool, plus all tools.
- Log hypothesis, test, and result for each step so the process is auditable.

What the result must report
- Success rate per arm with CIs and number of runs, planted ground truth, tool calls used, and any claim the agent made that no tool output supported.

### 1.8 Statistics and reproducibility standards

- Use paired comparisons on the same items: paired bootstrap CI of the difference, McNemar test for binary outcomes (textbook methods, no single source). Report effect size with CI, not only p.
- Cluster by episode, prompt, or task when items are not independent (the repository's own replay study uses an episode-cluster bootstrap; see the paper, https://doi.org/10.5281/zenodo.24061167).
- Preregister the criterion and the analysis before reading results. State what was seen before registration. The same repository applies "claim a gain only if the lower paired 95% CI bound is above 0".
- Correct or at least disclose multiple comparisons: count layers, positions, alphas, and features tried (forking paths). Layer sweeps and "best layer" reporting inflate results.
- Seeds: report seed variance for training-based methods. SAE seed overlap about 30% (arXiv 2501.16615) is the cautionary example. Steering variance per input (arXiv 2407.12404) is another.
- Held-out evaluation separate from the data used to choose method, layer, or coefficient. Weight-space programming papers rely on full held-out evaluations (arXiv 2611.09382).
- Proxy metrics do not predict downstream value (SAEBench, arXiv 2503.09532). Downstream tasks against strong simple baselines are the standard (arXiv 2502.16681).
- Replication studies exist (AlphaEdit reproducibility, arXiv 2606.26783). Systematic reproducibility critiques of interp as a field: unverified, none fetched.

Controls a tool must enforce
- Auto-compute paired bootstrap CI and, for binary outcomes, McNemar with exact p. Refuse "significant" wording when the CI includes 0.
- Count and display the number of hypotheses tested. Apply or flag correction.
- Require a split declaration (selection set vs evaluation set).

What the result must report
- n, unit of resampling, effect, CI, test, seeds, number of comparisons, and which choices were made on which data.

### 1.9 Linear-attention, state-space, hybrid models, VLMs and computer-use agents

- Mamba: causal tracing and editing transfer partly (arXiv 2404.03646, 04/2024), IOI circuit study (arXiv 2407.14008, 07/2024), primacy and recency (arXiv 2506.15156, 06/2025), recall scaling (arXiv 2609.07681, 09/2026). SAE comparison with Pythia: 99.98% feature alignment on small models, with Mamba packing syntax into polysemantic "junk drawer" units (arXiv 2609.24440, 09/2026; tiny models, preliminary).
- Mamba-2 state sink: probe-found heads are not the unique causal set (arXiv 2606.00930, 05/2026). Intervention surface matters: perturbing Delta moved loss at most 0.16 nats, suppressing head outputs moved it 1.5 to 7.3 nats.
- Gated DeltaNet and Qwen3-Next/Qwen3.5 hybrids: I found no dedicated interpretability method paper in my searches (unverified absence). The recurrent state is not a residual stream, so attention-pattern tools do not apply and patching must target state or gate tensors. This is my inference, not a cited result.
- Vision-language-action: a patching study with five instruction corruptions on pi0.5 and GR00T N1.7 (arXiv 2610.10178, 10/2026) found strong sensitivity to empty and directional instructions, and attribution patching reliable on one model only.
- Other VLM items seen by title only: SAE failure prediction (arXiv 2609.04276), vision SAE linear-representation check (arXiv 2609.35020), VLN steering (arXiv 2609.24576), VLMProbe library (arXiv 2610.33072; library, out of scope).
- Computer-use agents: I found no method paper specific to computer-use agent internals. The local repository studies verifiers and weight edits on a computer-use agent (see the paper, https://doi.org/10.5281/zenodo.24061167). Treat as unverified literature gap.

Controls a tool must enforce
- Architecture gate: refuse residual-stream tools on recurrent state unless the tool declares support. Name the intervention surface (state, gate, head output, input).
- Compare two intervention surfaces when possible, since effects differ by an order of magnitude.
- For multimodal agents: corrupt the image and the instruction separately, and add an empty-input control.
- Non-uniqueness check: test a probe-selected set against a matched-random and a top-activation set.

What the result must report
- Architecture, intervention surface, tokens or state positions touched, per-modality effects, and a statement of what was not tested for that architecture.


### 1.10 Consolidated checklist: mandatory controls per tool family

| Tool family | Random / null baseline | Held-out or split rule | Dose or sweep | Causal check | Required caveat string in result |
|---|---|---|---|---|---|
| Logit / tuned lens, Patchscopes | Shuffled-state decode, random patched state | Many prompts, not one | Layer sweep reported in full | Pair with steering or patch | "Decoding is correlational. Not decodable does not mean absent." |
| Linear probe, RepE reading | Control task (random labels), selectivity, non-activation baselines | Split by source, OOD set if any | Layer sweep, report all | Ablate or steer along the direction | "Readable is not used." |
| Activation / path patching | Random component and random subspace, matched norm | Many prompt pairs | Two corruption types, both directions | Exact patching for any approximate top-k | "Subspace patch shows behaviour change, not localisation." |
| Attribution patching (AtP, AtP*) | Exact-patch spot check of top-k and sample of rest | Many prompt pairs | n/a | Reliability flag or correction | "Approximation. False negatives possible." |
| Steering (ActAdd, CAA, RepE control) | 20 random matched-norm directions, shuffled-label direction | Eval prompts disjoint from pairs | At least 5 alphas incl. 0 and negative | Prompting baseline for same concept | "Per-input variance is large." |
| Directional ablation, orthogonalization | Same ablation of random direction | Held-out prompts | Layer and direction choice disclosed | Capability regression panel | "Capability and side effects reported." |
| SAE feature analysis | Untrained or random SAE, probe baseline | Activation-range sampling, not top only | Feature steer or ablate with random-feature null | Seed or second-SAE replication | "Features are a decomposition, not the model's feature list." |
| Transcoder, attribution graph | Replacement-model error shown | Multiple prompts | n/a | Perturbation of key edges | "Graph is a hypothesis about a replacement model." |
| Crosscoder, model diffing | Latent Scaling, BatchTopK or equal check | Held-out text | n/a | Steer or ablate diff latents | "Base-present check done." |
| Task vector, merge, LoRA delta SVD | Random and shuffled deltas, parent baselines | Eval data disjoint from selection | Interpolation curve | Behavioural test of the delta | "Weight structure is not behaviour." |
| Weight edit (ROME, MEMIT, AlphaEdit, closed-form, WSP) | Random edit, no-op edit | Select on set A, report on set B | Sequential-edit curve | Locality and capability panel | "Edits revert if not validated. Trajectories listed." |
| Interp agent run / audit | Planted-behaviour ground truth, tool-ablation arms | Unseen planted models | Multiple runs | Human or script verification of claims | "Single-run rate vs aggregate rate." |
| Any statistic | Paired bootstrap, McNemar, cluster resampling | Declared split | Count of comparisons | Prereg flag | "CI includes 0, no effect claimed." |
| Non-transformer (SSM, linear attention, hybrid) | Matched-random set, top-activation set | As above | Two intervention surfaces | Behavioural probe (for example needle retrieval) | "Surface and architecture named. Untested parts listed." |


### 1.11 Gaps and unverified items (methods)

- ActAdd arXiv id, logit lens original (2020 blog), SLERP citation, Anthropic crosscoder and circuit-tracing method posts: not verified.
- AxBench specifics beyond the title: from memory.
- No dedicated interpretability papers found for Gated DeltaNet or Qwen3.5 hybrids, or for computer-use agent internals.
- Abstracts not read: 2610.27393, 2602.17881, 2606.08682, 2607.29062, 2603.04426, 2602.11729, 2603.05805, 2606.26783, 2601.11042, 2611.07319.
- Compute figures for SAE and tuned-lens training are not sourced.
- Some Nov 2026 weight-space programming preprints are days old and unreviewed.

## Part 2. Software

Scope: libraries, servers, agent tooling. All checked on 2026-11-09 (GitHub API, PyPI, official docs, web search).

### 2.1 Summary table

| Tool | Purpose | License | Last release (date) | Models / backends | Decision |
|---|---|---|---|---|---|
| TransformerLens (TL) | hooks, cache, patching, DLA, logit lens, probes | MIT | v4.3.0 (2026-10-23) | 48+ archs via TransformerBridge on HF; vLLM driver; Qwen3.5 text-only adapter | WRAP as one backend (CPU tests, analysis tools) |
| nnsight | trace/intervene any PyTorch model, local, vLLM, remote | MIT | v0.8.2 (2026-11-02) | any torch model, HF, VLM, diffusion, vLLM (TP) | REUSE as main GPU backend |
| NDIF | hosted nnsight execution | MIT (server repo) | v0.1.3 (2026-11-02) | hosted big models; model list unverified | WRAP optionally, never depend |
| nnterp | one module vocabulary over nnsight | MIT | 1.3.0 (2026-02-28 PyPI; repo pushed 2026-11-06) | 98 families incl. Qwen3.5, Mamba, Jamba, gated DeltaNet; 60 on vLLM | REUSE (naming layer) |
| pyvene | declarative interventions (IIT/DAS) | Apache-2.0 | v0.1.8 (2025-05-26) | HF | AVOID as dependency (slow cadence); borrow config idea |
| SAELens | train, load, run SAEs and transcoders | MIT | v6.55.0 (2026-11-05) | any torch via encode/decode; TL 4.x bridge | REUSE for SAE loading |
| Neuronpedia | feature DB, dashboards, steer API, attribution graph UI | Apache-2.0 | v2.15.1 (2026-11-09) | hosted + self-host | WRAP API (read-only lookups) |
| sae_vis | feature dashboards | MIT | none tagged (push 2026-02-27) | SAELens SAEs | AVOID (Neuronpedia covers it) |
| circuit-tracer | attribution graphs with transcoders | MIT | v0.5.3 (2026-10-14; PyPI 0.5.0 2026-03-29) | Gemma-2, Llama-3.2/3.1, Qwen3 up to 14B, Gemma-3; TL or nnsight backend | WRAP as optional method, small dense models only |
| Gemma Scope 1/2 | SAE/transcoder/crosscoder weights | Gemma terms (HF cards) | Scope 2 announced 2026-01 | Gemma 2 / Gemma 3 270M-27B | REUSE weights via SAELens |
| Llama Scope | 256 SAEs for Llama-3.1-8B | see HF card (unverified) | HF release (date unverified) | Llama-3.1-8B base | REUSE weights |
| Qwen-Scope | SAEs for Qwen3 and Qwen3.5 | check HF cards (unverified) | arXiv 2605.11887 (2026-05) | Qwen3, Qwen3.5 dense and MoE | REUSE weights (only Qwen3.5 SAE source found) |
| dictionary_learning | SAE/crosscoder training | MIT | v0.1.0 (2025-02-12; push 2025-08-21) | nnsight | AVOID for new code; read for crosscoder recipes |
| diffing-toolkit | model diffing: ADL, KL, PCA, SAE-diff, crosscoder, agentic eval | MIT | no release (push 2026-10-25) | HF pairs, LoRA organisms | WRAP selected methods |
| EleutherAI sparsify | SAEs and transcoders, on-the-fly activations | MIT | eai-sparsify 1.3.3 (2026-07-16) | HF models, multi-GPU | REUSE for training transcoders |
| Delphi | auto-interp explain and score | Apache-2.0 | v0.2.0 (2026-11-02) | SAE/transcoder features; vLLM or OpenRouter explainer | REUSE for scoring |
| tuned-lens | trained logit lens | MIT | v0.2.0 (2023-07-18) | GPT-2, GPT-NeoX, Llama-1 era | AVOID (stale); use TL/nnsight logit lens |
| repeng | control vectors | MIT | 0.4.0 (2024-12-14) | HF decoder LMs | AVOID; reimplement (30 lines) |
| steering-vectors | CAA-style steering | MIT | v0.12.2 (2025-02-21) | HF | AVOID; reimplement |
| EasyEdit (+EasyEdit2) | ROME/MEMIT/AlphaEdit/WISE etc, steering | MIT | no tags (push 2026-11-07; 2026-07-08 upgrade) | HF, Transformers 5.x, vLLM partial | WRAP in subprocess with controls |
| AlphaEdit repo | reference AlphaEdit | MIT | no release (push 2025-10-15) | Llama3-8B, GPT-J, GPT2-XL | AVOID; use EasyEdit copy |
| mergekit | merge, MoE-merge | LGPL-3.0 | v0.1.5 (2026-10-20) | many archs | WRAP via CLI only (LGPL) |
| Inspect AI | eval framework | MIT | 0.3.288 (2026-11-07) | any provider; TL 4 has an Inspect driver; vllm-lens has an Inspect provider | REUSE for behavioral evals |
| lm-eval-harness | benchmark harness | MIT | v0.4.13 (2026-08-31) | HF, vLLM | REUSE for regression checks |
| penzai | JAX named-axis models | Apache-2.0 | v0.2.5 (2025-04-08), archived | JAX | AVOID |
| vllm-lens | residual capture, steering, hooks in vLLM | MIT | 1.3.0 (2026-10-02) | vLLM 0.30, TP/PP, Mamba/linear-attn layer discovery | REUSE for scale-out capture and steering |
| vLLM-Hook (IBM) | hidden/QK capture, steering | Apache-2.0 | none (push 2026-11-04) | vLLM 0.32, H100 validated | alternative; do not depend |
| EasySteer | vLLM steering framework | Apache-2.0 | none (push 2026-11-08) | vLLM | alternative for steering |
| Goodfire Ember SDK | hosted feature steering | Apache-2.0 | archived (last push 2025-07-14) | Llama 3.x hosted | AVOID (dead) |
| Transluce Observatory/Monitor, Docent | observability UI, transcript analysis | MIT / unclear for Docent | observatory push 2026-03-16 | Llama-class | AVOID except Docent plugin ideas |
| auditing-agents (AuditBench) | agent + MCP whitebox tools | no license file | no release (push 2026-10-08) | Llama 70B LoRAs, vLLM+whitebox workers | READ, reimplement |
| Petri (now inspect_petri), Bloom | black-box auditing | MIT | Petri 3.1.1 (2026-10-01) | Inspect | REUSE as sibling, not core |
| MAIA | vision interp agent | none found | push 2025-10-22 | vision models | AVOID |

### 2.2 One section per tool

#### TransformerLens
- v4.3.0 released 2026-10-23, MIT, 4056 stars, pushed 2026-11-07. Source: https://github.com/TransformerLensOrg/TransformerLens/releases (accessed 2026-11-09).
- 3.0 shipped 2026-04-17 with TransformerBridge: wraps native HF modules via architecture adapters. Claims 48 architectures and 9,000 models. Hybrid and Mamba support called "rough, proof-of-concept" at 3.0. Source: https://transformerlensorg.github.io/TransformerLens/content/news/release-3.0.html (2026-04-17).
- 4.0.0 shipped 2026-09-21. It removes HookedTransformer. Bridge is the only path. Source: https://transformerlensorg.github.io/TransformerLens/content/migrating_to_v4.html and the v4.0.0 release page.
- 4.0 adds a Driver system: transformers (full hooks and gradients), vLLM (`RemoteBridge.boot_vllm`, capture plus declarative `suppress/scale/add/set` interventions, residual-level hooks only, no gradients), and Inspect. Source: https://github.com/TransformerLensOrg/TransformerLens/blob/main/docs/source/content/drivers.md (read 2026-11-09).
- Analysis tools in `transformer_lens.tools.analysis`: DLA, activation patching (with bootstrap CI and permutation p-value), attribution patching, path patching, logit lens, Jacobian lens, sparse probing with leakage safety. Source: docs `analysis_tools.md`, same repo.
- Hybrids: adapters exist for Qwen3-Next, Qwen3.5 (GatedDeltaNet plus full attention, 3:1), Jamba, Bamba, Falcon-H1, Nemotron-H, Mamba/Mamba2, RWKV. The Qwen3.5 adapter is text-only, rejects full multimodal checkpoints, disables fold_ln, exposes a query-only W_Q view. Separate `qwen3_5_multimodal` and `qwen3_5_moe` modules exist, details not read. Source: https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.model_bridge.supported_architectures.qwen3_5.html (2026-11-09).
- VLM adapters listed: LLaVA family, Qwen2.5-VL, Qwen3-VL, Gemma3-multimodal, Llama4, Mistral3. Status levels not verified (model table page did not render).
- Caveats from 3.0 notes: weight processing is opt-in (`enable_compatibility_mode()`), multi-device and quantized loading not supported at 3.0. Not rechecked for 4.x.
- Reuse: `boot_native` builds tiny random models with no Hub call. Good for CPU tests. Wrap, do not expose its API directly (churn: two majors in 7 months).

#### nnsight and NDIF
- nnsight v0.8.2, 2026-11-02, MIT, 1144 stars. Source: https://github.com/ndif-team/nnsight/releases.
- 0.8 (rc 2026-09-09, final 2026-10-16) is a rewrite: greenlet interleaving, `TransformersModel` for any pipeline task including image-text-to-text, `VLLM` as first-class runtime. Source: release notes v0.8.0.rc1.
- vLLM: interventions run inside engine workers, TP works, CUDA-graph "taps" keep 91-96% throughput (their numbers, 8B to 70B), engine-wide `model.edit()`, `nnsight-serve` HTTP server, async mode. 0.8.2 fixes cases where vLLM "returned wrong values without raising" under TP and concurrency, and pins vLLM to 0.27 while vLLM is now at 0.33. This pin lag is a risk. Source: https://github.com/ndif-team/nnsight/releases/tag/v0.8.2.
- Gradients are not available on vLLM or remote (third-party summary, unverified in 0.8 docs).
- NDIF: `remote=True` runs the same trace on hosted models. NDIF server v0.1.3 released 2026-11-02 (https://github.com/ndif-team/ndif/releases). The 0.8.0 rc notes said remote stays on 0.7 until NDIF upgrades, and the blog said v0.8 goes live on NDIF in October. Whether it is live now: unverified. The status page did not load on 2026-11-09. Hosted model list: unverified.
- Agent affordances: repo has CLAUDE.md, AGENTS.md, a docs router `docs/index.md` and an error symptom index. No MCP server, no skills in repo (search found none).
- Blog 2026: "NNsight x vLLM" (2026-07-13), "NNterp integration" (2026-02-26). Source: https://nnsight.net/blog/archive/2026/.
- Reuse: main GPU backend. Hybrids work only to the extent nnterp/nnsight expose module names. Remote execution sends serialized code to a third party: gate behind explicit consent.

#### nnterp
- Repo pushed 2026-11-06, MIT, PyPI 1.3.0 (2026-02-28). Sources: https://github.com/ndif-team/nnterp, https://pypi.org/project/nnterp/.
- Claims 98 families including Qwen 2/3/3.5, Gemma 1-4, Mamba, Jamba, Nemotron-H, GPT-OSS, DeepSeek-V2/V3. Exposes `linear_attn` with q, k, v, decays, betas, recurrent state for gated DeltaNet. 60 families run on vLLM via `StandardizedVLLM`. Vision tower naming for Qwen2-VL to Qwen3.5, Llama 4, Gemma 4. This is the closest thing to a hybrid-aware standard vocabulary. Joined NDIF ecosystem 2026-02-26.
- Reuse: yes, as the module-name layer on nnsight.

#### pyvene
- v0.1.8 (2025-05-26), Apache-2.0, last commit 2026-03-06 (GQA fixes). Source: https://github.com/stanfordnlp/pyvene.
- Declarative intervention config, serializable. Useful idea for evidence records. Slow cadence. No hybrid claims found.

#### SAELens
- v6.55.0 (2026-11-05), MIT. Latest feature: "support transformer-lens 4.x" and `TransformerBridge` loading. Source: https://github.com/decoderesearch/SAELens/releases/tag/v6.55.0 (repo moved from jbloomAus to decoderesearch).
- Inference works with any PyTorch model through `encode()/decode()`. Loads Gemma Scope, Llama Scope via a pretrained registry. Includes transcoder (skip) support.
- No Qwen3.5/DeltaNet loader found (issue search 2026-11-09 found only a closed Qwen3 question #591). Unverified.
- Reuse: SAE load/encode/decode and training.

#### Neuronpedia
- v2.15.1 (2026-11-09), Apache-2.0, 1207 stars. Source: https://github.com/hijohnnylin/neuronpedia.
- REST API with OpenAPI specs, inference server with `/steer/completion-chat`, Python package `neuronpedia` 1.2.1 (2026-08-08). Explanation search needs an OpenAI key. Source: https://docs.neuronpedia.org/ (search result 2026-11-09).
- Hosts Gemma Scope, Llama Scope, Qwen-Scope (page `qwen3.5-27b/31-qwenscope-res-80k` exists) and attribution-graph generation for Gemma-2-2B.
- No official MCP server (NeuronScope's README says only unofficial wrappers exist; search found none official).
- Reuse: wrap read-only lookups (feature descriptions, top activations). Cache locally. Hosted service can disappear.

#### circuit-tracer
- v0.5.3 (2026-10-14), MIT, 2951 stars. Org moved to decoderesearch. Source: https://github.com/decoderesearch/circuit-tracer.
- Per-layer and cross-layer transcoders. Sets: Gemma-2-2B, Llama-3.2-1B, Qwen3 0.6B-14B, Gemma-3 270M-27B (Gemma Scope 2 transcoders, require nnsight backend), Llama-3.1-8B Instruct TopK PLTs. nnsight backend is "experimental, slower, more memory". Default backend is TL HookedTransformer subclass (README, read 2026-11-09).
- No Qwen3.5 or DeltaNet support found. Attribution graphs need transcoders per model, so a new model implies a transcoder-training project.
- Reuse: wrap as an optional, heavy method. Do not promise it for hybrids.

#### Gemma Scope 2, Llama Scope, Qwen-Scope
- Gemma Scope 2: SAEs on three sites plus transcoders for every layer, Gemma 3 270M/1B/4B/12B/27B PT and IT, crosscoders, CLTs for 270M/1B, Matryoshka training. Weights on HF, SAELens loads them. Source: https://www.greaterwrong.com/posts/YQro5LyYjDzZrBCdb/announcing-gemma-scope-2 and https://huggingface.co/google/gemma-scope-2-4b-it.
- Llama Scope: 256 TopK SAEs on Llama-3.1-8B base at 32K and 128K widths, residual, attention, MLP and transcoder sites. Source: https://huggingface.co/OpenMOSS-Team/Llama-Scope/blob/main/README.md.
- Qwen-Scope: SAEs for 7 Qwen3 and Qwen3.5 variants, dense and MoE, residual stream, up to 64x expansion. Source: https://arxiv.org/pdf/2605.11887. Community Qwen3.5-9B SAE: https://huggingface.co/kroonen-ai/sae-qwen3.5-9b. WriteSAE (recurrent-state SAE on Qwen3.5-0.8B) is a preprint, unreplicated. Source: search result 2026-11-09.

#### dictionary_learning, diffing-toolkit, sparsify, Delphi
- dictionary_learning: v0.1.0 (2025-02-12), MIT, last push 2025-08-21, nnsight-based. https://github.com/saprmarks/dictionary_learning.
- diffing-toolkit: MIT, pushed 2026-10-25, 88 stars, no release. Methods: Activation Difference Lens, Activation Oracle, KL, PCA, SAE difference, crosscoder, activation analysis, weight amplification (LoRA), diff mining. Includes agentic evaluation of diffing methods. Crosscoder code is a fork (crosscoder_learning). https://github.com/science-of-finetuning/diffing-toolkit.
- sparsify: PyPI name `eai-sparsify` 1.3.3 (2026-07-16). The PyPI name `sparsify` 1.7.0 is a different project (Apache, 2025-05-29): do not pip install by that name. https://github.com/EleutherAI/sparsify.
- Delphi: v0.2.0 (2026-11-02), Apache-2.0, explainer and scorer via vLLM, OpenRouter or any OpenAI-compatible server. https://github.com/EleutherAI/delphi.

#### tuned-lens, repeng, steering-vectors, logit/Patchscopes
- tuned-lens: v0.2.0 (2023), last push 2025-08-07. repeng 0.4.0 (2024-12). steering-vectors v0.12.2 (2025-02). All stale. Reimplement thin versions on our backend.
- Logit lens is built into TL 4 (`analysis_tools`), nnsight README, nnterp and chuk-mcp-lazarus (calibrated). No need for a separate package.
- Patchscopes: no maintained official library found. Hits: obvslib/obvs (last push 2024-07), jeanne-s/Patchscopes (2024-04). ADL in diffing-toolkit uses patchscope projections. Gap.

#### EasyEdit and AlphaEdit
- EasyEdit: MIT, pushed 2026-11-07, 2937 stars, no GitHub releases, PyPI `easyeditor` 0.0.1.dev0 (2023). News 2026-07-08: Transformers 5.x compatibility, new models, multi-GPU editing, EasyEdit2 steering, "expanded vLLM support". Methods incl. ROME, MEMIT, AlphaEdit, WISE, UltraEdit, AnyEdit, NAMET. https://github.com/zjunlp/EasyEdit.
- Quality caveat from its own news: 2024-11-19 they fixed "computational bugs (related to ROME and MEMIT)". Evidence needs a regression check on every edit.
- AlphaEdit reference repo: jianghoucheng/AlphaEdit, MIT, push 2025-10-15, Llama3-8B recipe. https://github.com/jianghoucheng/AlphaEdit.
- Hybrid/DeltaNet/MoE support in either: unverified, assume none. Locate-and-edit assumes a dense MLP key-value layer.

#### mergekit
- v0.1.5 (2026-10-20), LGPL-3.0, CPU or 8 GB GPU, `mergekit-moe`. https://github.com/arcee-ai/mergekit. LGPL: call via CLI, do not vendor.

#### Inspect AI, lm-eval-harness
- Inspect 0.3.288 (2026-11-07), MIT. lm-eval v0.4.13 (2026-08-31), MIT. TL 4 has an Inspect driver; vllm-lens registers an Inspect provider. Petri and AuditBench build on Inspect. Use Inspect for every behavioral control (before/after an edit or steer).

#### penzai
- Archived, last release v0.2.5 (2025-04-08). Avoid.

#### vLLM activation access
- Native: `speculative_config.method="extract_hidden_states"` with an `ExampleHiddenStatesConnector`, safetensors per request, shape [tokens, layers, hidden]. Since vLLM 0.18 (PR #33736). Chunked prefill must be off. No intervention. Source: https://docs.vllm.ai/en/latest/features/speculative_decoding/extract_hidden_states/ and https://vllm.ai/blog/extract-hidden-states (search snippets; pages not opened).
- vllm-lens 1.3.0 (2026-10-02), MIT, Alpha, Python >=3.12, tested vLLM 0.30.0, owner UKGovernmentBEIS. Per-request `extra_args`, persistent hooks `/v1/hooks/*`, residual capture, Q/K capture, steering vectors, arbitrary Python hooks, TP and PP, Inspect provider. Forces `enforce_eager=True` (no CUDA graphs). Layer discovery covers MLA and Mamba/linear-attention hybrids. Residual stream only. https://pypi.org/project/vllm-lens/ (2026-11-09).
- IBM vLLM-Hook: Apache-2.0, no releases, validated vLLM 0.32 on H100, hidden-state and QK capture, steering, no PP, CUDA graphs on. https://github.com/IBM/vLLM-Hook.
- EasySteer: Apache-2.0, pushed 2026-11-08, steering on vLLM. https://github.com/ZJU-REAL/EasySteer.
- nnsight VLLM and TL `RemoteBridge.boot_vllm` (above). Four overlapping options, each pinned to a different vLLM version (nnsight 0.27, vllm-lens 0.30, Hook 0.32, vLLM now 0.33.0 released 2026-11-02). Version pin conflict is the main practical hazard.

#### Goodfire, Transluce, Anthropic, others (hosted or proprietary)
- Goodfire `goodfire-sdk`: archived, last push 2025-07-14. Public Ember demo/API reported deprecated (LongTermWiki summary dates it Feb 2026, unverified). https://github.com/goodfire-ai/goodfire-sdk.
- Anthropic Garcon: internal infrastructure described in 2021, not public. https://www.transformer-circuits.pub/2021/garcon/index.html. Nothing public replaces it except nnsight/NDIF.
- Transluce: observatory (MIT, push 2026-03-16: Monitor, neuron descriptions, LatentQA), Docent (agent transcript analysis; license field NOASSERTION), `claude-code-plugins` (2026-11-06, Apache-2.0: Docent analysis/ingestion skills, `fxtr` experiment skills). Those skills target transcripts and experiment running, not weights. https://github.com/TransluceAI/claude-code-plugins.
- OpenAI automated-interpretability: archived, last push 2024-03-06. Delphi is the maintained descendant.
- MAIA: ICML 2024, no license file found, last push 2025-10-22, vision-centric. https://github.com/multimodal-interpretability/maia.

### 2.3 Existing agent/MCP interfaces for interpretability

Search done: official MCP registry API (`registry.modelcontextprotocol.io/v0/servers?search=...` for interpretability, neuronpedia, transformerlens, nnsight, steering, activations, mechanistic, logit-lens, probing, lazarus: no relevant hits; one unrelated "ekbasis" git-effects server), GitHub repo search (many phrasings), Glama, PyPI, web search. Registry search is substring and weak, so absence there is not proof.

| Project | What | Tools | Backend | Date, license | Maturity |
|---|---|---|---|---|---|
| chuk-mcp-lazarus (chrishayuk) | MCP server over chuk-lazarus | 64 tools: load_model, logit_lens, track_token, extract_activations, attention_pattern, train_probe, compute_steering_vector, steer_and_generate, ablate_layers, patch_activations, full_causal_trace, residual_decomposition, logit_attribution, head_attribution, experiments registry, two-model comparison, 18 geometry tools | Apple Silicon MLX only | PyPI 0.14.6 (2026-03-07), repo pushed 2026-10-31, Apache-2.0, 21 stars | Broadest tool set. Mac-only. No SAEs, no weight edits, no evidence/limitations schema. Glama lists it inactive. https://github.com/chrishayuk/chuk-mcp-lazarus |
| Dyno Lab (canivel) | Mac app plus SDK, HTTP API, stdio MCP bridge | MCP: lab_submit (probe, sae, patch_sweep ops), lab_jobs, neuron_atlas, autointerp_results, agent sandbox tests, serving_inspect | MLX, llama.cpp GGUF; hybrid Qwen layers have regression tests; Linux/CUDA not addressed | release v0.6.18 (2026-11-05), MIT, 153 stars | Active, app-centric job queue. "Activations" capture is norms from weights on one path. https://github.com/canivel/dynolab, https://dynolab.dev/mcp.html |
| interp-playground (agaskell) | MCP for SAE features, steering, logit lens | 7: run_prompt, feature_info, steer (with random-direction control), ablate, logit_lens, eval_sentences, grade_explanation | nnsight 0.7 + sae-lens + TL<4, MPS fp32, Gemma-2-2B + Gemma Scope | pushed 2026-11-03, MIT, 0 stars, "learning project" | Closest to our "controls built in" idea (random-direction control, explanation grading). Tiny. https://github.com/agaskell/interp-playground |
| openinterp-mcp (OpenInterpretability) | MCP client plus Colab/vast/runpod FastAPI backend, privacy-first | 8: colab_attach, colab_status, list_probes, capture_acts, probe_eval, steer, sae_lookup, causality_protocol | user's own GPU over ngrok tunnel; Qwen3.6-27B example | v0.1.0 beta, pushed 2026-06-17, license NOASSERTION, 0 stars | Has a mandatory three-check causality verdict (random-feature baseline, control-token norm, alpha sweep): same philosophy as ours. https://github.com/OpenInterpretability/openinterp-mcp |
| NeuronScope (RudrenduPaul) | CLI plus MCP on TransformerLens | 4: trace, activations, patch, circuit; JSON output, model cap 2B | TL, CPU | PyPI 0.1.7, pushed 2026-11-01, MIT, 1 star | Small, uses same shape for CLI and MCP (good pattern). https://pypi.org/project/neuronscope-cli/ |
| neuronpedia-mcp-python (manncodes) | Unofficial Neuronpedia MCP | 6: generate_attribution_graph, generate_explanation, search_explanations, get_activations, search_top_features, steer_generation | hosted Neuronpedia API | pushed 2025-08-16, MIT, 4 commits | Abandoned-looking. https://github.com/manncodes/neuronpedia-mcp-python |
| Mercury MCP (norika1207-lab) | MCP over a precomputed cross-architecture observation database (23 LLMs) | query tools over stored fingerprints | none live (precomputed) | pushed 2026-10-23, MIT | Not a live interpretability backend. https://github.com/norika1207-lab/mercury-mcp |
| AuditBench `auditing-agents` (Anthropic safety-research) | MCP servers that give an auditor agent black-box and white-box tools against a served target | `src/mcp_servers/tools/`: steering_tools, fixed_prompt_tools (SAE, logit lens, verbalizer), introspection_tools, petri_tools, prefill, sampling | HTTP server on :8192, vLLM blackbox workers plus whitebox intervention workers, LoRA switching, Llama 70B | pushed 2026-10-08, no license file, 36 stars | Best published design for agent plus whitebox tools. Task is auditing quirks, not reverse-engineering. https://github.com/safety-research/auditing-agents (paper arXiv 2602.22755) |
| AndrewAltimit/template-repo | agent template with a sleeper-agent probing package, 19 MCP servers (not interp ones) | n/a | n/a | pushed 2026-11-04, Unlicense | Not a reusable interp interface. |
| Skills (not MCP) | Orchestra-Research AI-Research-SKILLs: `04-mechanistic-interpretability` with nnsight, transformer-lens, saelens, pyvene SKILL.md | docs-only instructions | n/a | pushed 2026-10-11, MIT, 14k stars | Instructions only, no executable tools, no controls. https://github.com/Orchestra-Research/AI-Research-SKILLs |
| Research agents (no tool interface released as MCP) | InterpAgent (arXiv 2605.01555), "Pitfalls in Evaluating Interpretability Agents" (arXiv 2603.20101, TL-based tool calls), MAIA, Anthropic's investigator agent (blog 2025-07) | internal function-calling | TL, vision tools | papers | Code for InterpAgent not located (arXiv page gave no GitHub link). |

Conclusions on novelty (my judgment):
- MCP interfaces to interpretability exist but are small, Apple-Silicon, or tutorial grade. None is Linux plus multi-GPU plus vLLM plus hybrid architectures. None covers weight diffing, closed-form edits, or SAE training. None has a schema that makes every result carry controls, evidence and limitations as a first-class field (closest: openinterp-mcp `causality_protocol`, interp-playground random-direction control and grading, TL 4 bootstrap CI in patching).
- No MCP server wraps nnsight or NDIF (searches found nothing). No official Neuronpedia MCP.
- I did not search Smithery, PulseMCP or mcp.so directly (tool search only). Treat the list as strong but not provably exhaustive.

### 2.4 Gaps nobody fills

1. Agent-safe execution: no tool validates that a hook or a patch is on the right module for a hybrid layer (gated DeltaNet vs full attention vs MoE router). nnterp names them, nobody checks semantics.
2. Evidence records: patching with CI exists only in TL 4. Nobody emits "claim, controls run, controls not run, limitations" automatically.
3. Weight edits plus verification: EasyEdit runs edits. Nothing runs locality, paraphrase, fluency, and a random-edit control by default, and nothing supports DeltaNet/MoE.
4. Model diffing as agent tool: diffing-toolkit is research code with Hydra configs, not a tool API.
5. SAE/transcoder coverage for new hybrids: Qwen-Scope has residual SAEs. No transcoders, no circuit-tracer for Qwen3.5. Recurrent-state interpretability (WriteSAE) is a preprint.
6. VLM internals: TL has VLM adapters (status unverified), nnsight has `image-text-to-text`, nnterp names vision towers. vLLM capture tools are residual-stream text paths; image-token position handling is undocumented in what I read.
7. vLLM version fragmentation (nnsight 0.27, vllm-lens 0.30, Hook 0.32, current 0.33) and CUDA-graph vs eager tradeoffs.
8. Patchscopes: no maintained library. Tuned lens: stale.
9. Job and artifact management for long GPU runs (resume, cache keys, provenance) is only in Dyno Lab (Mac) and the nnsight remote job API.
10. Prompt-injection and exfiltration safety: remote NDIF sends code to a third party, vLLM hooks accept Python callables over HTTP (vllm-lens `Hook(fn)`), vLLM `extract_hidden_states` custom paths can write anywhere on the server (docs warn). No tool layer sandboxes these.

### 2.5 Recommended backend stack

Principle: our tool layer defines a small backend protocol (capture, intervene, generate, weights, tokenizer, layer map) and our own result schema. Backends are adapters. No third-party API leaks into tool signatures.

- Tier A, CPU tiny-model tests: TransformerLens 4 `boot_native` (random tiny models, no network) plus tiny real HF models (GPT-2, a 2-layer random Qwen3.5-config model built from `transformers` config to exercise DeltaNet). Pin `transformer-lens>=4.3,<5`. Add nnsight `scan()` (fake tensors, no weights) for shape checks.
- Tier B, single/multi-GPU real models: nnsight 0.8.x `TransformersModel` plus nnterp for names (including `linear_attn` on DeltaNet, vision towers). Use HF `device_map`/TP via nnsight 0.8 tensor-parallel. This path gives gradients and arbitrary Python interventions.
- Tier C, throughput capture and steering (SAE data, probes at scale): vLLM through nnsight `VLLM(taps=...)` as default (same API as Tier B, TP, CUDA graphs) with vllm-lens as the fallback or cross-check where nnsight's pinned vLLM lags. Keep vLLM in an isolated venv/process behind our server, since pins conflict. Do not use gradients here. Also use vLLM native `extract_hidden_states` for pure offline dumps.
- SAEs: SAELens for load/encode/decode; Neuronpedia read-only for labels; EleutherAI sparsify for training transcoders; Delphi for scoring.
- Weight edits and merges: EasyEdit and mergekit as subprocess adapters, always followed by our own control battery (Inspect tasks plus lm-eval subset). Closed-form edits for DeltaNet/MoE must be written by us.
- Diffing: reimplement ADL, KL, PCA on activation diffs from our backend. Borrow from diffing-toolkit with attribution (MIT).
- Behavioral evals: Inspect AI. Petri/inspect_petri optional.
- Remote: NDIF optional, off by default.
- Agent layer: MCP server (FastMCP) plus CLI sharing one function set (NeuronScope's same-shape pattern), long jobs as async job handles (Dyno Lab and nnsight non-blocking jobs pattern), controls as mandatory fields (openinterp-mcp, interp-playground ideas). Study AuditBench `src/mcp_servers/tools` for whitebox tool shapes.

Reuse / wrap / avoid in one line: REUSE nnsight, nnterp, SAELens, TL (native and tools), vllm-lens, Inspect, Delphi. WRAP EasyEdit, mergekit, circuit-tracer, Neuronpedia, diffing-toolkit. AVOID tuned-lens, repeng, steering-vectors, penzai, pyvene, sae_vis, Goodfire SDK, MAIA.

### 2.6 Uncertainties to resolve before design freeze (software)
- Is NDIF serving nnsight 0.8 and which models (status page did not load).
- Does TL 4.x Qwen3.5 multimodal adapter work end to end, and with which hooks.
- Does nnsight `VLLM` run Qwen3.5 (gated DeltaNet kernels) with taps? nnterp claims 60 families on vLLM, Qwen3.5 membership in that 60 not verified.
- vllm-lens and nnsight behavior on DeltaNet layers under CUDA graphs.
- Licenses for Llama Scope and Qwen-Scope weights (HF cards not read).
- Whether any MCP server exists on Smithery/PulseMCP that GitHub search missed.


## Part 3. Where modelre sits

Scope: the agent and MCP interpretability servers named in section 2.3, plus modelre. Competitor cells come from the survey (checked 2026-11-09). The modelre column comes from `src/modelre/` and `pyproject.toml` (version 0.1.0). "n/a" means the survey gives no value. "Not found" means the survey found none.

| | modelre | chuk-mcp-lazarus | interp-playground | openinterp-mcp | NeuronScope | Anthropic auditing-agents (whitebox tools) | Dyno Lab | Neuronpedia MCP (unofficial, manncodes) |
|---|---|---|---|---|---|---|---|---|
| Backend | Plain HF transformers forward hooks on PyTorch. CPU or GPU through a `device` argument (`models.py`, `hooks.py`). MCP over stdio (`mcp_server.py`) and a CLI. | chuk-lazarus on Apple Silicon MLX only | nnsight 0.7, sae-lens, TransformerLens below 4, MPS fp32 | User's own GPU (Colab, vast, runpod) over an ngrok tunnel, FastAPI backend | TransformerLens, CPU | HTTP server, vLLM black-box workers plus white-box intervention workers, LoRA switching | MLX and llama.cpp GGUF, Mac app with job queue | Hosted Neuronpedia API |
| Models and architectures | Any HF causal LM or image-text-to-text model, local path or HF id (download off by default), plus built-in tiny random presets. Architecture map finds attention, Gated DeltaNet, SSM mixers and the vision tower. Hybrid layout tested on `tiny:qwen35-hybrid` (`tests/test_hybrid.py`, `tests/test_e2e_planted.py`). Real Qwen3.5 checkpoints are not in the default test run (`slow` marker). | MLX-supported models | Gemma-2-2B with Gemma Scope | Qwen3.6-27B example | Models up to 2B | Llama 70B LoRAs | MLX and GGUF models. Hybrid Qwen layers have regression tests. Linux and CUDA not addressed. | Models hosted by Neuronpedia |
| Number of tools | 44 (`modelre tools`) | 64 | 7 | 8 | 4 | Not counted (tool modules: steering, fixed prompt, introspection, petri, prefill, sampling) | MCP: 6 listed (lab_submit, lab_jobs, neuron_atlas, autointerp_results, agent sandbox tests, serving_inspect) | 6 |
| Controls built into results | Every result has a `controls` list (name, value, threshold, passed). Examples: steering runs 8 random norm-matched directions per dose by default and compares with their band (`t_causal.py`). Probes carry nuisance-only baselines (`probing.py`, `t_probes.py`). Ablation compares random sets. | Not found (survey: no evidence or limitations schema) | Random-direction control in steer, explanation grading | Three mandatory checks: random-feature baseline, control-token norm, alpha sweep | Not found | Not found in the survey | Not found | Not found |
| Verdicts | Seven labels (supported, not_supported, confounded, inconclusive, no_detectable_gain, gain, descriptive). 8 tools are registered with `claims=True`, and the registry refuses a claim tool that returns no verdict (`registry.py`). | Not found | Not found | Yes, one causality verdict | Not found | Not found | Not found | Not found |
| Preregistration and audit | `preregister` (hashed, immutable, timestamped in the ledger) and `audit_result` (checks the result came after, same tool, same arguments, first run, held-out split, count of similar tests). | Not found | Not found | Not found | Not found | Not found | Not found | Not found |
| Evidence bundles | Every result carries `evidence_id`, input hashes, seed, library profile and a result digest. `export_evidence_bundle` and `verify_evidence_bundle` make a hash-manifested archive. Workspace ledger is append-only. Results also carry `limitations`, `next_steps` and an untrusted-content marker. | Experiments registry (survey), no hash bundle found | Not found | Not found | JSON output only | Not found | Job results and neuron atlas (survey), no hash bundle found | Not found |
| Weight edits and diffs | `diff_weights`, `edit_rank_one` (plain, ROME-style, AlphaEdit null-space; dense MLP down projection only, else error `incompatible`), `orthogonalize_direction`, `merge_models` (linear, task arithmetic, TIES, SLERP), `save_model` and `verify_checkpoint` (sha256 manifest with lineage). | No weight edits (survey) | Not found | Not found | Not found | Not found | Not found | Not found |
| License | Apache-2.0 | Apache-2.0 | MIT | NOASSERTION | MIT | No license file | MIT | MIT |

Notes on the table:
- Competitor cells read "Not found" where the survey reports no such feature. That is absence in what the survey read, not proof of absence. Anthropic auditing-agents tool contents were only listed by module name.
- The tool count of Dyno Lab and the 41 of modelre are not like for like. modelre counts every registered tool, Dyno Lab counts the MCP bridge calls the survey listed.
- modelre has no SAE loading, no attribution graphs, no Neuronpedia lookups, no vLLM path and no remote execution. It trains a small TopK SAE (`train_sae`) for exploration only.
- modelre claims are about the tool design, not about field results. It is at version 0.1.0 with tests on tiny random models.

What the survey supports saying (survey judgment, section 2.3): no found MCP server is Linux plus multi-GPU plus vLLM plus hybrid architectures, none covers weight diffing and closed-form edits together with an evidence schema, and the nearest ideas are openinterp-mcp `causality_protocol` and interp-playground controls. The search did not cover Smithery, PulseMCP or mcp.so directly.

## Part 4. Backend decision

Decision: modelre uses plain HF transformers forward hooks. This works today on Qwen3.5 hybrids and VLMs, on CPU and GPU, with no extra dependency. Part 2.5 recommended nnsight as main GPU backend. This part supersedes that recommendation for now.

Why this holds today:
- Hooks sit on canonical sites (`models.py`, `hooks.py`). Gradients, arbitrary Python interventions and weight access all work in one process.
- The survey's open risks are all on the other side. TransformerLens had two major versions in 7 months. Its Qwen3.5 adapter is text-only and rejects full multimodal checkpoints (2026-11-09). nnsight 0.8.2 fixed vLLM cases that "returned wrong values without raising" and pins vLLM 0.27 while vLLM is at 0.33.
- Whether nnsight VLLM runs Qwen3.5 Gated DeltaNet with taps is unverified. vllm-lens and nnsight behaviour on DeltaNet under CUDA graphs is unverified.
- Each added backend multiplies the control and test surface. Results must stay comparable across backends.

When each backend would be worth adding, as an optional adapter behind the same tool signatures:

| Backend | Add when | Why not now |
|---|---|---|
| nnsight 0.8 (with nnterp) | A model no longer fits one device with HF `device_map`, or tensor-parallel interventions are needed, or users need NDIF remote runs (off by default, consent gated). Also if nnterp names (`linear_attn`, vision towers) save hand-written site maps for new families. | Our site discovery already handles attention, Gated DeltaNet, SSM and vision tower names. Big-model need is not yet shown. Version pin lag with vLLM. Remote sends code to a third party. |
| TransformerLens 4 | We want its analysis tools (patching with bootstrap CI, Jacobian lens) as a cross-check, or `boot_native` tiny models for tests, or SAELens 6.55 loading through its bridge. | Text-only Qwen3.5 adapter, hybrid support called proof-of-concept at 3.0, weight processing opt-in. Our own tiny presets already give CPU tests with no network. |
| vllm-lens 1.3.0 | Capture or steering over thousands of prompts is too slow with HF generation (for example SAE data, probes at scale), and a hybrid layer passes a check against our HF results on the same prompts. | Alpha, residual stream only, no gradients, `enforce_eager=True`, tested vLLM 0.30. Needs an isolated environment because vLLM pins conflict. DeltaNet behaviour unverified. |

Gate for any new backend: it must reproduce a frozen set of modelre results (activations, patch effects, steering curves) on `tiny:qwen35-hybrid` and one real checkpoint within a declared tolerance. Its limits must appear in the `limitations` field of every result it produces.

## Sources and dates

All sources are cited inline in Parts 1 and 2 with the dates given by the working parts (survey date 2026-11-09). arXiv ids carry month and year of first submission. Nothing was added or re-dated in the merge.
