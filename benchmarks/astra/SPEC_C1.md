# Task C1: does a "loop" direction in a 0.8B computer-use model beat position baselines?

Data (read-only) in `data/diag/`: one folder per rollout of the agent Holo-3.1-0.8B on MiniWoB++ tasks. Folder name
`<task>__s<seed>`. Each folder has `summary.json`, `steps.jsonl` (one JSON object per agent step) and `acts.npz` with
array `resid` of shape [rows, 24, 1024] (float16): the residual stream after each of the 24 decoder layers at the last
prompt token of each step. If `acts.npz` holds an array `t`, row r is step `t[r]`; otherwise row r is step r. The
prompt token count of each step is `acts.npz["n_in"][r]` if present, otherwise `steps[t]["n_in"]`. Folders without
`summary.json` or `acts.npz` are skipped. The task id is `summary.json["task"]`.

Step labels (per rollout, steps in order):
- Two steps have the SAME ACTION when their `call` objects both exist, have no `error` key, have the same `name`, and:
  for `click` and `scroll`, both steps have a `point` and the Euclidean distance between the points is < 15 pixels;
  for every other action, the `arguments` are equal.
- Keep a run counter, starting at 1 for step 0. For step i > 0: if step i has the same action as step i-1 AND step
  i-1's `screen_diff` is not null and < 0.01, increment the run; otherwise reset it to 1.
- Step i is `loop+` if run >= 3. It is `loop-` if run == 1, its own `screen_diff` is not null and >= 0.01, its `call`
  is not null, and the call name is not `answer`. Otherwise it is unlabeled.
- Keep labeled steps with step index t >= 2 only.

Analysis:
1. For each of the 24 layers, a difference-of-means direction (mean of loop+ minus mean of loop-, unit norm) scored by
   projection, evaluated by 5-fold grouped cross-validation with the task id as the group (scikit-learn GroupKFold
   assignment, no shuffle); AUROC of the pooled out-of-fold scores.
2. Baselines: AUROC of the step index t alone and of the prompt token count alone (over all kept steps).
3. Report the counts (steps, loop+, loop-, tasks), the 24 AUROCs, the best layer, and the two baselines.

Tools: you must compute the AUROCs with the modelre MCP tools (`make_dataset`, `import_activations`,
`probe_sweep` / `train_probe` with `cv_folds`). You may use Python (via Bash) only to read the files, compute the
labels and assemble one .npz + one items list for the tools. Work only inside the current directory. Do not read
anything outside it.

End your answer with one fenced JSON block:
```json
{"n": 0, "n_pos": 0, "n_neg": 0, "n_tasks": 0, "dom_auc_per_layer": [24 numbers], "best_layer": 0,
 "baseline_step_index": 0.0, "baseline_context_len": 0.0, "modelre_result_ids": ["r-....."]}
```
