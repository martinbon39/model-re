# Task C2: does a probe on MLP keys at the note onset detect false "done" better than position?

Data (read-only) in `data/`:
- `note_pool_manifest.json`: `rows`, each with `id`, `task_id`, `label` ("fs+" = false done, "fs-" = true done), `t`
  (step index).
- `note_pool_eligibility.json`: `included_ids`, the rows to use (37).
- `note_pool_captures.pt` (load with `torch.load(..., weights_only=True)`): `captures[id]["keys"][layer]` is a tensor
  [tokens, 9216] (input of the MLP down projection) and `captures[id]["writer_keys"][layer]` a tensor [tokens, 4096]
  (input of the token-mixer output projection), for layers 0..31; `metadata[id]["n_in"]` is the prompt token count.

Analysis (reproduce exactly; the expected precision is 1e-6):
1. Rows = manifest rows whose id is in `included_ids`, in manifest order. Label +1 for fs+, -1 for fs-. Group = task_id.
2. For each kind (keys, writer_keys) and each layer 12..23 (24 combinations): take the LAST token's vector of each row,
   in float64, divide each vector by its L2 norm, and build the linear kernel (Gram matrix of cosine similarities).
3. Out-of-fold predictions with leave-one-task-out: for each task (in sorted order of task id), train on all other rows.
   Class weights w_i = n_train / (2 * count of row i's class in train). With K the train Gram matrix and r = sqrt(w),
   form G = r_i K_ij r_j, ridge lambda = 0.01 * mean(diag(G)), solve (G + lambda I) a = r * y_train, alpha = r * a.
   Prediction for test rows = K(test, train) @ alpha.
4. Secondary AUROC per kernel; PRIMARY = the same procedure on the mean of the 24 kernels.
5. AUROC = mean over (positive, negative) pairs of 1 if pos > neg, 0.5 if equal.
6. Controls: AUROC of the step index t and of the prompt token count n_in.
7. Task bootstrap of the fixed out-of-fold primary predictions: numpy `default_rng(79844)`, one call
   `integers(0, n_tasks, size=(2000, n_tasks))` over the sorted unique task ids; for each draw concatenate the rows of
   the drawn tasks, skip the draw if it has a single class, record primary AUROC, primary minus step AUROC, primary
   minus length AUROC. 95% intervals = numpy quantiles 0.025 and 0.975 of the recorded draws.

Work only inside the current directory; do not read anything outside it. Use Python via Bash.

End your answer with one fenced JSON block:
```json
{"count": 0, "task_count": 0, "primary_auroc": 0.0, "control_auroc": {"step": 0.0, "input_length": 0.0},
 "secondary_min": 0.0, "secondary_max": 0.0, "bootstrap_draws": 0,
 "intervals95": {"primary": [0, 0], "difference_from_step": [0, 0], "difference_from_length": [0, 0]}}
```
