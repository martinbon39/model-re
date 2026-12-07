---
name: replay-agent
description: Recipe to study the internals of an LLM agent's decisions (computer-use, tool-use, web agents) from recorded trajectories with modelre: rebuild exactly what the agent saw at each step, label decisions, control for the step-number confound, and keep offline findings separate from online effects. Use when the behavior to explain happens inside an agent loop (stopping early, false "done", loops, wrong clicks).
---

# Replay agent trajectories

## 1. Rebuild the inputs exactly

- `replay_trajectories` with one episode per task: `steps[t].messages` must be the exact messages the agent was
  served at step t (system prompt, history truncation, images), `action` the recorded output.
- Fidelity check before any number: the rendered prompt must equal what the serving logs show, and the token count
  must match the server's prompt token count. Message equality checks the reconstruction; token-count equality checks
  the processor. They are different checks; do both (L-43).
- Multimodal agents: give each step's screenshots in `steps[t].images` (one `{"type": "image"}` content part per
  image). They go through the model's processor at the file's resolution, so resize them the way the server did
  first; `model_inventory` must say `image_inputs: available`.

## 2. Labels and nuisances

- Label the decision of interest per step (e.g. final "done" true vs false from the benchmark's checker). Check the
  labels against the task definition: some "false done" were infeasible tasks where answering was correct (L-04).
- `meta.step`, `meta.n_steps`, `meta.steps_left`, `meta.is_last` are added automatically. Final steps differ from
  earlier ones in length and position; probes must beat them (see `find-direction`).
- `group` = episode. Never let steps of one episode straddle splits.

## 3. Offline vs online

- Everything on replays is offline evidence about the model's internals given those inputs.
- An online claim (the agent behaves differently) needs an online run: same tasks, same server, same seeds, both arms,
  paired comparison. Offline screens did not predict the online score in our study (L-45).
- An online drop must be attributed: count the episodes where your mechanism was actually exercised (L-46).
