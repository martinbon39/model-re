# AGENTS.md

Guide for AI agents working ON this repository (to use the tools, see README.md and `.claude/skills/investigate-model`).

## Layout
- `src/modelre/`: library. `registry.py` (the only place envelopes are built), `envelope.py` (verdicts, controls,
  evidence levels, errors), `workspace.py` (handles, artifacts, ledger), `models.py` (loading, architecture map,
  sites), `hooks.py` (captures and interventions), `metrics.py`, `stats.py`, `probing.py`, `weights.py`, `tiny.py`
  (offline toy models), `tools/t_*.py` (one module per family), `mcp_server.py`, `cli.py`.
- `tests/`: CPU, offline. `planted.py` plants a known mechanism with raw torch; the e2e tests must recover it.
- `.claude/skills/` (canonical) mirrored to `.agents/skills/` by `scripts/sync_skills.py`.
- `evals/agent_usability/`: fresh-agent evaluation (costs API money; run by hand).
- `examples/`: `quickstart.py` (offline, seconds) and `qwen_0.8b/` (a real model end to end on CPU; outputs committed).
- `docs/`: ACCEPTANCE, DESIGN, LESSONS, REA_STUDY, FIELD_SURVEY, ASTRA_BENCH, DEVELOPMENT_NOTES.
- A bug found on a real checkpoint gets a toy-model regression test in `tests/test_real_model_regressions.py`.

## One way
- A new tool: a pydantic params class (every field has a description) + a function decorated with `@tool` returning
  `ToolOutput`. Tools that test a claim set `claims=True` and return a `Verdict` with its rule. Never build an envelope
  by hand, never return raw tensors, never add a control as an opt-in parameter.
- Randomness: always from the `seed` parameter.
- Activations cross module boundaries as CPU float32 (captures do this).
- Skills mention only tools, parameters and keys that exist (`scripts/check_skills.py`, run by pytest).

## Checks (all must pass before a commit)
```bash
pytest -q                       # includes the catalog, skills and secret checks
python scripts/check_citations.py
```
