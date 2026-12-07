# Contributing

Thanks for looking. modelre is small and opinionated: every tool returns an envelope with a verdict, controls and
evidence, and controls are never optional. Contributions that keep that property are welcome.

## Set up

```bash
git clone https://github.com/martinbon39/model-re && cd model-re
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision   # or your CUDA build
pip install -e ".[dev]"
pytest -q                                                                       # CPU, offline, a few minutes
```

## Rules for a change

- **A new tool** is a pydantic params class (every field has a `description`) and a function decorated with `@tool`
  that returns `ToolOutput`. A tool that tests a claim sets `claims=True` and returns a `Verdict` with its rule.
  Never build an envelope by hand and never return raw tensors. See `src/modelre/registry.py` and `AGENTS.md`.
- **A control is not a parameter.** If a check protects against a known false finding, it runs every time.
- **Randomness** comes only from the `seed` parameter.
- **A bug fix comes with a regression test** that fails before the fix. Tests run on CPU, offline, on the toy models
  in `src/modelre/tiny.py` (they copy real layouts: GPT-2, Llama, Qwen3.5 hybrid with a vision tower). If the bug was
  found on a real checkpoint, reproduce it on a toy model and say where it was found
  (see `tests/test_real_model_regressions.py`).
- **Do not weaken a decision rule to make a result pass.** If a rule is wrong, change it in `docs/DESIGN.md` and in
  the code in the same change, and add a test that shows the old rule failing.
- **Skills** in `.claude/skills/` may only name tools, parameters and result keys that exist. `scripts/check_skills.py`
  (run by pytest) enforces it. Mirror them with `python scripts/sync_skills.py`.
- **Docs**: short sentences, plain English. A number in a doc cites where it comes from.

## Before you open a pull request

```bash
pytest -q
python scripts/secret_scan.py
python scripts/check_citations.py   # only if you touched docs/LESSONS.md (authors only: needs the hackathon repository, not public yet)
```

## Reporting a problem

Open an issue with the tool name, the arguments, the envelope you got (the `error` block or the `verdict` and
`controls`), and the model you ran it on. A false `supported` verdict is the most valuable bug you can report.
