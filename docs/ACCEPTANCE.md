# Acceptance criteria (written before building, 2026-11-09)

Each item is checkable. "Check" says how. Iteration cap: 3 build/verify rounds per phase. Two rounds without a newly
passing item: stop and report.

| ID | Criterion | Check |
|---|---|---|
| A1 | Every MCP tool has a JSON input schema, a description an LLM can act on (what it answers, when to use it, what it returns, its controls, its limits) and returns the envelope `{ok, tool, result, evidence, controls, verdict, limitations, next_steps, provenance}` or a structured error `{ok:false, error:{code, message, hint, next_tools}}`. | `pytest tests/test_catalog.py` iterates over every registered tool |
| A2 | The test suite is green on CPU, offline, with no download. | `pytest -q` exit 0 |
| A3 | Planted-effect end to end: on a tiny model with a planted rank-one MLP edit that writes a direction `d` at a trigger token, the tools (a) locate the edited layer and recover `d` from a weight diff (cos > 0.95), (b) find `d` with a probe that beats every baseline on a held-out split (cos > 0.8), (c) show a dose response when steering along it that exceeds the random-direction band, (d) show ablating it removes the downstream effect while ablating random directions does not. | `pytest tests/test_e2e_planted.py` |
| A4 | Fake effects are rejected: (a) a label that is a function of sequence length or position gets verdict `confounded` from the probe tool, (b) a random direction gets verdict `not_supported` from the steering tool, (c) a paired comparison whose CI lower bound is <= 0 gets `no_detectable_gain`. | same e2e file |
| A5 | Every result is appended to a ledger with the sha256 of the model weights and of the inputs, the seed, the tool version; an evidence bundle round-trips (export, import, verify hashes). Re-running a seeded tool yields the same result digest. | `pytest tests/test_evidence.py` |
| A6 | The MCP server starts over stdio, lists its tools, and a real MCP client can open a model and call a tool. | `pytest tests/test_mcp_stdio.py` |
| A7 | Works on the hybrid Gated DeltaNet + attention VLM layout of Qwen3.5 / Holo-3.1 (tiny random config built from the real Holo config): inventory reports layer types and the vision tower; capture works on both layer types. | `pytest tests/test_hybrid.py` |
| A8 | Skills: one per investigation recipe plus guardrails from docs/LESSONS.md, mirrored byte-identical in `.claude/skills` and `.agents/skills`. | `python scripts/check_skills.py` |
| A9 | A fresh Claude session with only the MCP server and the skills answers a reverse-engineering question about a mystery model correctly. Transcript recorded. | `evals/agent_usability/` transcript + `check_answer.py` exit 0 |
| A10 | A fresh-context reviewer (did not write the code) passes the repo against A1 to A9. | verdict pasted in REPORT.md |
| A11 | No secrets in the tree or history; Apache-2.0 LICENSE; README fit to be public. | `python scripts/secret_scan.py` exit 0 |
| A12 | docs: REA_STUDY, FIELD_SURVEY, LESSONS (every item cited path:line), DESIGN, ASTRA_BENCH (protocol + CPU part run). | files exist; LESSONS citations resolved by `scripts/check_citations.py` |
