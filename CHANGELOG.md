# Changelog

## 0.1.0 (2026-12-07): first public release

- 44 tools in 14 families (models, data, capture, probes, causal, features, weights, evaluation, rigor), served as
  an MCP server, a CLI and a Python library. Every tool returns one envelope: verdict with its rule, controls,
  evidence level, limitations, next steps and a hashed evidence record.
- Image inputs for vision-language models (Qwen3.5 family).
- 8 agent skills for Claude Code and Codex, checked against the tool catalog by the tests.
- Planted-mechanism tests on toy Llama and Qwen3.5 hybrid models, a measured false-positive rate for the causal
  tools, an end-to-end run on Qwen3.5-0.8B with committed outputs, an agent-usability eval and a blind replication
  bench. Build report: [docs/DEVELOPMENT_NOTES.md](docs/DEVELOPMENT_NOTES.md).
