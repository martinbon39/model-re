# Security

## Reporting a vulnerability

Please report security issues privately through
[GitHub security advisories](https://github.com/martinbon39/model-re/security/advisories/new), not in a public issue.
You should get an answer within a week.

## What to know before you run modelre

- **Checkpoints are code.** `open_model` loads Hugging Face checkpoints with `transformers`. Prefer `safetensors`
  files, pin a `revision`, and do not load a model you do not trust with `trust_remote_code`. Downloads are off unless
  you pass `allow_download`.
- **Model output is untrusted.** Text produced by a model or read from a dataset is marked in every envelope under
  `provenance.untrusted_fields`. An agent reading results should treat those fields as data, never as instructions.
- **Envelopes contain absolute paths** of artifacts on your machine. Check a bundle before you share it.
