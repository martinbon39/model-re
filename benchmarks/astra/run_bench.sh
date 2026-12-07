#!/usr/bin/env bash
# Blind replication of an Astra result by a fresh Claude Code session. usage: run_bench.sh c1|c2 [model]
# The session sees only a prose spec and a copy of the data, never the original scripts, reports or targets.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
B=$ROOT/benchmarks/astra
WHICH=$1; MODEL=${2:-opus}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
AGENT=${BENCH_WORK:-${TMPDIR:-/tmp}/astra_bench}/$STAMP-$WHICH/agent   # outside the repo: the targets must be out of reach
mkdir -p "$AGENT/data" "$B/transcripts"
cp "$B/SPEC_${WHICH^^}.md" "$AGENT/SPEC.md"
if [ "$WHICH" = c1 ]; then cp -r "$B/_data/diag" "$AGENT/data/diag"; else cp "$B"/_data/c2/* "$AGENT/data/"; fi
mkdir -p "$AGENT/.claude" && cp -r "$ROOT/.claude/skills" "$AGENT/.claude/skills"
cat > "$AGENT/mcp.json" <<JSON
{"mcpServers": {"modelre": {"command": "$(command -v modelre-mcp)", "args": ["--workspace", "$AGENT/../ws"], "env": {"HF_HUB_OFFLINE": "1"}}}}
JSON
TR=$B/transcripts/$STAMP-$WHICH-$MODEL.jsonl
cd "$AGENT"
PATH="$ROOT/.venv/bin:$PATH" claude -p "Read SPEC.md in the current directory and carry out the task exactly as specified. A Python environment with numpy, torch and scikit-learn is on PATH." \
  --model "$MODEL" --mcp-config mcp.json --strict-mcp-config --setting-sources project \
  --allowedTools "mcp__modelre__*" Skill Bash Read Write Edit Glob Grep \
  --disallowedTools WebFetch WebSearch Agent \
  --output-format stream-json --verbose --max-budget-usd 20 > "$TR" || true
cd "$ROOT"
python "$B/grade.py" "$WHICH" "$TR" "$AGENT/../ws" | tee "${TR%.jsonl}.grade.txt"
