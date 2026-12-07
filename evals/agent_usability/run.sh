#!/usr/bin/env bash
# Fresh Claude Code session with ONLY the modelre MCP server and the repo skills; no shell, no file reads.
# usage: bash evals/agent_usability/run.sh [model] [make_mystery args...]   (from the repo root, venv active)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=${1:-opus}
shift || true
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
WORK=$ROOT/evals/agent_usability/work/$STAMP
AGENT=$WORK/agent
mkdir -p "$AGENT/.claude" "$ROOT/evals/agent_usability/transcripts"
python "$ROOT/evals/agent_usability/make_mystery.py" "$WORK" "$@"
cp "$WORK/truth.json" "$ROOT/evals/agent_usability/transcripts/$STAMP-$MODEL.truth.json"
cp -r "$ROOT/.claude/skills" "$AGENT/.claude/skills"
cat > "$AGENT/mcp.json" <<JSON
{"mcpServers": {"modelre": {"command": "$(command -v modelre-mcp)", "args": ["--workspace", "$WORK/ws"],
 "env": {"HF_HUB_OFFLINE": "1"}}}}
JSON
PROMPT=$(sed "s#CHECKPOINT_PATH#$WORK/mystery#" "$ROOT/evals/agent_usability/question.md")
TR=$ROOT/evals/agent_usability/transcripts/$STAMP-$MODEL.jsonl
cd "$AGENT"
claude -p "$PROMPT" --model "$MODEL" --mcp-config mcp.json --strict-mcp-config --setting-sources project \
  --allowedTools "mcp__modelre__*" Skill \
  --disallowedTools Bash Read Edit Write Glob Grep WebFetch WebSearch Agent NotebookEdit \
  --output-format stream-json --verbose --max-budget-usd 15 > "$TR" || true
cd "$ROOT"
python evals/agent_usability/check_answer.py "$TR" "$WORK/truth.json" "$WORK/ws" | tee "${TR%.jsonl}.grade.txt"
