"""CLI over the same registry as the MCP server.

  modelre tools [--family F]                 list tools
  modelre schema <tool>                      input schema and description
  modelre call <tool> '<json args>'          run a tool, print the envelope
  modelre call <tool> @args.json             args from a file
  modelre ledger [--last N]                  recent results
Workspace: --workspace DIR or $MODELRE_WORKSPACE (default ./.modelre). Handles persist across invocations; models are
rebuilt from their recorded source and edit lineage.
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="modelre", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tools")
    t.add_argument("--family", default=None)
    s = sub.add_parser("schema")
    s.add_argument("tool")
    c = sub.add_parser("call")
    c.add_argument("tool")
    c.add_argument("args", nargs="?", default="{}")
    lg = sub.add_parser("ledger")
    lg.add_argument("--last", type=int, default=20)
    a = ap.parse_args(argv)

    import modelre
    from .registry import TOOLS, call
    from .workspace import Workspace
    modelre.load_tools()
    if a.cmd == "tools":
        for spec in TOOLS.values():
            if a.family is None or spec.family == a.family:
                print(f"{spec.family:11s} {spec.name:26s} {spec.description.splitlines()[0]}")
        return 0
    if a.cmd == "schema":
        if a.tool not in TOOLS:
            print(f"no tool {a.tool}", file=sys.stderr)
            return 2
        spec = TOOLS[a.tool]
        print(spec.description + "\n")
        print(json.dumps(spec.input_schema(), indent=1))
        return 0
    ws = Workspace(a.workspace)
    if a.cmd == "ledger":
        env = call(ws, "list_results", {"last": a.last})
    else:
        raw = a.args
        if raw.startswith("@"):
            raw = open(raw[1:]).read()
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"arguments are not JSON: {e}", file=sys.stderr)
            return 2
        env = call(ws, a.tool, args)
    print(json.dumps(env, indent=1, default=str))
    return 0 if env.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
