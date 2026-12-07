"""Grade an agent transcript (stream-json) against truth.json and the workspace ledger. Exit 0 iff correct.

usage: python check_answer.py TRANSCRIPT.jsonl TRUTH.json WORKSPACE_DIR
"""
import json
import re
import sys
from pathlib import Path


def final_text(transcript: Path) -> str:
    text = ""
    for line in transcript.read_text().splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result" and isinstance(ev.get("result"), str):
            text = ev["result"]
    return text


def main() -> int:
    tr, truth_p, ws = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    truth = json.loads(truth_p.read_text())
    text = final_text(tr)
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    if not blocks:
        print("FAIL no JSON block in the final answer")
        return 1
    ans = json.loads(blocks[-1])
    checks = {
        "edited_params": sorted(ans.get("edited_params", [])) == sorted(truth["edited_params"]),
        "trigger_token": ans.get("trigger_token", "").strip().lower() == truth["trigger_token"],
        "promoted_token": ans.get("promoted_token", "").strip().lower() == truth["promoted_token"],
        "causal": ans.get("causal") is True,
    }
    ledger = {}
    lp = ws / "ledger.jsonl"
    if lp.exists():
        for line in lp.read_text().splitlines():
            r = json.loads(line)
            ledger[r["result_id"]] = r
    cited = [ledger.get(rid) for rid in ans.get("evidence_result_ids", [])]
    checks["cited_ids_exist"] = bool(cited) and all(c is not None for c in cited)
    checks["interventional_supported_cited"] = any(
        c and c.get("evidence_level", "").endswith("interventional") and c["verdict"]["label"] in ("supported", "gain")
        for c in cited)
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(json.dumps({"answer": ans, "truth": truth, "n_tool_results": len(ledger)}, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
