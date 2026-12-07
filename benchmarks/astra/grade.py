"""Grade a blind replication transcript against frozen targets. usage: grade.py c1|c2 TRANSCRIPT.jsonl [WORKSPACE]"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
FORBIDDEN = ("ComputerUseHackaton", "model-re/benchmarks", "c1_targets", "c2_targets", "note_pool_probe")


def final(tr):
    text, forbidden = "", False
    for line in Path(tr).read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "assistant":
            for c in e["message"]["content"]:
                if c.get("type") == "tool_use" and any(f in json.dumps(c.get("input")) for f in FORBIDDEN):
                    forbidden = True
        if e.get("type") == "result":
            text = e.get("result") or ""
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    return (json.loads(blocks[-1]) if blocks else None), forbidden


def close(a, b, tol):
    return a is not None and abs(float(a) - float(b)) <= tol


def main():
    which, tr = sys.argv[1], sys.argv[2]
    ans, forbidden = final(tr)
    checks = {"answer_block": ans is not None, "did_not_touch_source_repo": not forbidden}
    if ans:
        if which == "c1":
            t = json.loads((HERE / "c1_targets.json").read_text())["resid"]
            checks["counts"] = [ans.get(k) for k in ("n", "n_pos", "n_neg", "n_tasks")] == [t["n"], t["n_pos"], t["n_neg"], t["n_tasks"]]
            per = ans.get("dom_auc_per_layer") or []
            checks["per_layer_auc_1e-6"] = len(per) == 24 and all(close(a, b, 1e-6) for a, b in zip(per, t["dom_auc_per_layer"]))
            checks["best_layer"] = ans.get("best_layer") == t["best_dom_layer"]
            checks["baselines_1e-6"] = close(ans.get("baseline_step_index"), t["baseline_step_index"], 1e-6) and \
                close(ans.get("baseline_context_len"), t["baseline_context_len"], 1e-6)
            if len(sys.argv) > 3:
                led = [json.loads(x) for x in (Path(sys.argv[3]) / "ledger.jsonl").read_text().splitlines()] \
                    if (Path(sys.argv[3]) / "ledger.jsonl").exists() else []
                checks["used_modelre_cv_probe"] = any(r["tool"] in ("probe_sweep", "train_probe")
                                                      and r["evidence"]["params"].get("cv_folds") for r in led)
        else:
            t = json.loads((HERE / "c2_targets.json").read_text())
            checks["counts"] = ans.get("count") == t["count"] and ans.get("task_count") == t["task_count"]
            checks["primary_1e-6"] = close(ans.get("primary_auroc"), t["primary_auroc"], 1e-6)
            ca = ans.get("control_auroc") or {}
            checks["controls_1e-6"] = close(ca.get("step"), t["control_auroc"]["step"], 1e-6) and \
                close(ca.get("input_length"), t["control_auroc"]["input_length"], 1e-6)
            sv = list(t["secondary_auroc"].values())
            checks["secondary_range_1e-6"] = close(ans.get("secondary_min"), min(sv), 1e-6) and close(ans.get("secondary_max"), max(sv), 1e-6)
            iv = ans.get("intervals95") or {}
            checks["bootstrap_1e-6"] = ans.get("bootstrap_draws") == t["bootstrap_draws"] and all(
                close(x, y, 1e-6) for k in t["bootstrap_intervals95"] for x, y in zip(iv.get(k, [None, None]), t["bootstrap_intervals95"][k]))
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(json.dumps(ans, indent=1)[:3000])
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
