"""Tools: behavioral evaluation, paired comparisons, preregistration, audits, evidence bundles, unknowns."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from .. import stats
from ..envelope import EVIDENCE_RANK, EVIDENCE_LEVELS, Control, NextStep, ToolError, ToolOutput, Verdict, digest
from ..metrics import score
from ..registry import tool
from ..workspace import Workspace, now_iso, sha256_file
from .common import P, Seeded, get_items, get_model, load_json, save_json
from .t_causal import METRIC_DOC

GAIN_RULE = ("gain iff the lower bound of the paired 95% CI of (b - a) is > 0 (higher_is_better) or the upper bound < 0 "
             "(lower is better), on >= 10 independent groups, and the protected set (when given) is not harmed")


class ScoreBehavior(Seeded):
    model: str = Field(...)
    dataset: str = Field(...)
    split: str | None = Field(None)
    metric: dict = Field(..., description=METRIC_DOC)
    name: str | None = Field(None, description="Saves per-item scores as scores:<name> for compare_scores.")


@tool("score_behavior", "eval", ScoreBehavior, read_only=True)
def score_behavior(ws: Workspace, p: ScoreBehavior) -> ToolOutput:
    """Score a model on a dataset with a behavior metric; per-item scores are saved for paired comparisons.

    Use when: measuring a baseline before any intervention, or scoring several models on identical items.
    Returns: mean with a cluster-bootstrap CI, per-item scores handle, a few generations (untrusted) for generate_match.
    When every item has a 0/1 label: the mean per label and the AUC of the score against the label (cluster CI),
    so you can see whether the model's own behavior tracks the concept before probing its internals.
    """
    lm = get_model(ws, p.model)
    items = get_items(ws, p.dataset, p.split)
    out = score(lm, items, p.metric)
    s = out["scores"]
    ci = stats.bootstrap_mean(s, [it["group"] for it in items], seed=p.seed)
    hid = ws.new_id("scores", p.name)
    rows = [{"id": it["id"], "group": it["group"], "score": float(v)} for it, v in zip(items, s)]
    path, sha = save_json(ws, hid, {"rows": rows, "metric": p.metric, "model": ws.get(p.model, "model").id,
                                    "dataset": ws.get(p.dataset, "dataset").id, "split": p.split})
    ws.put("scores", hid, {"path": path, "model": ws.get(p.model, "model").id, "dataset": ws.get(p.dataset, "dataset").id,
                           "split": p.split, "metric": p.metric, "n": len(rows)}, sha256=sha)
    res = {"handle": hid, "mean": ci, "n": len(items), "samples": out["samples"][:5]}
    labels = [it.get("label") for it in items]
    if all(v in (0, 1, True, False) for v in labels) and len(set(map(int, labels))) == 2:
        y = np.array([int(v) for v in labels])
        groups = [it["group"] for it in items]
        res["by_label"] = {str(k): stats.bootstrap_mean(s[y == k], [g for g, yy in zip(groups, y) if yy == k],
                                                         seed=p.seed) for k in (0, 1)}
        res["separates_labels"] = {**stats.auc_ci(s, y, groups, seed=p.seed),
                                   "note": "AUC of the per-item score against the dataset's binary label"}
    return ToolOutput(result=res,
                      inputs={"model": ws.get(p.model, "model").id, "dataset": ws.get(p.dataset, "dataset").id},
                      untrusted_fields=["samples"], seed=p.seed, artifacts=[path])


def _paired_verdict(a, b, groups, higher_is_better, seed, binary):
    d = stats.paired_diff(a, b, groups, seed=seed)
    res = {"paired": d}
    if binary:
        res["mcnemar"] = stats.mcnemar_exact(a >= 0.5, b >= 0.5)
    good = d["lo"] > 0 if higher_is_better else d["hi"] < 0
    label = "gain" if good else "no_detectable_gain"
    reasons = [f"b - a = {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] over {d['n']} items / {d['n_clusters']} clusters"]
    if binary:
        reasons.append(f"McNemar: a-only {res['mcnemar']['a_only']}, b-only {res['mcnemar']['b_only']}, p = {res['mcnemar']['p_value']:.4f}")
    return label, reasons, res


class CompareModels(Seeded):
    model_a: str = Field(..., description="Reference (e.g. original).")
    model_b: str = Field(..., description="Candidate (e.g. edited).")
    dataset: str = Field(..., description="Items on which the claim is made.")
    split: str | None = Field(None, description="'test' for a confirmatory claim.")
    metric: dict = Field(..., description=METRIC_DOC)
    higher_is_better: bool = Field(True, description="Direction of improvement for the metric on this dataset.")
    protected_dataset: str | None = Field(None, description="Items that must not degrade (e.g. true 'done'); reported with its own CI.")
    prereg: str | None = Field(None, description="Preregistration handle this comparison executes (checked by audit_result).")


@tool("compare_models", "eval", CompareModels, claims=True)
def compare_models(ws: Workspace, p: CompareModels) -> ToolOutput:
    """Paired comparison of two models on the same items: cluster-bootstrap CI of the difference, McNemar for binary metrics.

    Use when: claiming an edit, merge or fine-tune changes behavior. The decision rule is fixed: a gain only when the
    CI lower bound is above 0. Also reports the protected set (selectivity) and warns about regression to the mean
    when the items were selected because model_a failed on them (meta.selected_on_failure): without any change, only
    half of the selected failures repeat on a re-run.
    """
    la, lb = get_model(ws, p.model_a), get_model(ws, p.model_b)
    items = get_items(ws, p.dataset, p.split)
    groups = [it["group"] for it in items]
    a, b = score(la, items, p.metric)["scores"], score(lb, items, p.metric)["scores"]
    binary = p.metric["type"] == "generate_match"
    label, reasons, res = _paired_verdict(a, b, groups, p.higher_is_better, p.seed, binary)
    controls = [Control("same_items_both_models", len(a), True, detail="paired by construction")]
    lim = []
    if any(it.get("meta", {}).get("selected_on_failure") for it in items):
        lim.append("items were selected on model_a failures: part of any improvement is regression to the mean; "
                   "compare against a re-run of model_a, not its recorded failure")
    if p.split != "test":
        lim.append(f"split {p.split!r}: exploratory unless the test split is used once under a preregistration")
    if p.protected_dataset:
        prot = get_items(ws, p.protected_dataset, p.split)
        pa_, pb_ = score(la, prot, p.metric)["scores"], score(lb, prot, p.metric)["scores"]
        pd_ = stats.paired_diff(pa_, pb_, [it["group"] for it in prot], seed=p.seed)
        res["protected"] = pd_
        harmed = pd_["hi"] < 0 if p.higher_is_better else pd_["lo"] > 0
        controls.append(Control("protected_not_harmed", pd_["mean"], not harmed, 0.0,
                                "protected-set change CI must not lie entirely on the harmful side"))
        if label == "gain" and harmed:
            label = "no_detectable_gain"
            reasons.append("protected set is harmed")
    else:
        controls.append(Control("protected_set_given", False, False, True,
                                "no protected set: a gain here may come with the same loss elsewhere (every lever we "
                                "found that cut false 'done' also cut true 'done')"))
    res.update({"mean_a": float(a.mean()), "mean_b": float(b.mean()), "n": len(items)})
    from .t_causal import _cluster_guard
    label = _cluster_guard(label, groups, controls, reasons)
    return ToolOutput(result=res, verdict=Verdict(label, GAIN_RULE, reasons), controls=controls, limitations=lim,
                      inputs={"model_a": ws.get(p.model_a, "model").id, "model_b": ws.get(p.model_b, "model").id,
                              "dataset": ws.get(p.dataset, "dataset").id}
                             | ({"prereg": ws.get(p.prereg, "prereg").id} if p.prereg else {}),
                      seed=p.seed, evidence_level="held_out_interventional" if p.split == "test" else "interventional")


class CompareScores(Seeded):
    scores_a: str = Field(...)
    scores_b: str = Field(...)
    higher_is_better: bool = Field(True)
    binary: bool = Field(False, description="Scores are 0/1 outcomes (adds McNemar).")


@tool("compare_scores", "eval", CompareScores, claims=True)
def compare_scores(ws: Workspace, p: CompareScores) -> ToolOutput:
    """Paired comparison of two saved score sets (from score_behavior), matched by item id. Same rule as compare_models.

    Use when: scores came from different sessions or from an external harness imported as a dataset of scores.
    """
    A = load_json(ws.get(p.scores_a, "scores").meta["path"])["rows"]
    B = load_json(ws.get(p.scores_b, "scores").meta["path"])["rows"]
    bmap = {r["id"]: r for r in B}
    common = [r for r in A if r["id"] in bmap]
    if len(common) < 2:
        raise ToolError("incompatible", "fewer than 2 items in common")
    a = np.asarray([r["score"] for r in common])
    b = np.asarray([bmap[r["id"]]["score"] for r in common])
    label, reasons, res = _paired_verdict(a, b, [r["group"] for r in common], p.higher_is_better, p.seed, p.binary)
    from .t_causal import _cluster_guard
    cg: list = []
    label = _cluster_guard(label, [r["group"] for r in common], cg, reasons)
    lim = [] if len(common) == len(A) == len(B) else [f"only {len(common)} items matched (a: {len(A)}, b: {len(B)})"]
    return ToolOutput(result={**res, "n_matched": len(common)}, verdict=Verdict(label, GAIN_RULE, reasons),
                      controls=[Control("all_items_matched", len(common), len(common) == len(A) == len(B))] + cg,
                      limitations=lim, seed=p.seed, evidence_level="interventional",
                      inputs={"scores_a": ws.get(p.scores_a, "scores").id, "scores_b": ws.get(p.scores_b, "scores").id})


# ------------------------------------------------------------------------------------------------ rigor
class Preregister(P):
    name: str = Field(..., description="Short name, e.g. 'merge_test'.")
    hypothesis: str = Field(..., description="The claim, falsifiable, in one or two sentences.")
    primary_tool: str = Field(..., description="Tool whose verdict decides, e.g. 'compare_models'.")
    primary_args: dict = Field(..., description="Exact arguments that will be run (models, dataset, split, metric...).")
    decision_rule: str = Field(..., description="What counts as success, stated before seeing the result.")
    secondary: list[str] = Field([], description="Secondary analyses (reported, never used to rescue the primary).")


@tool("preregister", "rigor", Preregister)
def preregister(ws: Workspace, p: Preregister) -> ToolOutput:
    """Freeze a hypothesis, the exact analysis and the decision rule BEFORE running it; hashed and timestamped in the ledger.

    Use when: about to touch the test split or make a claim others will rely on. audit_result later checks that the
    primary result exists, came after the preregistration, used the same arguments, and reports the verdict whatever it
    is. Changing the analysis after seeing data is allowed only as a new, dated amendment.
    """
    if p.primary_tool not in __import__("modelre.registry", fromlist=["TOOLS"]).TOOLS:
        raise ToolError("invalid_params", f"unknown tool {p.primary_tool}")
    body = p.model_dump()
    body["created"] = now_iso()
    body["ledger_position"] = len(ws.ledger())
    sha = digest(body)
    hid = ws.new_id("prereg", p.name)
    if any(h.id == hid for h in ws.list("prereg")):
        raise ToolError("invalid_params", f"{hid} exists: preregistrations are immutable", hint="use a new name (e.g. name_amend1)")
    path, _ = save_json(ws, hid, body)
    ws.put("prereg", hid, {"path": path, **{k: body[k] for k in ("hypothesis", "primary_tool", "created", "ledger_position")}},
           sha256=sha, overwrite=False)
    return ToolOutput(result={"handle": hid, "sha256": sha, "created": body["created"],
                              "ledger_position": body["ledger_position"]}, inputs={"prereg": hid},
                      next_steps=[NextStep(p.primary_tool, "run exactly the registered arguments, plus prereg=<handle> when supported"),
                                  NextStep("audit_result", "check the result against this preregistration")])


def _same_args(reg: dict, ran: dict) -> list[str]:
    diffs = []
    for k, v in reg.items():
        if k == "prereg":
            continue
        rv = ran.get(k)
        rv_s, v_s = json.dumps(rv, sort_keys=True, default=str), json.dumps(v, sort_keys=True, default=str)
        if rv_s != v_s:
            # handle ids may be given with or without kind prefix
            if isinstance(v, str) and isinstance(rv, str) and (rv.endswith(":" + v) or v.endswith(":" + rv)):
                continue
            diffs.append(k)
    return diffs


class Audit(P):
    result_id: str = Field(..., description="Ledger id, e.g. 'r-00012'.")
    prereg: str | None = Field(None, description="Preregistration handle the result should execute.")
    family_tools: list[str] | None = Field(None, description="Tools counted as the same family of tests for multiple comparisons (default: same tool).")


@tool("audit_result", "rigor", Audit, read_only=True, claims=True)
def audit_result(ws: Workspace, p: Audit) -> ToolOutput:
    """Audit a ledger result: controls passed, held-out split, preregistration respected, number of similar tests run.

    Use when: before reporting any claim, or when reviewing someone else's workspace. Counts every earlier result of
    the same tool on the same data (forking paths): a 'supported' verdict after 15 tries is weaker than after 1.
    """
    r = ws.find_result(p.result_id)
    issues, controls = [], []
    failed = [c["name"] for c in r["controls"] if c["passed"] is False]
    controls.append(Control("controls_all_passed", failed or "all", not failed))
    if failed:
        issues.append(f"failed controls: {failed}")
    split = r["evidence"]["params"].get("split") or r["evidence"]["params"].get("eval_split")
    held = split == "test"
    controls.append(Control("used_test_split", split, held))
    if not held:
        issues.append(f"result computed on split {split!r}, not the held-out test split")
    fam = set(p.family_tools or [r["tool"]])
    ledger = ws.ledger()
    idx = next(i for i, x in enumerate(ledger) if x["result_id"] == p.result_id)
    ds = {v.get("handle") for v in r["evidence"]["inputs"].values()}
    tries = [x for x in ledger[: idx + 1] if x["tool"] in fam and ds & {v.get("handle") for v in x["evidence"]["inputs"].values()}]
    n_tries = len(tries)
    controls.append(Control("tests_in_family", n_tries, n_tries <= 3, 3,
                            "earlier results of the same tool on overlapping inputs (garden of forking paths)"))
    if n_tries > 3:
        issues.append(f"{n_tries} tests of this family on overlapping inputs: correct for multiple comparisons")
    test_reads = [x for x in ledger[: idx + 1] if (x["evidence"]["params"].get("split") == "test"
                                                     or x["evidence"]["params"].get("eval_split") == "test")
                  and ds & {v.get("handle") for v in x["evidence"]["inputs"].values()}]
    controls.append(Control("test_split_reads", len(test_reads), len(test_reads) <= 1, 1,
                            "results that read the test split of overlapping inputs, up to this one: a held-out split is "
                            "spent by every read"))
    if len(test_reads) > 1:
        issues.append(f"the test split was read {len(test_reads)} times on these inputs: it is no longer held out")
    if r["tool"] == "probe_sweep":
        issues.append("probe_sweep selects a maximum; it is never confirmatory")
    if p.prereg:
        h = ws.get(p.prereg, "prereg")
        body = load_json(h.meta["path"])
        before = body["ledger_position"] <= idx
        same_tool = body["primary_tool"] == r["tool"]
        diffs = _same_args(body["primary_args"], r["evidence"]["params"])
        prior = [x for x in ledger[body["ledger_position"]: idx] if x["tool"] == r["tool"]]
        controls += [Control("prereg_before_result", before, before),
                     Control("prereg_same_tool", r["tool"], same_tool, body["primary_tool"]),
                     Control("prereg_same_args", diffs or "identical", not diffs),
                     Control("first_run_after_prereg", len(prior), len(prior) == 0, 0,
                             "earlier runs of the primary tool after preregistration mean the reported one may be cherry-picked")]
        if not (before and same_tool and not diffs):
            issues.append("result does not execute the preregistration as written")
        if prior:
            issues.append(f"{len(prior)} earlier run(s) of {r['tool']} after preregistration")
    else:
        issues.append("no preregistration given: treat as exploratory")
    lvl = r.get("evidence_level", "observational")
    label = "supported" if not issues and r["verdict"]["label"] in ("supported", "gain") else (
        "inconclusive" if r["verdict"]["label"] in ("supported", "gain") else "not_supported")
    return ToolOutput(result={"audited": p.result_id, "tool": r["tool"], "original_verdict": r["verdict"],
                              "evidence_level": lvl, "issues": issues, "n_tests_in_family": n_tries},
                      verdict=Verdict(label, "supported iff the original verdict is supported/gain, every control passed, "
                                             "the test split was used, a preregistration was executed as written on its first "
                                             "run, and <= 3 tests of the family were run", issues),
                      controls=controls, evidence_level=lvl)


class PowerCheck(P):
    n_clusters: int = Field(..., ge=2, description="Independent units per arm (tasks, episodes).")
    k_per_cluster: int = Field(1, ge=1, description="Items per cluster (e.g. runs per task).")
    baseline_rate: float | None = Field(None, gt=0, lt=1, description="For a binary outcome: expected rate in the reference arm.")
    sd: float | None = Field(None, gt=0, description="For a continuous outcome: per-item SD of the paired difference.")
    icc: float = Field(0.0, ge=0, le=1, description="Intra-cluster correlation (0 = items independent).")
    paired_correlation: float = Field(0.5, ge=0, lt=1, description="Correlation of the two arms' outcomes on the same item (binary case).")
    target_effect: float | None = Field(None, description="The effect you hope to detect, in outcome units (e.g. 0.10 = 10 points).")


@tool("power_check", "eval", PowerCheck, read_only=True)
def power_check(ws: Workspace, p: PowerCheck) -> ToolOutput:
    """Minimum detectable effect (80% power, two-sided 5%) of a paired comparison BEFORE running it.

    Use when: planning an evaluation or preregistering. If the effect you hope for is below the MDE, a null result
    will be uninformative: add tasks or repeats first. On 45 tasks our online MDE was 17 points, larger than every
    effect we were looking for.
    """
    from math import sqrt
    if (p.baseline_rate is None) == (p.sd is None):
        raise ToolError("invalid_params", "give exactly one of baseline_rate (binary) or sd (continuous)")
    if p.baseline_rate is not None:
        var1 = p.baseline_rate * (1 - p.baseline_rate)
        sd_diff = sqrt(2 * var1 * (1 - p.paired_correlation))
    else:
        sd_diff = p.sd
    deff = 1 + (p.k_per_cluster - 1) * p.icc
    n_eff = p.n_clusters * p.k_per_cluster / deff
    mde = (1.959964 + 0.841621) * sd_diff / sqrt(n_eff)
    ctrls = []
    if p.target_effect is not None:
        ctrls.append(Control("target_above_mde", p.target_effect, abs(p.target_effect) >= mde, mde,
                             "the hoped-for effect must be at least the MDE"))
    return ToolOutput(result={"mde": mde, "sd_of_difference": sd_diff, "design_effect": deff, "effective_n": n_eff},
                      controls=ctrls, limitations=["normal approximation; for rare binary outcomes or very few clusters "
                                                   "it is optimistic"])


class ExportBundle(P):
    path: str = Field(..., description="Output .tar.gz path.")
    result_ids: list[str] | None = Field(None, description="Results to include (default: whole ledger).")
    include_artifacts: bool = Field(True, description="Include artifacts referenced by the results (activations, deltas, datasets).")


@tool("export_evidence_bundle", "rigor", ExportBundle)
def export_evidence_bundle(ws: Workspace, p: ExportBundle) -> ToolOutput:
    """Export results, handles and artifacts into a portable, hash-manifested archive another person can verify.

    Use when: sharing a claim. The manifest lists the sha256 of every file; verify_evidence_bundle re-checks them.
    Model weights are not included (they are identified by sha256 and lineage); datasets and edit deltas are.
    """
    ledger = ws.ledger()
    sel = ledger if p.result_ids is None else [r for r in ledger if r["result_id"] in set(p.result_ids)]
    if not sel:
        raise ToolError("not_found", "no matching results")
    files: dict[str, bytes] = {}
    files["ledger.jsonl"] = "".join(json.dumps(r, sort_keys=True) + "\n" for r in sel).encode()
    files["handles.json"] = json.dumps([h.to_dict() for h in ws.list()], sort_keys=True, indent=1).encode()
    if p.include_artifacts:
        art = ws.root / "artifacts"
        for f in sorted(art.glob("*")):
            if f.is_file():
                files[f"artifacts/{f.name}"] = f.read_bytes()
    manifest = {"created": now_iso(), "n_results": len(sel),
                "files": {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}}
    files["MANIFEST.json"] = json.dumps(manifest, sort_keys=True, indent=1).encode()
    out = Path(p.path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for k, v in sorted(files.items()):
            ti = tarfile.TarInfo(k)
            ti.size = len(v)
            ti.mtime = 0
            tf.addfile(ti, io.BytesIO(v))
    tmp.replace(out)
    return ToolOutput(result={"path": str(out), "n_results": len(sel), "n_files": len(files) - 1,
                              "bundle_sha256": sha256_file(out), "manifest_sha256": hashlib.sha256(files["MANIFEST.json"]).hexdigest()},
                      artifacts=[str(out)])


class VerifyBundle(P):
    path: str = Field(..., description="Bundle written by export_evidence_bundle.")


@tool("verify_evidence_bundle", "rigor", VerifyBundle, read_only=True)
def verify_evidence_bundle(ws: Workspace, p: VerifyBundle) -> ToolOutput:
    """Check every file of an evidence bundle against its manifest and every result's evidence_id. Never executes content.

    Use when: receiving someone's bundle, or before publishing yours. Any edit to a result changes its evidence_id.
    """
    if not Path(p.path).exists():
        raise ToolError("not_found", f"no file {p.path}")
    with tarfile.open(p.path, "r:gz") as tf:
        data = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    man = json.loads(data["MANIFEST.json"])
    bad = [k for k, s in man["files"].items() if hashlib.sha256(data.get(k, b"")).hexdigest() != s]
    extra = sorted(set(data) - set(man["files"]) - {"MANIFEST.json"})
    ids_bad = []
    for line in data["ledger.jsonl"].decode().splitlines():
        r = json.loads(line)
        rid = r.get("evidence_id")
        if rid != digest({k: v for k, v in r.items() if k not in ("result_id", "evidence_id")}):
            ids_bad.append(r["result_id"])
    ok = not bad and not extra and not ids_bad
    return ToolOutput(result={"files_checked": len(man["files"]), "mismatched": bad, "unlisted": extra,
                              "results_with_bad_evidence_id": ids_bad, "n_results": man["n_results"]},
                      controls=[Control("files_match_manifest", not bad, not bad), Control("no_unlisted_files", not extra, not extra),
                                Control("evidence_ids_valid", not ids_bad, not ids_bad)],
                      verdict=Verdict("supported" if ok else "not_supported", "every hash matches", bad + extra + ids_bad))


class RecordUnknown(P):
    question: str = Field(..., description="The open question, e.g. 'Is direction:probe_L12 causally used for stopping?'.")
    required_level: Literal["observational", "correlational", "interventional", "held_out_interventional"] = Field(
        "interventional", description="Minimum evidence level that can settle it. Causal questions need an intervention.")
    name: str | None = Field(None)


@tool("record_unknown", "rigor", RecordUnknown)
def record_unknown(ws: Workspace, p: RecordUnknown) -> ToolOutput:
    """Record an open question with the minimum evidence level that can settle it (unknowns ledger).

    Use when: you notice a gap you cannot close now, or before reporting, to list what remains open. resolve_unknown
    accepts only a ledger result at or above the required level whose verdict is decisive.
    """
    hid = ws.new_id("unknown", p.name)
    ws.put("unknown", hid, {"question": p.question, "required_level": p.required_level, "status": "open", "history": []})
    return ToolOutput(result={"handle": hid, "status": "open"}, inputs={"unknown": hid})


class ResolveUnknown(P):
    unknown: str = Field(...)
    result_id: str = Field(..., description="Ledger result that answers the question.")
    answer: str = Field(..., description="One-sentence answer.")


@tool("resolve_unknown", "rigor", ResolveUnknown)
def resolve_unknown(ws: Workspace, p: ResolveUnknown) -> ToolOutput:
    """Close an open question with a ledger result; refused if the result's evidence level is too weak or its verdict indecisive."""
    h = ws.get(p.unknown, "unknown")
    r = ws.find_result(p.result_id)
    lvl = r.get("evidence_level", "observational")
    need = h.meta["required_level"]
    decisive = r["verdict"]["label"] in ("supported", "not_supported", "gain", "no_detectable_gain", "confounded")
    if EVIDENCE_RANK[lvl] < EVIDENCE_RANK[need]:
        raise ToolError("precondition", f"{p.result_id} is {lvl} evidence; this question needs {need}",
                        hint=f"levels: {list(EVIDENCE_LEVELS)}", next_tools=["steer", "ablate_direction", "compare_models"])
    if not decisive:
        raise ToolError("precondition", f"{p.result_id} has verdict {r['verdict']['label']}: not decisive")
    hist = h.meta.get("history", []) + [{"result_id": p.result_id, "answer": p.answer, "at": now_iso()}]
    ws.update_meta(h.id, status="resolved", answer=p.answer, result_id=p.result_id, history=hist)
    return ToolOutput(result={"handle": h.id, "status": "resolved", "answer": p.answer, "by": p.result_id,
                              "evidence_level": lvl}, inputs={"unknown": h.id})


class ListUnknowns(P):
    status: Literal["open", "resolved", "all"] = Field("all", description="Which questions to list.")


@tool("list_unknowns", "rigor", ListUnknowns, read_only=True)
def list_unknowns(ws: Workspace, p: ListUnknowns) -> ToolOutput:
    """List open and resolved questions with the evidence that closed them. Report open ones as open, never as answered.

    Use when: writing a final report (every open question goes into its limitations) or resuming an investigation.
    """
    rows = [{"handle": h.id, **{k: h.meta.get(k) for k in ("question", "required_level", "status", "answer", "result_id")}}
            for h in ws.list("unknown") if p.status == "all" or h.meta.get("status") == p.status]
    return ToolOutput(result={"unknowns": rows})
