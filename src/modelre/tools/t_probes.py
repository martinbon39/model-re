"""Tools: probes with mandatory baselines, directions."""
from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from pydantic import Field

from .. import probing, stats
from ..envelope import Control, NextStep, ToolError, ToolOutput, Verdict
from ..registry import tool
from ..workspace import Workspace
from .common import P, Seeded, get_direction, get_items, get_model, put_direction, random_unit_dirs, save_tensors, unit
from .t_data import get_acts

PROBE_RULE = ("supported iff test AUC lower bound > 0.5, AUC > p95 of shuffled-label and random-direction nulls, "
              "nuisance-only AUC < probe AUC - 0.02, the probe's AUC increment over the nuisance model has CI lower "
              "bound > 0, AUC within bins of the strongest nuisance >= 0.52, and >= 10 independent groups among evaluated items. Nuisance failures give "
              "'confounded'; CI lower bound <= 0.5 gives 'not_supported'; failing only the shuffled or random null "
              "(label decodable along almost any direction) gives 'inconclusive'.")


def _labels(items, field):
    vals = []
    for it in items:
        v = it.get(field) if field in ("label", "target") else it.get("meta", {}).get(field)
        if v is None:
            raise ToolError("precondition", f"item {it['id']} has no {field!r}")
        vals.append(v)
    uniq = sorted({str(v) for v in vals})
    if len(uniq) != 2:
        raise ToolError("precondition", f"probes need exactly 2 label values, got {uniq[:10]}",
                        hint="binarize the label in make_dataset (e.g. 1 = false 'done', 0 = true 'done')")
    pos = "1" if "1" in uniq else ("True" if "True" in uniq else uniq[1])
    return np.asarray([1 if str(v) == pos else 0 for v in vals]), pos


def _nuisance_rows(items, acts_t):
    rows = []
    nt, rp = acts_t["__n_tokens"].tolist(), acts_t["__read_pos"].tolist()
    for it, a, b in zip(items, nt, rp):
        r = {"n_tokens": a, "read_pos": b}
        for k, v in it.get("meta", {}).items():
            if isinstance(v, (int, float, bool)):
                r[k] = float(v)
        rows.append(r)
    keys = sorted({k for r in rows for k in r})
    keys = [k for k in keys if len({r.get(k) for r in rows}) > 1]
    return rows, keys


class TrainProbe(Seeded):
    acts: str = Field(..., description="Activation cache handle (from capture_activations).")
    site: str = Field(..., description="Which cached site to probe, e.g. 'L12.resid_post'.")
    label_field: str = Field("label", description="'label', or a meta key holding a binary variable.")
    method: Literal["logreg", "diffmeans"] = Field("logreg", description="L2 logistic regression, or difference of class means.")
    l2: float = Field(1e-2, description="L2 strength for logreg (on standardized features).")
    train_split: str = Field("train", description="Split used to fit the probe and orient baselines.")
    eval_split: str = Field("test", description="Held-out split the verdict is computed on. Use 'val' while exploring; 'test' once.")
    nuisance: list[str] | None = Field(None, description="Nuisance variables to test as baselines. Default: n_tokens, read_pos and every numeric meta field that varies.")
    n_shuffles: int = Field(100, ge=0, le=2000, description="Shuffled-label probes for the null distribution (100 gives p >= 0.0099).")
    n_random: int = Field(50, ge=0, le=2000, description="Random directions for the null distribution.")
    cv_folds: int | None = Field(None, ge=2, le=50, description="Grouped k-fold instead of a train/eval split: folds never "
                                 "cut a group (scikit-learn GroupKFold assignment), out-of-fold scores are pooled. Use when "
                                 "data is small; the result is then exploratory unless the folds were preregistered.")
    name: str | None = Field(None, description="Name of the probe; the direction is saved as direction:<name>.")


@tool("train_probe", "probes", TrainProbe, claims=True)
def train_probe(ws: Workspace, p: TrainProbe) -> ToolOutput:
    """Test whether a binary label is linearly decodable at a site, against every baseline that has fooled us before.

    Use when: you suspect the model represents a concept (e.g. 'this done is false') at a layer. The verdict is not
    the AUC: it is whether the probe beats (1) shuffled labels, (2) random directions, (3) a model using only nuisance
    variables (token length, read position, step number, any numeric meta), (4) itself within bins of the strongest
    nuisance. Saves the probe direction as a `direction` handle for steering and ablation.
    Returns: held-out AUC with cluster-bootstrap CI, balanced accuracy and TPR at 5% FPR (an AUC is not a detector),
    each baseline, the increment over nuisances with CI, verdict.
    Limitations: decodable is not used. A supported probe is correlational evidence; test causality with steer and
    ablate_direction, and selectivity against the protected class.
    """
    meta, T = get_acts(ws, p.acts)
    if p.site not in T:
        raise ToolError("invalid_params", f"site {p.site} not in cache", hint=f"cached: {meta['sites']}")
    items = get_items(ws, meta["dataset"])
    if len(items) != T[p.site].shape[0]:
        raise ToolError("precondition", "dataset size changed since capture", hint="re-run capture_activations")
    split = [it.get("split", "unassigned") for it in items]
    if not p.cv_folds and (p.eval_split not in split or p.train_split not in split):
        raise ToolError("precondition", f"splits {p.train_split!r}/{p.eval_split!r} not assigned on {meta['dataset']}",
                        hint="run split_dataset on the dataset (capture does not need to be re-run)",
                        next_tools=["split_dataset"])
    y, pos_label = _labels(items, p.label_field)
    rows, keys = _nuisance_rows(items, T)
    if p.nuisance is not None:
        missing = [k for k in p.nuisance if k not in keys]
        if missing:
            raise ToolError("invalid_params", f"nuisance {missing} not available or constant", hint=f"available: {keys}")
        keys = p.nuisance
    X = T[p.site].numpy().astype(np.float64)
    try:
        r = probing.run_probe(X, y, [it["group"] for it in items], split, rows, keys, method=p.method, l2=p.l2,
                              train=p.train_split, test=p.eval_split, n_shuffles=p.n_shuffles, n_random=p.n_random,
                              seed=p.seed, cv_folds=p.cv_folds)
    except ValueError as e:
        raise ToolError("precondition", str(e), hint="add items or change the split fractions")
    label, reasons = probing.verdict_from(r)
    d = torch.tensor(r["direction_raw"], dtype=torch.float32)
    dname = p.name or f"probe_{p.site.replace('.', '_')}"
    dir_id = put_direction(ws, dname, unit(d), {"kind": "probe", "site": p.site, "acts": meta and p.acts,
                                                 "label_field": p.label_field, "positive_label": pos_label,
                                                 "description": f"{p.method} probe for {p.label_field} at {p.site}"})
    probe_id = ws.new_id("probe", dname)
    path, sha = save_tensors(ws, probe_id, {"direction_raw": d})
    ws.put("probe", probe_id, {"path": path, "site": p.site, "direction": dir_id, "verdict": label}, sha256=sha)
    pr = r["probe"]
    controls = [
        Control("beats_shuffled_labels", pr["auc"], pr["auc"] > r["shuffled_auc"]["p95"], r["shuffled_auc"]["p95"]),
        Control("beats_random_directions", pr["auc"], pr["auc"] > r["random_direction_auc"]["p95"], r["random_direction_auc"]["p95"]),
        Control("beats_nuisance_model", pr["auc"], r["nuisance_auc"] < pr["auc"] - 0.02, r["nuisance_auc"],
                detail=f"nuisances: {keys}"),
        Control("increment_over_nuisance_ci_lo", r["increment_over_nuisance"]["lo"], r["increment_over_nuisance"]["lo"] > 0, 0.0),
        Control("within_strata_auc", r["within_strata"].get("auc"),
                bool(r["within_strata"].get("auc") is not None and r["within_strata"]["auc"] >= 0.52), 0.52,
                detail=f"bins of {r['within_strata'].get('variable')}"),
        Control("p_floor_ok", r["min_attainable_p"], r["min_attainable_p"] <= 0.01, 0.01,
                "smallest p-value the shuffled null can give (raise n_shuffles for a family of tests)"),
        Control("held_out_split", r["evaluation"], bool(p.cv_folds) or p.eval_split != p.train_split,
                detail="verdict computed on items not used for fitting (split or out-of-fold)"),
    ]
    res = {k: v for k, v in r.items() if k != "direction_raw"}
    res.update({"direction": dir_id, "probe": probe_id, "positive_label": pos_label, "nuisance_keys": keys,
                "probe_metrics": res.pop("probe")})
    lim = ["a decodable direction need not be used by the model: test it with steer / ablate_direction"]
    if p.cv_folds:
        lim.append("cross-validated on all items: exploratory; a confirmatory claim needs an untouched test split or preregistered folds")
    elif p.eval_split != "test":
        lim.append(f"evaluated on {p.eval_split!r}: choosing a site or method on this split makes it no longer held out")
    return ToolOutput(result=res, verdict=Verdict(label, PROBE_RULE, reasons), controls=controls, limitations=lim,
                      inputs={"acts": ws.get(p.acts, "acts").id, "dataset": meta["dataset"]}, seed=p.seed,
                      evidence_level="correlational", artifacts=[path],
                      next_steps=[NextStep("steer", f"dose-response along {dir_id} with random controls"),
                                  NextStep("ablate_direction", f"remove {dir_id} and measure behavior and selectivity")])


class ProbeSweep(Seeded):
    acts: str = Field(..., description="Activation cache with several sites.")
    label_field: str = Field("label")
    train_split: str = Field("train")
    eval_split: str = Field("val", description="Choose the site on 'val'; confirm the chosen one with train_probe on 'test'.")
    method: Literal["logreg", "diffmeans"] = Field("logreg")
    n_random: int = Field(20, ge=0, le=500)
    cv_folds: int | None = Field(None, ge=2, le=50, description="Grouped k-fold out-of-fold evaluation instead of the split.")


@tool("probe_sweep", "probes", ProbeSweep, read_only=True)
def probe_sweep(ws: Workspace, p: ProbeSweep) -> ToolOutput:
    """Probe every cached site and tabulate AUC against the nuisance-only AUC, to pick a layer without fooling yourself.

    Use when: deciding where a concept is most decodable. Reports, per site, probe AUC, nuisance AUC and the increment
    over nuisances. Picking the max over sites is a selection: the max is biased upward, so confirm it with train_probe
    on the untouched test split.
    """
    meta, T = get_acts(ws, p.acts)
    items = get_items(ws, meta["dataset"])
    split = [it.get("split", "unassigned") for it in items]
    if not p.cv_folds and p.eval_split not in split:
        raise ToolError("precondition", f"split {p.eval_split!r} missing", next_tools=["split_dataset"])
    y, _ = _labels(items, p.label_field)
    rows, keys = _nuisance_rows(items, T)
    table = []
    for s in meta["sites"]:
        r = probing.run_probe(T[s].numpy().astype(np.float64), y, [it["group"] for it in items], split, rows, keys,
                              method=p.method, train=p.train_split, test=p.eval_split, n_shuffles=0,
                              n_random=p.n_random, seed=p.seed, n_boot=300, cv_folds=p.cv_folds)
        table.append({"site": s, "auc": r["probe"]["auc"], "single_nuisance_auc": r["single_nuisance_auc"], "auc_lo": r["probe"]["lo"], "nuisance_auc": r["nuisance_auc"],
                      "increment": r["increment_over_nuisance"]["diff"], "increment_lo": r["increment_over_nuisance"]["lo"],
                      "random_p95": r["random_direction_auc"]["p95"]})
    best = max(table, key=lambda t: t["increment"])
    return ToolOutput(result={"sites": table, "best_by_increment": best["site"], "nuisance_keys": keys,
                              "n_sites_compared": len(table)},
                      inputs={"acts": ws.get(p.acts, "acts").id}, seed=p.seed, evidence_level="correlational",
                      limitations=[f"{len(table)} sites compared on {p.eval_split!r}: the best is selected and biased upward",
                                   "no verdict here: confirm the chosen site with train_probe on 'test'"],
                      next_steps=[NextStep("train_probe", f"confirm {best['site']} on the test split")])


class MakeDirection(Seeded):
    kind: Literal["diff_means", "random", "unembed", "neuron_out", "vector", "pca"] = Field(
        ..., description="diff_means: mean(label=1) - mean(label=0) on an acts cache (train split only); random: a seeded "
                         "random unit vector; unembed: the output-embedding row of a token; neuron_out: the down-projection "
                         "column of an MLP neuron; vector: explicit values; pca: top principal component of a site.")
    name: str | None = Field(None)
    acts: str | None = Field(None, description="For diff_means / pca.")
    site: str | None = Field(None, description="For diff_means / pca.")
    label_field: str = Field("label")
    split: str | None = Field("train", description="Split used for diff_means / pca (None = all items).")
    model: str | None = Field(None, description="For unembed / neuron_out / random (dimension).")
    token: str | None = Field(None, description="For unembed.")
    layer: int | None = Field(None, description="For neuron_out.")
    unit_index: int | None = Field(None, description="For neuron_out.")
    values: list[float] | None = Field(None, description="For vector.")
    dim: int | None = Field(None, description="For random without a model.")


@tool("make_direction", "directions", MakeDirection)
def make_direction(ws: Workspace, p: MakeDirection) -> ToolOutput:
    """Build a named unit direction in the residual stream (from data, weights, or at random).

    Use when: you need a candidate to steer, ablate, compare or edit with, or a random control of the same dimension.
    diff_means uses only the given split, so the direction can be tested on held-out items.
    """
    meta = {"kind": p.kind}
    inputs = {}
    if p.kind in ("diff_means", "pca"):
        if not (p.acts and p.site):
            raise ToolError("invalid_params", f"{p.kind} needs acts and site")
        am, T = get_acts(ws, p.acts)
        items = get_items(ws, am["dataset"])
        X = T[p.site].float()
        sel = np.ones(len(items), bool) if p.split is None else np.asarray([it.get("split") == p.split for it in items])
        if sel.sum() < 2:
            unsplit = not any("split" in it for it in items)
            raise ToolError("precondition", f"no items in split {p.split!r}"
                            + (" (the dataset has no splits)" if unsplit else ""),
                            hint=("pass split=null to use every item (only when this direction is not tested on "
                                  "the same items later), or run split_dataset first") if unsplit else
                                 "check the split names with dataset_info",
                            next_tools=["split_dataset", "dataset_info"])
        if p.kind == "diff_means":
            y, pos = _labels(items, p.label_field)
            m = torch.tensor(sel)
            yy = torch.tensor(y)
            v = X[m & (yy == 1)].mean(0) - X[m & (yy == 0)].mean(0)
            meta.update(positive_label=pos, raw_norm=float(v.norm()))
        else:
            Xc = X[torch.tensor(sel)] - X[torch.tensor(sel)].mean(0)
            v = torch.linalg.svd(Xc, full_matrices=False).Vh[0]
        meta.update(site=p.site, acts=p.acts, split=p.split)
        inputs = {"acts": ws.get(p.acts, "acts").id}
    elif p.kind == "random":
        d = p.dim or (get_model(ws, p.model).arch.d_model if p.model else None)
        if not d:
            raise ToolError("invalid_params", "random needs model or dim")
        v = random_unit_dirs(d, 1, p.seed)[0]
    elif p.kind == "unembed":
        lm = get_model(ws, p.model)
        tid = lm.tokenizer(p.token, add_special_tokens=False)["input_ids"][0]
        v = lm.model.get_output_embeddings().weight[tid].detach().float()
        meta.update(token=p.token, token_id=tid)
        inputs = {"model": ws.get(p.model, "model").id}
    elif p.kind == "neuron_out":
        lm = get_model(ws, p.model)
        from ..weights import linear_weight
        W = linear_weight(lm.module(lm.arch.layers[p.layer].down_path))  # [d_model, d_mlp]
        v = W[:, p.unit_index].detach().float()
        meta.update(layer=p.layer, unit=p.unit_index)
        inputs = {"model": ws.get(p.model, "model").id}
    else:
        if not p.values:
            raise ToolError("invalid_params", "vector needs values")
        v = torch.tensor(p.values)
    hid = put_direction(ws, p.name, unit(v), meta)
    return ToolOutput(result={"handle": hid, "dim": int(v.numel()), "raw_norm": float(v.norm()), **meta},
                      inputs=inputs, seed=p.seed)


class CompareDirections(Seeded):
    directions: list[str] = Field(..., min_length=2, description="Two or more direction handles.")
    n_random: int = Field(1000, description="Random pairs for the chance level of |cos| in this dimension.")


@tool("compare_directions", "directions", CompareDirections, read_only=True)
def compare_directions(ws: Workspace, p: CompareDirections) -> ToolOutput:
    """Cosine similarity between directions, with the chance level for random directions of the same dimension.

    Use when: checking whether two methods (probe, diff of means, weight-diff singular vector) found the same thing.
    In d dimensions random unit vectors have |cos| around 1/sqrt(d): a cosine of 0.1 can be far above chance in
    d = 4096 and meaningless in d = 64.
    """
    vs = [get_direction(ws, h) for h in p.directions]
    d = vs[0].numel()
    if any(v.numel() != d for v in vs):
        raise ToolError("incompatible", "directions have different dimensions")
    M = torch.stack([unit(v) for v in vs])
    C = (M @ M.T).tolist()
    R = random_unit_dirs(d, 2 * p.n_random, p.seed)
    rc = (R[: p.n_random] * R[p.n_random:]).sum(1).abs()
    return ToolOutput(result={"cosine": C, "handles": p.directions, "chance_abs_cos_p99": float(rc.quantile(0.99)),
                              "chance_abs_cos_mean": float(rc.mean()), "dim": d}, seed=p.seed,
                      inputs={f"d{i}": ws.get(h, "direction").id for i, h in enumerate(p.directions)})
