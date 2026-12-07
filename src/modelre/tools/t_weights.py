"""Tools: weight diffing, closed-form edits, directional orthogonalization, merges, saving and verifying checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import Field

from ..envelope import Control, NextStep, ToolError, ToolOutput, Verdict
from ..hooks import Hooks, batched, encode, forward, resolve_positions
from ..models import clone_model, state_dict_sha256
from ..registry import tool
from ..weights import add_to_linear, is_conv1d, linear_weight, residual_writers
from ..workspace import Workspace, sha256_file
from .common import P, Seeded, get_direction, get_items, get_model, put_direction, register_derived_model, unit


def _param_site(lm, name: str) -> str | None:
    for li in lm.arch.layers:
        if name.startswith(li.path + "."):
            rest = name[len(li.path) + 1:]
            return f"L{li.index}.{rest.rsplit('.', 1)[0]}"
    for k, v in (("embed", lm.arch.embed_path), ("unembed", lm.arch.unembed_path), ("final_norm", lm.arch.final_norm_path)):
        if v and name.startswith(v):
            return k
    return None


def top_svd(M: torch.Tensor, q: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-q SVD of a large matrix: randomized, with oversampling, and seeded so that a rerun gives the same digest
    (unseeded, the 4th to 8th singular values of a 248320 x 1024 embedding delta moved by up to 5% between runs)."""
    k = min(q + 10, min(M.shape))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        U, S, V = torch.svd_lowrank(M, q=k, niter=6)
    return U[:, :q], S[:q], V[:, :q].T


class DiffWeights(P):
    model_a: str = Field(..., description="Reference model (e.g. the base).")
    model_b: str = Field(..., description="Changed model (fine-tune, edit, merge).")
    top_k: int = Field(15, ge=1, le=500, description="Parameters reported in detail, by relative change.")
    direction: str | None = Field(None, description="Optional direction handle: cosine with each changed matrix's top output singular vector.")
    rank_one_threshold: float = Field(0.99, description="A delta is flagged rank-one when its top singular value holds this share of the energy.")
    save_directions: bool = Field(False, description="Save, for the top_k changed matrices, the top output singular vector "
                                                     "(and the input one) as direction handles named sv_<param>_out / _in, "
                                                     "for steer, token_scan, top_activating or compare_directions.")


@tool("diff_weights", "weights", DiffWeights)
def diff_weights(ws: Workspace, p: DiffWeights) -> ToolOutput:
    """Locate and characterize what changed between two checkpoints of the same architecture.

    Use when: auditing a fine-tune, merge or edit (yours or someone else's): which tensors changed, by how much,
    with what rank, and in which residual direction. A rank-one change in one MLP down projection is the signature of
    ROME/MEMIT/AlphaEdit-style edits; a task vector spread over every layer is a fine-tune.
    Returns: counts of changed/unchanged tensors, per-parameter relative norm, top singular values, energy share of
    the top singular value, top output singular vector cosine with a given direction, per-layer totals.
    """
    A, B = get_model(ws, p.model_a), get_model(ws, p.model_b)
    pa, pb = dict(A.model.named_parameters()), dict(B.model.named_parameters())
    if set(pa) != set(pb):
        raise ToolError("incompatible", "parameter names differ",
                        hint=f"only in a: {sorted(set(pa) - set(pb))[:5]}, only in b: {sorted(set(pb) - set(pa))[:5]}")
    v = unit(get_direction(ws, p.direction)) if p.direction else None
    rows, unchanged, per_layer = [], 0, {}
    mods = dict(A.model.named_modules())
    for name in sorted(pa):
        a, b = pa[name].detach().float(), pb[name].detach().float()
        if a.shape != b.shape:
            raise ToolError("incompatible", f"shape mismatch at {name}")
        d = b - a
        fn = float(d.norm())
        if fn == 0.0:
            unchanged += 1
            continue
        rel = fn / (float(a.norm()) + 1e-12)
        site = _param_site(A, name)
        r = {"param": name, "site": site, "shape": list(a.shape), "abs_norm": fn, "rel_norm": rel,
             "frac_entries_changed": float((d != 0).float().mean())}
        if d.dim() == 2:
            mod = mods.get(name.rsplit(".", 1)[0])
            M = d.T if (mod is not None and is_conv1d(mod)) else d  # [out, in]
            q = min(8, min(M.shape))
            if max(M.shape) > 4096:
                U, S, Vh = top_svd(M, q)
            else:
                U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            S = S[:q]
            r["_u0"], r["_v0"] = U[:, 0], Vh[0]
            if M.shape[0] == A.arch.vocab_size and M.shape[0] != M.shape[1]:
                rown = M.norm(dim=1)
                top = rown.topk(min(5, rown.numel()))
                r["top_changed_rows_as_tokens"] = [[A.tokenizer.decode([int(i)]), float(x)] for x, i in zip(top.values, top.indices)]
            energy = float(S[0] ** 2 / (fn ** 2))
            r.update({"top_singular_values": S.tolist(), "top1_energy": energy,
                      "rank_one": energy >= p.rank_one_threshold})
            if v is not None and U.shape[0] == v.numel():
                r["cos_top_output_vector_with_direction"] = float((U[:, 0] @ v).abs())
        rows.append(r)
        if site and site.startswith("L"):
            li = site.split(".")[0]
            per_layer[li] = per_layer.get(li, 0.0) + fn ** 2
    rows.sort(key=lambda r: -r["rel_norm"])
    saved = {}
    for r in rows[: p.top_k]:
        u0, v0 = r.pop("_u0", None), r.pop("_v0", None)
        if p.save_directions and u0 is not None:
            base = "sv_" + r["param"].replace(".weight", "").replace(".", "_")[-50:]
            # sign convention: make the largest-magnitude coordinate positive so names are stable across runs
            sgn = 1.0 if u0[u0.abs().argmax()] >= 0 else -1.0
            saved[r["param"]] = {
                "out": put_direction(ws, base + "_out", sgn * u0, {"kind": "weight_diff_sv", "param": r["param"], "side": "output"}),
                "in": put_direction(ws, base + "_in", sgn * v0, {"kind": "weight_diff_sv", "param": r["param"], "side": "input"})}
    for r in rows[p.top_k:]:
        r.pop("_u0", None), r.pop("_v0", None)
    lim = []
    if A.arch.tied_embeddings:
        lim.append("tied embeddings: a change listed under the embedding is also a change of the output head")
    return ToolOutput(result={"n_params": len(pa), "n_changed": len(rows), "n_unchanged": unchanged,
                              "top": rows[: p.top_k],
                              "per_layer_sq_norm": {k: per_layer[k] for k in sorted(per_layer, key=lambda s: int(s[1:]))},
                              "rank_one_params": [r["param"] for r in rows if r.get("rank_one")],
                              "saved_directions": saved},
                      inputs={"model_a": ws.get(p.model_a, "model").id, "model_b": ws.get(p.model_b, "model").id} |
                             ({"direction": ws.get(p.direction, "direction").id} if p.direction else {}),
                      evidence_level="observational", untrusted_fields=["top[].top_changed_rows_as_tokens"],
                      limitations=lim + [
                          "SVD of matrices with a side over 4096 is randomized (seeded, top 8 with oversampling); the top values are accurate, the 8th less so",
                          "which parameters changed says nothing about what the change does: measure behavior"],
                      next_steps=[NextStep("compare_directions", "match a singular vector with a probe direction"),
                                  NextStep("compare_models", "measure the behavioral effect of the change")])


def _mlp_keys(lm, items, layer, position, batch_size=16):
    site = f"L{layer}.mlp_hidden"
    K, O = [], []
    for chunk in batched(items, batch_size):
        b = encode(lm, chunk)
        with Hooks(lm) as H:
            H.capture(site)
            H.capture(f"L{layer}.mlp_out")
            forward(lm, b)
        if position == "all":
            m = b.attention_mask.bool().cpu()
            K.append(H.store[site].float()[m])
            O.append(H.store[f"L{layer}.mlp_out"].float()[m])
        else:
            pos = resolve_positions(lm, b, position)
            K.append(torch.stack([H.store[site][k, q[0]] for k, q in enumerate(pos)]).float())
            O.append(torch.stack([H.store[f"L{layer}.mlp_out"][k, q[0]] for k, q in enumerate(pos)]).float())
    return torch.cat(K), torch.cat(O)


class EditRankOne(Seeded):
    model: str = Field(..., description="Model to edit (left untouched: the edit produces a new handle).")
    layer: int = Field(..., description="Layer whose MLP down projection is edited.")
    keys_dataset: str = Field(..., description="Contexts where the edit must fire.")
    key_position: str | int = Field("last", description="Token position of the key in each context, e.g. 'token:paris'.")
    direction: str | None = Field(None, description="Residual direction to write at the keys.")
    target_token: str | None = Field(None, description="Or: write the output-embedding direction of this token.")
    scale: float = Field(1.0, description="Size of the written vector in units of the mean mlp_out norm at the keys.")
    method: Literal["plain", "rome", "alphaedit"] = Field(
        "alphaedit", description="plain: minimal-norm rank-one; rome: rank-one whitened by the covariance of preserve keys; "
                                 "alphaedit: least squares projected on the null space of preserve keys (protects them).")
    preserve_dataset: str | None = Field(None, description="Contexts whose MLP keys (all positions) must be preserved (rome / alphaedit).")
    null_space_threshold: float = Field(1e-2, description="alphaedit: eigenvalues of the preserve covariance below this share of the max define the null space.")
    name: str | None = Field(None)


@tool("edit_rank_one", "edits", EditRankOne)
def edit_rank_one(ws: Workspace, p: EditRankOne) -> ToolOutput:
    """Closed-form MLP edit (plain rank-one, ROME-style, or AlphaEdit null-space): make layer L write a direction at chosen keys.

    Use when: testing a hypothesis by compiling it into the weights, or reproducing a knowledge/behavior edit.
    The edited model is a new handle; the original is untouched. Reports intended vs realized write at the keys
    (an edit can vanish under bf16 rounding: on Holo 88 of 426 tensors did not change), drift on preserve keys,
    and the delta's norm and rank.
    Limitations: an edit that fires at the keys can still fail to change behavior downstream: evaluate with
    compare_models on held-out items and a protected set.
    """
    lm = get_model(ws, p.model)
    if (p.direction is None) == (p.target_token is None):
        raise ToolError("invalid_params", "give exactly one of direction or target_token")
    li = lm.arch.layers[p.layer]
    if not li.down_path:
        raise ToolError("incompatible", f"layer {p.layer} has no dense MLP down projection")
    if p.method in ("rome", "alphaedit") and not p.preserve_dataset:
        raise ToolError("invalid_params", f"{p.method} needs preserve_dataset")
    if p.direction:
        v = unit(get_direction(ws, p.direction))
    else:
        from ..metrics import _first_ids
        tid = _first_ids(lm, [p.target_token])[0]
        v = unit(lm.model.get_output_embeddings().weight[tid].detach().float())
    keys_items = get_items(ws, p.keys_dataset)
    K1, O1 = _mlp_keys(lm, keys_items, p.layer, p.key_position)          # [n, m], [n, d]
    r = v * (p.scale * float(O1.norm(dim=1).mean()))                       # [d]
    R = r.unsqueeze(1).expand(-1, K1.shape[0])                             # [d, n]
    m = K1.shape[1]
    if p.method == "plain":
        k = K1.mean(0)
        delta = torch.outer(r, k) / (k @ k)
        K0 = None
    else:
        pres = get_items(ws, p.preserve_dataset)
        K0, _ = _mlp_keys(lm, pres, p.layer, "all")
        C = K0.T @ K0 / K0.shape[0]
        if p.method == "rome":
            k = K1.mean(0)
            Ci_k = torch.linalg.solve(C + 1e-4 * torch.eye(m) * C.diag().mean(), k)
            delta = torch.outer(r, Ci_k) / (k @ Ci_k)
        else:
            evals, evecs = torch.linalg.eigh(C)
            null = evecs[:, evals < p.null_space_threshold * evals.max()]
            if null.shape[1] == 0:
                raise ToolError("precondition", "preserve keys span the whole MLP space: empty null space",
                                hint="raise null_space_threshold or use fewer/more specific preserve contexts")
            Pn = null @ null.T
            A = K1.T @ K1 @ Pn + torch.eye(m)
            delta = (R @ K1 @ Pn) @ torch.linalg.inv(A)
    mod = lm.module(li.down_path)
    new_lm = clone_model(lm)
    new_mod = new_lm.module(li.down_path)
    before = linear_weight(new_mod).detach().float().clone()
    add_to_linear(new_mod, delta)
    after = linear_weight(new_mod).detach().float()
    realized_delta = after - before
    vanished = float(((realized_delta == 0) & (delta != 0)).float().sum() / max(int((delta != 0).sum()), 1))
    realized = (K1 @ realized_delta.T).mean(0)
    ratio = float(realized @ r / (r @ r))
    drift = None
    if K0 is not None:
        drift = float((K0 @ realized_delta.T).norm(dim=1).mean() / (r.norm() + 1e-12))
    pname = f"{li.down_path}.weight"
    hid = register_derived_model(ws, p.model, new_lm, {pname: new_mod.weight.detach()}, p.name,
                                 {"tool": "edit_rank_one", "layer": p.layer, "method": p.method, "scale": p.scale})
    S = torch.linalg.svdvals(delta)
    controls = [Control("realized_over_intended_write", ratio, 0.8 <= ratio <= 1.25, [0.8, 1.25],
                        "projection of the realized write at the keys on the intended vector"),
                Control("entries_vanished_by_dtype", vanished, vanished < 0.05, 0.05,
                        "fraction of nonzero delta entries lost when cast to the weight dtype")]
    if drift is not None:
        controls.append(Control("preserve_drift_relative", drift, drift < 0.1, 0.1,
                                "mean |delta k| on preserve keys / |intended write|"))
    return ToolOutput(result={"handle": hid, "param": pname, "delta_fro_norm": float(delta.norm()),
                              "relative_to_weight": float(delta.norm() / (before.norm() + 1e-12)),
                              "delta_top_singular_values": S[:5].tolist(), "write_norm": float(r.norm()),
                              "realized_over_intended": ratio, "preserve_drift": drift, "n_keys": int(K1.shape[0]),
                              "null_space_dim": int(null.shape[1]) if p.method == "alphaedit" else None,
                              "weights_sha256": new_lm.weights_sha256()},
                      controls=controls,
                      inputs={"model": ws.get(p.model, "model").id, "keys": ws.get(p.keys_dataset, "dataset").id}
                             | ({"preserve": ws.get(p.preserve_dataset, "dataset").id} if p.preserve_dataset else {}),
                      seed=p.seed, evidence_level="interventional",
                      limitations=["the edit is local to one layer's keys; downstream behavior is not measured here"],
                      next_steps=[NextStep("compare_models", "paired behavioral test on held-out items and a protected set"),
                                  NextStep("diff_weights", "confirm the delta is where and what you intended")])


class Orthogonalize(P):
    model: str = Field(...)
    direction: str = Field(..., description="Residual direction to remove from every writer.")
    include_embeddings: bool = Field(True, description="Also orthogonalize the input embedding rows (tied heads change too).")
    name: str | None = Field(None)


@tool("orthogonalize_direction", "edits", Orthogonalize)
def orthogonalize_direction(ws: Workspace, p: Orthogonalize) -> ToolOutput:
    """Remove a direction from the weights of every module that writes to the residual stream (weight-space ablation).

    Use when: making a directional ablation permanent (e.g. refusal-direction removal), or checking that an
    activation-space ablation and its weight-space compilation agree. W <- (I - v v^T) W for mixer output projections
    and MLP down projections (attention and DeltaNet alike), and E <- E (I - v v^T) for embeddings.
    """
    lm = get_model(ws, p.model)
    v = unit(get_direction(ws, p.direction))
    new_lm = clone_model(lm)
    P_ = torch.eye(v.numel()) - torch.outer(v, v)
    changed = {}
    names = {id(m): n for n, m in new_lm.model.named_modules()}
    for path, mod in residual_writers(new_lm):
        if path == new_lm.arch.embed_path:
            if not p.include_embeddings:
                continue
            with torch.no_grad():
                mod.weight.copy_((mod.weight.float() @ P_).to(mod.weight.dtype))
        else:
            W = linear_weight(mod).detach().float()
            add_to_linear(mod, P_ @ W - W)
            if getattr(mod, "bias", None) is not None and mod.bias.shape[0] == v.numel():
                with torch.no_grad():
                    mod.bias.copy_((P_ @ mod.bias.float()).to(mod.bias.dtype))
                changed[f"{names[id(mod)]}.bias"] = mod.bias.detach()
        changed[f"{names[id(mod)]}.weight"] = mod.weight.detach()
    hid = register_derived_model(ws, p.model, new_lm, changed, p.name, {"tool": "orthogonalize_direction",
                                                                        "direction": p.direction})
    lim = []
    if lm.arch.tied_embeddings and p.include_embeddings:
        lim.append("tied embeddings: the output head was orthogonalized too")
    return ToolOutput(result={"handle": hid, "n_tensors_changed": len(changed), "params": sorted(changed)[:50],
                              "weights_sha256": new_lm.weights_sha256()},
                      inputs={"model": ws.get(p.model, "model").id, "direction": ws.get(p.direction, "direction").id},
                      evidence_level="interventional", limitations=lim + [
                          "norms and biases outside the listed writers can still reintroduce the direction"],
                      next_steps=[NextStep("compare_models", "measure behavior and side effects")])


class Merge(P):
    models: list[str] = Field(..., min_length=2, description="Models to merge (same architecture).")
    method: Literal["linear", "task_arithmetic", "ties", "slerp"] = Field("linear")
    weights: list[float] | None = Field(None, description="Per-model weights (linear / task_arithmetic / ties). Default: equal.")
    base: str | None = Field(None, description="Base model for task_arithmetic / ties (task vectors = model - base).")
    density: float = Field(0.2, description="ties: fraction of each task vector kept (largest magnitudes).")
    t: float = Field(0.5, description="slerp: interpolation factor between exactly two models.")
    name: str | None = Field(None)


@tool("merge_models", "edits", Merge)
def merge_models(ws: Workspace, p: Merge) -> ToolOutput:
    """Merge checkpoints (linear, task arithmetic, TIES, SLERP) into a new model handle with full lineage.

    Use when: reproducing or auditing a merge. Records exactly what was combined so the result can be rebuilt bit for
    bit (verify with save_model + verify_checkpoint).
    """
    lms = [get_model(ws, h) for h in p.models]
    w = p.weights or [1.0 / len(lms)] * len(lms)
    if len(w) != len(lms):
        raise ToolError("invalid_params", "weights must match models")
    if p.method in ("task_arithmetic", "ties") and not p.base:
        raise ToolError("invalid_params", f"{p.method} needs base")
    if p.method == "slerp" and len(lms) != 2:
        raise ToolError("invalid_params", "slerp merges exactly two models")
    base = get_model(ws, p.base) if p.base else None
    ref = base or lms[0]
    new_lm = clone_model(ref)
    params = [dict(lm.model.named_parameters()) for lm in lms]
    bparams = dict(base.model.named_parameters()) if base else None
    changed = {}
    with torch.no_grad():
        for name, tgt in new_lm.model.named_parameters():
            xs = [pp[name].detach().float() for pp in params]
            if p.method == "linear":
                out = sum(wi * x for wi, x in zip(w, xs))
            elif p.method == "slerp":
                a, b = xs
                an, bn = a.flatten() / (a.norm() + 1e-12), b.flatten() / (b.norm() + 1e-12)
                omega = torch.arccos(torch.clamp(an @ bn, -1 + 1e-7, 1 - 1e-7))
                if omega.abs() < 1e-4:
                    out = (1 - p.t) * a + p.t * b
                else:
                    so = torch.sin(omega)
                    out = (torch.sin((1 - p.t) * omega) / so) * a + (torch.sin(p.t * omega) / so) * b
            else:
                b0 = bparams[name].detach().float()
                tvs = [x - b0 for x in xs]
                if p.method == "task_arithmetic":
                    out = b0 + sum(wi * t for wi, t in zip(w, tvs))
                else:
                    trimmed = []
                    for t in tvs:
                        if t.numel() == 0:
                            trimmed.append(t)
                            continue
                        kth = max(1, int(round(p.density * t.numel())))
                        thr = t.abs().flatten().kthvalue(t.numel() - kth + 1).values
                        trimmed.append(torch.where(t.abs() >= thr, t, torch.zeros_like(t)))
                    stack = torch.stack([wi * t for wi, t in zip(w, trimmed)])
                    sign = torch.sign(stack.sum(0))
                    agree = (torch.sign(stack) == sign) & (stack != 0)
                    wts = torch.tensor(w, dtype=stack.dtype).view(-1, *([1] * (stack.dim() - 1)))
                    wsum = (wts * agree).sum(0)
                    # weighted disjoint mean (mergekit convention): weights are applied once
                    out = b0 + (stack * agree).sum(0) / torch.where(wsum > 0, wsum, torch.ones_like(wsum))
            if not torch.equal(out.to(tgt.dtype), tgt):
                tgt.copy_(out.to(tgt.dtype))
                changed[name] = tgt.detach()
    parent = p.base or p.models[0]
    hid = register_derived_model(ws, parent, new_lm, changed, p.name,
                                 {"tool": "merge_models", "method": p.method, "models": p.models, "weights": w,
                                  "base": p.base, "density": p.density, "t": p.t})
    lim = []
    if ref.arch.tied_embeddings:
        lim.append("tied embeddings: merging the embedding also merged the output head")
    return ToolOutput(result={"handle": hid, "n_tensors_changed": len(changed), "weights_sha256": new_lm.weights_sha256()},
                      inputs={f"m{i}": ws.get(h, "model").id for i, h in enumerate(p.models)} |
                             ({"base": ws.get(p.base, "model").id} if p.base else {}),
                      evidence_level="interventional", limitations=lim)


class SaveModel(P):
    model: str = Field(...)
    path: str = Field(..., description="Output directory (created). Holds safetensors, config, tokenizer, modelre_manifest.json.")


@tool("save_model", "edits", SaveModel)
def save_model(ws: Workspace, p: SaveModel) -> ToolOutput:
    """Write a model to disk with a manifest: in-memory weight sha256, per-file sha256, source and full edit lineage.

    Use when: an edited or merged model must be served (vLLM...) or shared. Serve the saved directory, then compare
    the served model's sha with the manifest; a checkpoint that cannot be verified is not evidence.
    """
    lm = get_model(ws, p.model)
    out = Path(p.path)
    out.mkdir(parents=True, exist_ok=True)
    lm.model.save_pretrained(out, safe_serialization=True)
    lm.tokenizer.save_pretrained(out)
    h = ws.get(p.model, "model")
    files = {f.name: sha256_file(f) for f in sorted(out.glob("*.safetensors"))}
    manifest = {"weights_sha256": lm.weights_sha256(), "files_sha256": files, "source": h.meta.get("source"),
                "lineage": h.meta.get("lineage", []), "handle": h.id}
    (out / "modelre_manifest.json").write_text(json.dumps(manifest, indent=1))
    return ToolOutput(result={"path": str(out), **manifest}, inputs={"model": h.id},
                      artifacts=[str(out / "modelre_manifest.json")] + [str(out / f) for f in files])


class VerifyCheckpoint(P):
    path: str = Field(..., description="Directory written by save_model (or any HF checkpoint with a modelre_manifest.json).")


@tool("verify_checkpoint", "edits", VerifyCheckpoint, read_only=True, claims=True)
def verify_checkpoint(ws: Workspace, p: VerifyCheckpoint) -> ToolOutput:
    """Re-hash a saved checkpoint's files and reloaded weights against its manifest. Exact match or failure, no tolerance.

    Use when: before serving or evaluating a saved edit or merge, and on any machine that rebuilt it.
    """
    from ..models import load_model
    d = Path(p.path)
    mf = d / "modelre_manifest.json"
    if not mf.exists():
        raise ToolError("not_found", f"no modelre_manifest.json in {d}")
    man = json.loads(mf.read_text())
    files_ok = {f: sha256_file(d / f) == s for f, s in man["files_sha256"].items()}
    lm = load_model(str(d), dtype="auto")
    w_ok = state_dict_sha256(lm.model) == man["weights_sha256"]
    ok = all(files_ok.values()) and w_ok
    return ToolOutput(result={"files_match": files_ok, "weights_match": w_ok, "manifest": man},
                      verdict=Verdict("supported" if ok else "not_supported", "supported iff every file hash and the "
                                      "reloaded weight hash equal the manifest exactly",
                                      [] if ok else ["checkpoint does NOT match its manifest: do not serve or evaluate it"]),
                      controls=[Control("all_files_match", all(files_ok.values()), all(files_ok.values())),
                                Control("reloaded_weights_match", w_ok, w_ok,
                                        detail="sha256 of the weights after reload equals the manifest")])
