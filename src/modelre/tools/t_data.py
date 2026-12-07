"""Tools: datasets of contexts, splits, agent-trajectory replay, activation capture, logit lens."""
from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field

from ..data import dataset_sha, label_summary, load_items, split_by_group, trajectories_to_items
from ..envelope import Control, NextStep, ToolError, ToolOutput
from ..hooks import Hooks, batched, encode, forward, resolve_positions
from ..models import normalize_site
from ..registry import tool
from ..workspace import Workspace
from .common import P, Seeded, get_items, get_model, load_tensors, save_json, save_tensors


def _put_dataset(ws: Workspace, name: str | None, items: list[dict], meta: dict) -> str:
    hid = ws.new_id("dataset", name)
    path, _ = save_json(ws, hid, items)
    ws.put("dataset", hid, {"path": path, "n": len(items), **meta}, obj=items, sha256=dataset_sha(items))
    return hid


def _preview(items, n=3):
    out = []
    for it in items[:n]:
        d = {k: it[k] for k in ("id", "label", "group", "split") if k in it}
        if "text" in it:
            d["text"] = it["text"][:200]
        else:
            d["messages_tail"] = str(it["messages"][-1])[:200]
        out.append(d)
    return out


class MakeDataset(P):
    name: str | None = Field(None, description="Handle name for the dataset.")
    items: list[dict[str, Any]] | None = Field(
        None, description='Inline items: {"text" | "messages", "label"?, "group"?, "target"?, "meta"?: {...}}. '
                          '"group" = cluster (episode/task/document) kept whole by splits and bootstraps; '
                          '"meta" = nuisance variables (step, length...) used as probe baselines.')
    path: str | None = Field(None, description="Or a .jsonl / .json file of items.")
    description: str = Field("", description="What the dataset contrasts, in one sentence (kept in the ledger).")


@tool("make_dataset", "data", MakeDataset)
def make_dataset(ws: Workspace, p: MakeDataset) -> ToolOutput:
    """Create a dataset of contexts (texts or chat messages) with labels, clusters and nuisance variables.

    Use when: you need inputs for capture, probes, steering, patching or evaluation. Put any variable that could
    explain your label without the concept (position in an episode, length, step number, task) in `meta`: probe
    tools will test it as a baseline. Give `group` when items share a source (same episode/task): splits and
    confidence intervals then respect it.
    Returns: handle, counts per label/split, meta keys, a preview (untrusted text).
    """
    items = load_items(p.path, p.items)
    hid = _put_dataset(ws, p.name, items, {"description": p.description, "origin": p.path or "inline"})
    s = label_summary(items)
    lim = []
    if s["n_groups"] == s["n"]:
        lim.append("no 'group' given: every item is its own cluster; if items share episodes or tasks, CIs will be too narrow and splits may leak")
    if not s["meta_keys"]:
        lim.append("no 'meta' nuisance variables: probe baselines will only use token length and read position")
    if s["labels"] and min(s["labels"].values()) < 10:
        lim.append(f"smallest label class has {min(s['labels'].values())} items: AUC and CIs will be unstable")
    return ToolOutput(result={"handle": hid, **s, "preview": _preview(items)}, inputs={"dataset": hid},
                      limitations=lim, untrusted_fields=["preview"],
                      next_steps=[NextStep("split_dataset", "make a held-out split before training probes"),
                                  NextStep("capture_activations", "read activations on these contexts")])


class ReplayTrajectories(P):
    name: str | None = Field(None, description="Handle name for the resulting dataset.")
    path: str | None = Field(None, description="JSON/JSONL of episodes: {id, steps: [{messages, images?, action?, label?, meta?}], label?, meta?}. images: local paths, one per {\"type\": \"image\"} content part.")
    episodes: list[dict[str, Any]] | None = Field(None, description="Or the episodes inline.")
    label_field: str = Field("label", description="Field holding the label, read from the step first, then the episode.")
    last_step_only: bool = Field(False, description="Keep only the final step of each episode (e.g. the 'done' decision).")


@tool("replay_trajectories", "data", ReplayTrajectories)
def replay_trajectories(ws: Workspace, p: ReplayTrajectories) -> ToolOutput:
    """Turn recorded agent trajectories into contexts: one item per (episode, step), as the agent saw them.

    Use when: studying an agent's decision (stop/continue, click target) from logs. Every item gets meta.step,
    meta.n_steps, meta.steps_left, meta.is_last and the episode as group, so the step-number confound is measured
    automatically by probes. The recorded action becomes `target` (usable by the target_logprob metric).
    Limitations: replay fidelity is not checked here. Verify that the rendered prompt equals what the agent was served
    (same template, same image preprocessing, same token count) before trusting any number from a replay.
    """
    if p.episodes is None and p.path is None:
        raise ToolError("invalid_params", "give 'path' or 'episodes'")
    if p.episodes is None:
        import json
        from pathlib import Path
        txt = Path(p.path).read_text()
        eps = [json.loads(x) for x in txt.splitlines() if x.strip()] if p.path.endswith(".jsonl") else json.loads(txt)
    else:
        eps = p.episodes
    items = trajectories_to_items(eps, p.label_field, every_step=not p.last_step_only)
    hid = _put_dataset(ws, p.name, items, {"description": "replayed trajectories", "origin": p.path or "inline",
                                           "n_episodes": len(eps)})
    return ToolOutput(result={"handle": hid, **label_summary(items), "n_episodes": len(eps), "preview": _preview(items)},
                      inputs={"dataset": hid}, untrusted_fields=["preview"],
                      limitations=["replay fidelity unverified: compare rendered prompts and token counts with the serving logs",
                                   "steps of one episode are not independent: use the episode as cluster (done automatically)"])


class SplitDataset(Seeded):
    dataset: str = Field(..., description="Dataset handle.")
    fractions: dict[str, float] = Field({"train": 0.6, "val": 0.2, "test": 0.2},
                                        description="Split names and fractions (sum 1). Keep 'test' untouched until the final, preregistered check.")
    stratify: bool = Field(True, description="Balance labels across splits (by each group's majority label).")


@tool("split_dataset", "data", SplitDataset)
def split_dataset(ws: Workspace, p: SplitDataset) -> ToolOutput:
    """Assign train/val/test splits by cluster (group), never cutting an episode or task across splits.

    Use when: before training any probe, choosing any direction, layer or dose. Choose on train/val, report on test
    once. The split assignment is hashed into the dataset handle, so later audits can check which split a result used.
    """
    items = get_items(ws, p.dataset)
    new = split_by_group(items, p.fractions, seed=p.seed, stratify=p.stratify)
    h = ws.get(p.dataset, "dataset")
    path, _ = save_json(ws, h.id, new)
    ws.put("dataset", h.id, {**h.meta, "path": path, "split_seed": p.seed, "fractions": p.fractions}, obj=new,
           sha256=dataset_sha(new))
    s = label_summary(new)
    per = {}
    for it in new:
        per.setdefault(it["split"], {}).setdefault(str(it.get("label")), 0)
        per[it["split"]][str(it.get("label"))] += 1
    groups_per = {sp: len({it["group"] for it in new if it["split"] == sp}) for sp in p.fractions}
    ctrl = [Control("no_group_straddles_splits", True, True, detail="assignment is per group by construction")]
    return ToolOutput(result={"handle": h.id, "splits": s["splits"], "labels_per_split": per, "groups_per_split": groups_per},
                      inputs={"dataset": h.id}, controls=ctrl, seed=p.seed)


class DatasetInfo(P):
    dataset: str = Field(..., description="Dataset handle.")
    preview: int = Field(3, description="Number of items to show.")


@tool("dataset_info", "data", DatasetInfo, read_only=True)
def dataset_info(ws: Workspace, p: DatasetInfo) -> ToolOutput:
    """Counts, labels, splits, clusters and nuisance-variable ranges of a dataset, plus a preview (untrusted text).

    Use when: checking class balance and split sizes before probing, or which nuisance variables are available.
    """
    items = get_items(ws, p.dataset)
    s = label_summary(items)
    ranges = {}
    for k in s["meta_keys"]:
        vals = [it["meta"][k] for it in items if isinstance(it["meta"].get(k), (int, float))]
        if vals:
            ranges[k] = {"min": min(vals), "max": max(vals), "mean": float(np.mean(vals))}
    return ToolOutput(result={**s, "meta_ranges": ranges, "preview": _preview(items, p.preview),
                              "description": ws.get(p.dataset, 'dataset').meta.get("description", "")},
                      inputs={"dataset": ws.get(p.dataset, 'dataset').id}, untrusted_fields=["preview"])


# ---------------------------------------------------------------------------------------------- capture
class Capture(P):
    model: str = Field(..., description="Model handle.")
    dataset: str = Field(..., description="Dataset handle.")
    sites: list[str] = Field(..., description="Canonical sites, e.g. ['L4.resid_post', 'L4.mlp_hidden']. Use 'all_resid_post' for every layer.")
    position: str | int = Field("last", description="'last' (last token of the rendered context), an int, 'token:<word>', 'first_token:<word>', or 'mean' (mean over real tokens).")
    name: str | None = Field(None, description="Handle name for the activation cache.")
    batch_size: int = Field(16, ge=1, le=512)


@tool("capture_activations", "capture", Capture)
def capture_activations(ws: Workspace, p: Capture) -> ToolOutput:
    """Run the model on a dataset and cache activations at chosen sites and one token position per item.

    Use when: you want to probe, compare, or build directions. The cache records, per item, the token length and the
    read position, which become automatic baselines for probes (a probe that cannot beat 'how long is the context'
    has found length, not your concept).
    Returns: an `acts` handle with per-site norm statistics. Tensors stay on disk; tools take the handle.
    Limitations: one position per item. The last prompt token reads the state BEFORE the model writes its answer;
    a margin read after the first answer token is a readout of the decision, not its cause.
    """
    lm = get_model(ws, p.model)
    items = get_items(ws, p.dataset)
    sites = p.sites
    if sites == ["all_resid_post"]:
        sites = [f"L{i}.resid_post" for i in range(len(lm.arch.layers))]
    sites = [normalize_site(lm, s) for s in sites]
    bufs: dict[str, list] = {s: [] for s in sites}
    lengths, read_pos = [], []
    for chunk in batched(items, p.batch_size):
        batch = encode(lm, chunk)
        with Hooks(lm) as H:
            for s in sites:
                H.capture(s)
            forward(lm, batch)
        if p.position == "mean":
            pos = None
        else:
            pos = resolve_positions(lm, batch, p.position)
        for s in sites:
            h = H.store[s].float()
            if pos is None:
                m = batch.attention_mask.unsqueeze(-1).float().cpu()
                bufs[s].append((h * m).sum(1) / m.sum(1))
            else:
                bufs[s].append(torch.stack([h[k, q[0]] for k, q in enumerate(pos)]))
        lengths += batch.lengths
        read_pos += [q[0] for q in pos] if pos else [-1] * len(chunk)
    tensors = {s: torch.cat(v) for s, v in bufs.items()}
    hid = ws.new_id("acts", p.name)
    path, sha = save_tensors(ws, hid, {**tensors, "__n_tokens": torch.tensor(lengths, dtype=torch.float32),
                                       "__read_pos": torch.tensor(read_pos, dtype=torch.float32)})
    ds = ws.get(p.dataset, "dataset")
    ws.put("acts", hid, {"path": path, "model": ws.get(p.model, "model").id, "dataset": ds.id,
                         "dataset_sha256": ds.sha256, "sites": sites, "position": p.position, "n": len(items)},
           sha256=sha)
    stats = {s: {"mean_norm": float(t.norm(dim=1).mean()), "std_norm": float(t.norm(dim=1).std()) if len(t) > 1 else 0.0,
                 "dim": int(t.shape[1])} for s, t in tensors.items()}
    return ToolOutput(result={"handle": hid, "n": len(items), "sites": stats,
                              "n_tokens": {"min": min(lengths), "max": max(lengths), "mean": float(np.mean(lengths))}},
                      inputs={"model": ws.get(p.model, "model").id, "dataset": ds.id}, artifacts=[path],
                      next_steps=[NextStep("train_probe", "test whether a label is linearly decodable, with baselines"),
                                  NextStep("make_direction", "difference of class means as a candidate direction")])


def get_acts(ws: Workspace, hid: str) -> tuple[dict, dict[str, torch.Tensor]]:
    h = ws.get(hid, "acts")
    t = ws.live(h.id)
    if t is None:
        t = load_tensors(h.meta["path"])
        ws.set_live(h.id, t)
    return h.meta, t


# ---------------------------------------------------------------------------------------------- lens
class LogitLens(P):
    model: str = Field(..., description="Model handle.")
    dataset: str | None = Field(None, description="Dataset handle (first `max_items` items are used).")
    text: str | None = Field(None, description="Or a single raw text.")
    position: str | int = Field("last", description="Token position to decode.")
    layers: list[int] | None = Field(None, description="Layers to decode (default: all).")
    track_tokens: list[str] = Field([], description="Words whose rank and probability are reported at every layer.")
    top_k: int = Field(5, ge=1, le=50)
    max_items: int = Field(8, ge=1, le=256, description="Items decoded from the dataset (the first ones).")


@tool("logit_lens", "lens", LogitLens, read_only=True)
def logit_lens(ws: Workspace, p: LogitLens) -> ToolOutput:
    """Decode the residual stream of each layer through the final norm and unembedding (logit lens).

    Use when: asking at which depth a prediction appears, or comparing layers. Reports top tokens per layer (untrusted
    text) and, for tracked tokens, mean probability and rank per layer, plus agreement of each layer's top-1 with the
    final output.
    Limitations: correlational and biased in early layers (the final norm and unembedding were not trained for them);
    a token absent from the lens can still be used by the model. Confirm with steer or patch_activations.
    """
    lm = get_model(ws, p.model)
    if p.dataset:
        items = get_items(ws, p.dataset)[: p.max_items]
    elif p.text is not None:
        items = [{"id": "t0", "text": p.text, "group": "t0", "meta": {}}]
    else:
        raise ToolError("invalid_params", "give 'dataset' or 'text'")
    L = len(lm.arch.layers)
    layers = p.layers if p.layers is not None else list(range(L))
    sites = [f"L{i % L}.resid_post" for i in layers]
    batch = encode(lm, items)
    with Hooks(lm) as H:
        for s in sites:
            H.capture(s)
        logits_final = forward(lm, batch).float()
    pos = resolve_positions(lm, batch, p.position)
    norm = lm.module(lm.arch.final_norm_path) if lm.arch.final_norm_path else (lambda x: x)
    W = lm.model.get_output_embeddings()
    track_ids = {w: lm.tokenizer(w, add_special_tokens=False)["input_ids"][0] for w in p.track_tokens}
    final_rows = torch.stack([logits_final[k, q[0]] for k, q in enumerate(pos)]).cpu()
    final_top1 = final_rows.argmax(-1)
    per_layer = []
    with torch.no_grad():
        for s in sites:
            h = torch.stack([H.store[s][k, q[0]] for k, q in enumerate(pos)])
            hn = norm(h.unsqueeze(1).to(W.weight.device, W.weight.dtype))  # final norm sits with the head
            lg = W(hn).squeeze(1).float().cpu()
            pr = lg.softmax(-1)
            top = pr.mean(0).topk(p.top_k)
            row = {"site": s, "top_tokens": [[lm.tokenizer.decode([int(i)]), float(v)] for v, i in zip(top.values, top.indices)],
                   "top1_agrees_with_final": float((lg.argmax(-1) == final_top1).float().mean())}
            for w, tid in track_ids.items():
                ranks = (lg > lg[:, tid:tid + 1]).sum(-1).float()
                row[f"p({w})"] = float(pr[:, tid].mean())
                row[f"rank({w})"] = float(ranks.mean())
            per_layer.append(row)
    return ToolOutput(result={"n_items": len(items), "position": p.position, "layers": per_layer},
                      inputs={"model": ws.get(p.model, "model").id} | ({"dataset": ws.get(p.dataset, "dataset").id} if p.dataset else {}),
                      evidence_level="observational", untrusted_fields=["layers"],
                      limitations=["logit lens is correlational and miscalibrated in early layers",
                                   "absence of a token in the lens does not show the model does not use it"],
                      next_steps=[NextStep("steer", "test whether the direction that the lens suggests changes behavior")])


class ImportActivations(P):
    dataset: str = Field(..., description="Dataset whose items correspond, in order, to the rows of the arrays.")
    path: str = Field(..., description=".npz, .safetensors or .pt (dict of tensors) file with the activations.")
    arrays: dict[str, str] = Field(..., description="Array name -> site. For an array [N, L, d] give a template such as "
                                                    "{'resid': 'L{i}.resid_post'} (layer axis 1); for [N, d] give one site name.")
    name: str | None = Field(None, description="Handle name for the activation cache.")
    source_note: str = Field("", description="How the activations were produced (model, revision, position, script).")


@tool("import_activations", "capture", ImportActivations)
def import_activations(ws: Workspace, p: ImportActivations) -> ToolOutput:
    """Import activations captured elsewhere (another run, a GPU job, a published capture pack) as an `acts` handle.

    Use when: the model is not available here or captures are expensive to redo. Every probe tool then works on
    them. The file's sha256 is recorded. If items carry meta.n_tokens and meta.read_pos they are used as nuisance
    baselines like after capture_activations.
    Limitations: nothing checks that the rows match the items except their count; record how the activations were
    produced in source_note and verify a few rows by re-capturing when the model is available.
    """
    from pathlib import Path as _P
    from ..workspace import sha256_file
    items = get_items(ws, p.dataset)
    f = _P(p.path)
    if not f.exists():
        raise ToolError("not_found", f"no file {p.path}")
    if f.suffix == ".npz":
        raw = {k: torch.from_numpy(np.asarray(v)) for k, v in np.load(f).items()}
    elif f.suffix == ".safetensors":
        raw = load_tensors(str(f))
    elif f.suffix in (".pt", ".pth"):
        raw = torch.load(f, map_location="cpu", weights_only=True)
        if not isinstance(raw, dict):
            raise ToolError("invalid_params", ".pt file must hold a dict of tensors")
    else:
        raise ToolError("invalid_params", f"unsupported file type {f.suffix}")
    tensors = {}
    for arr, site in p.arrays.items():
        if arr not in raw:
            raise ToolError("invalid_params", f"array {arr!r} not in file", hint=f"arrays: {sorted(raw)[:30]}")
        t = torch.as_tensor(raw[arr]).float()
        if t.shape[0] != len(items):
            raise ToolError("incompatible", f"{arr} has {t.shape[0]} rows, dataset has {len(items)} items")
        if t.dim() == 3:
            if "{i}" not in site:
                raise ToolError("invalid_params", f"{arr} is [N, L, d]: give a site template with {{i}}")
            for i in range(t.shape[1]):
                tensors[site.format(i=i)] = t[:, i]
        elif t.dim() == 2:
            tensors[site] = t
        else:
            raise ToolError("invalid_params", f"{arr} must be [N, d] or [N, L, d], got {tuple(t.shape)}")
    n_tok = [float(it.get("meta", {}).get("n_tokens", 0)) for it in items]
    rpos = [float(it.get("meta", {}).get("read_pos", 0)) for it in items]
    hid = ws.new_id("acts", p.name)
    path, sha = save_tensors(ws, hid, {**tensors, "__n_tokens": torch.tensor(n_tok), "__read_pos": torch.tensor(rpos)})
    ds = ws.get(p.dataset, "dataset")
    ws.put("acts", hid, {"path": path, "model": None, "dataset": ds.id, "dataset_sha256": ds.sha256,
                         "sites": list(tensors), "position": "imported", "n": len(items),
                         "imported_from": str(f), "imported_sha256": sha256_file(f), "source_note": p.source_note},
           sha256=sha)
    lim = ["imported activations: row-to-item correspondence and capture procedure are not verified by the toolkit"]
    if not any(n_tok):
        lim.append("no meta.n_tokens / meta.read_pos on items: length and position baselines will be missing unless "
                   "other meta fields carry them")
    return ToolOutput(result={"handle": hid, "n": len(items), "n_sites": len(tensors), "sites": list(tensors)[:8] +
                              (["..."] if len(tensors) > 8 else []), "file_sha256": sha256_file(f)},
                      inputs={"dataset": ds.id}, artifacts=[path, str(f)], limitations=lim)
