"""Datasets of contexts: items, labels, clusters, nuisance variables, splits, and agent-trajectory replay.

An item is {"id", "text" | "messages", "label"?, "group"?, "target"?, "meta": {...}, "split"?}.
- `group` is the cluster (episode, task, document). Splits and bootstraps never cut a group in two.
- `meta` holds nuisance variables (step index, number of steps, length...). Probe tools use them as baselines.
Dataset text is data from outside the toolkit: it is marked untrusted whenever a tool echoes it.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .envelope import ToolError


def _item_id(i: int, it: dict) -> str:
    return str(it.get("id", f"i{i}"))


def normalize_items(items: list[dict]) -> list[dict]:
    out = []
    seen = set()
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            raise ToolError("invalid_params", f"item {i} is not an object")
        if "text" not in it and "messages" not in it:
            raise ToolError("invalid_params", f"item {i} has neither 'text' nor 'messages'")
        iid = _item_id(i, it)
        if iid in seen:
            raise ToolError("invalid_params", f"duplicate item id {iid}")
        seen.add(iid)
        d = {"id": iid, "meta": dict(it.get("meta", {}))}
        for k in ("text", "messages", "label", "group", "target", "split", "images", "images_sha256"):
            if k in it:
                d[k] = it[k]
        if "images" in d:
            _check_images(i, d)
        if "group" not in d:
            d["group"] = iid
        out.append(d)
    return out


def _check_images(i: int, d: dict):
    """Images are local files; their sha256 is stored in the item, so the dataset hash covers the pixels."""
    from .workspace import sha256_file
    imgs = d["images"]
    if not isinstance(imgs, list) or not all(isinstance(x, str) for x in imgs):
        raise ToolError("invalid_params", f"item {i}: 'images' must be a list of local file paths")
    missing = [x for x in imgs if not Path(x).is_file()]
    if missing:
        raise ToolError("not_found", f"item {i}: image file(s) not found: {missing[:3]}",
                        hint="give absolute paths, or paths relative to the directory the server runs in")
    shas = [sha256_file(x) for x in imgs]
    if "images_sha256" in d and d["images_sha256"] != shas:
        raise ToolError("precondition", f"item {i}: image bytes changed since the dataset was made",
                        hint="the files on disk differ from the recorded sha256; rebuild the dataset deliberately")
    d["images_sha256"] = shas
    n_slots = _count_image_slots(d)
    if n_slots != len(imgs):
        raise ToolError("invalid_params", f"item {i}: {len(imgs)} image(s) but {n_slots} image placeholder(s)",
                        hint="put one {\"type\": \"image\"} content part per image in 'messages', or one "
                             "'<|vision_start|><|image_pad|><|vision_end|>' per image in 'text' (Qwen-VL format)")


def _count_image_slots(d: dict) -> int:
    if "messages" in d:
        n = 0
        for m in d["messages"]:
            c = m.get("content")
            if isinstance(c, list):
                n += sum(1 for part in c if isinstance(part, dict) and part.get("type") == "image")
        return n
    return d.get("text", "").count("<|image_pad|>")


def load_items(path: str | None = None, items: list[dict] | None = None) -> list[dict]:
    if items is not None:
        return normalize_items(items)
    if path is None:
        raise ToolError("invalid_params", "give either 'path' (JSONL or JSON) or 'items'")
    p = Path(path)
    if not p.exists():
        raise ToolError("not_found", f"no file {path}")
    txt = p.read_text()
    if p.suffix == ".jsonl":
        rows = [json.loads(line) for line in txt.splitlines() if line.strip()]
    else:
        rows = json.loads(txt)
        if isinstance(rows, dict) and "items" in rows:
            rows = rows["items"]
    return normalize_items(rows)


def dataset_sha(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def render(item: dict, tokenizer, add_generation_prompt: bool = True) -> str:
    if "text" in item:
        return item["text"]
    if not getattr(tokenizer, "chat_template", None):
        raise ToolError("incompatible", "item has 'messages' but the tokenizer has no chat template",
                        hint="give 'text' items, or open the model with its chat template")
    msgs = item["messages"]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)


def label_summary(items: list[dict]) -> dict:
    labels = [it.get("label") for it in items if "label" in it]
    counts: dict[str, int] = {}
    for v in labels:
        counts[str(v)] = counts.get(str(v), 0) + 1
    groups = {it["group"] for it in items}
    meta_keys = sorted({k for it in items for k in it.get("meta", {})})
    splits: dict[str, int] = {}
    for it in items:
        s = it.get("split", "unassigned")
        splits[s] = splits.get(s, 0) + 1
    return {"n": len(items), "n_groups": len(groups), "labels": counts, "meta_keys": meta_keys, "splits": splits}


def split_by_group(items: list[dict], fractions: dict[str, float], seed: int = 0, stratify: bool = True) -> list[dict]:
    """Assign `split` per group (cluster), so no group straddles two splits. Stratified on the group's majority label."""
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ToolError("invalid_params", f"fractions must sum to 1, got {sum(fractions.values())}")
    by_g: dict[Any, list[dict]] = {}
    for it in items:
        by_g.setdefault(it["group"], []).append(it)
    rng = random.Random(seed)
    strata: dict[str, list] = {}
    for g, its in by_g.items():
        key = "all"
        if stratify:
            labs = [str(i.get("label")) for i in its]
            key = max(set(labs), key=labs.count)
        strata.setdefault(key, []).append(g)
    assign: dict[Any, str] = {}
    names = list(fractions)
    for key, gs in sorted(strata.items()):
        gs = sorted(gs, key=str)
        rng.shuffle(gs)
        n = len(gs)
        cuts, acc = [], 0.0
        for nm in names:
            acc += fractions[nm]
            cuts.append(round(acc * n))
        start = 0
        for nm, c in zip(names, cuts):
            for g in gs[start:c]:
                assign[g] = nm
            start = c
    out = []
    for it in items:
        d = dict(it)
        d["split"] = assign[it["group"]]
        out.append(d)
    return out


def trajectories_to_items(episodes: list[dict], label_field: str = "label", every_step: bool = True) -> list[dict]:
    """Replay agent trajectories as contexts. One item per (episode, step): the messages seen before acting.

    episode = {"id", "steps": [{"messages": [...], "images"?: [paths], "action": str, "label"?: ...}, ...], "label"?: ...,
               "meta"?: {...}}. A step's images fill its {"type": "image"} content parts, in order.
    Each item gets meta.step, meta.n_steps, meta.steps_left and meta.is_last so the step-number confound can be
    measured by every probe. The group is the episode id.
    """
    items = []
    for e in episodes:
        steps = e.get("steps", [])
        n = len(steps)
        for t, st in enumerate(steps):
            if not every_step and t != n - 1:
                continue
            it = {"id": f"{e['id']}#{t}", "messages": st["messages"], "group": e["id"],
                  "meta": {"step": t, "n_steps": n, "steps_left": n - 1 - t, "is_last": int(t == n - 1),
                           **e.get("meta", {}), **st.get("meta", {})}}
            if "images" in st:
                it["images"] = st["images"]
            if "action" in st:
                it["target"] = st["action"]
            if label_field in st:
                it["label"] = st[label_field]
            elif label_field in e:
                it["label"] = e[label_field]
            items.append(it)
    return normalize_items(items)
