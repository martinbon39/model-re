"""Shared helpers for tool implementations: handle resolution, model rehydration, tensor artifacts."""
from __future__ import annotations

import json

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file

from ..envelope import ToolError
from ..models import LoadedModel, load_model
from ..workspace import Workspace, sha256_file


class P(BaseModel):
    """Base params: unknown keys are rejected so a typo never silently falls back to a default."""
    model_config = ConfigDict(extra="forbid")


class Seeded(P):
    seed: int = Field(0, description="Random seed for every stochastic step (splits, bootstraps, random controls).")


# ------------------------------------------------------------------ models
def get_model(ws: Workspace, hid: str) -> LoadedModel:
    h = ws.get(hid, "model")
    lm = ws.live(h.id)
    if lm is not None:
        return lm
    src = h.meta["open_args"]
    lm = load_model(**src)
    for step in h.meta.get("lineage", []):
        apply_delta_file(lm, step["path"], expect_sha=step.get("sha256"))
    ws.set_live(h.id, lm)
    return lm


def apply_delta_file(lm: LoadedModel, path: str, expect_sha: str | None = None):
    if expect_sha and sha256_file(path) != expect_sha:
        raise ToolError("precondition", f"delta file {path} does not match its recorded sha256",
                        hint="the artifact was modified; rebuild the edit")
    new = load_file(path)
    sd = dict(lm.model.named_parameters())
    with torch.no_grad():
        for k, v in new.items():
            if k not in sd:
                raise ToolError("incompatible", f"delta names parameter {k} absent from the model")
            sd[k].copy_(v.to(sd[k].dtype))
    lm.invalidate_sha()


def register_derived_model(ws: Workspace, parent_hid: str, lm: LoadedModel, changed: dict[str, torch.Tensor],
                           name: str | None, op: dict) -> str:
    """Store the changed parameters (full new values) as a delta artifact and a lineage step on a new handle."""
    parent = ws.get(parent_hid, "model")
    hid = ws.new_id("model", name)
    path = ws.artifact_path(hid, ".delta.safetensors")
    save_file({k: v.detach().contiguous().cpu() for k, v in changed.items()}, str(path))
    step = {"op": op, "path": str(path), "sha256": sha256_file(path), "params": sorted(changed)}
    meta = {"open_args": parent.meta["open_args"], "source": parent.meta["source"],
            "lineage": parent.meta.get("lineage", []) + [step], "parent": parent_hid}
    lm.invalidate_sha()
    ws.put("model", hid, meta, obj=lm, sha256=lm.weights_sha256())
    return hid


# ------------------------------------------------------------------ tensors and json artifacts
def save_tensors(ws: Workspace, hid: str, tensors: dict[str, torch.Tensor]) -> tuple[str, str]:
    path = ws.artifact_path(hid, ".safetensors")
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().contiguous().cpu().float() for k, v in tensors.items()}, str(tmp))
    tmp.replace(path)
    return str(path), sha256_file(path)


def load_tensors(path: str) -> dict[str, torch.Tensor]:
    return load_file(path)


def save_json(ws: Workspace, hid: str, obj) -> tuple[str, str]:
    path = ws.artifact_path(hid, ".json")
    path.write_text(json.dumps(obj, sort_keys=True))
    return str(path), sha256_file(path)


def load_json(path: str):
    return json.loads(open(path).read())


def get_items(ws: Workspace, hid: str, split: str | None = None) -> list[dict]:
    h = ws.get(hid, "dataset")
    items = ws.live(h.id)
    if items is None:
        items = load_json(h.meta["path"])
        ws.set_live(h.id, items)
    if split:
        sel = [it for it in items if it.get("split") == split]
        if not sel:
            raise ToolError("precondition", f"dataset {hid} has no items in split {split!r}",
                            hint="run split_dataset first", next_tools=["split_dataset"])
        return sel
    return items


def get_direction(ws: Workspace, hid: str) -> torch.Tensor:
    h = ws.get(hid, "direction")
    v = ws.live(h.id)
    if v is None:
        v = load_tensors(h.meta["path"])["v"]
        ws.set_live(h.id, v)
    return v


def put_direction(ws: Workspace, name: str | None, v: torch.Tensor, meta: dict) -> str:
    hid = ws.new_id("direction", name)
    v = v.detach().float().cpu()
    path, sha = save_tensors(ws, hid, {"v": v})
    ws.put("direction", hid, {**meta, "path": path, "dim": int(v.numel()), "norm": float(v.norm())}, obj=v, sha256=sha)
    return hid


def labels_of(items: list[dict], field: str = "label") -> np.ndarray:
    try:
        return np.asarray([float(it[field]) if field != "label" or "label" in it else np.nan for it in items])
    except KeyError as e:
        raise ToolError("precondition", f"an item lacks the field {e}")


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / (v.norm() + 1e-12)


def random_unit_dirs(d: int, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed + 7919)
    r = torch.randn(n, d, generator=g)
    return r / r.norm(dim=1, keepdim=True)
