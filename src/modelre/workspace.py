"""Workspace: persistent named handles, artifacts on disk, and the append-only evidence ledger.

A handle is `kind:name` (e.g. `model:base`, `dataset:done_vs_continue`, `acts:L12`). Everything a tool produces that
another tool may consume gets a handle, so an agent never passes tensors around, only names. Handles and artifacts live
under the workspace directory, so a CLI process, the MCP server and the Python library all see the same state.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .envelope import ToolError

KINDS = ("model", "dataset", "acts", "direction", "probe", "sae", "lens", "prereg", "unknown", "scores")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class Handle:
    id: str
    kind: str
    meta: dict = field(default_factory=dict)
    sha256: str | None = None
    created: str = field(default_factory=now_iso)

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "meta": self.meta, "sha256": self.sha256, "created": self.created}


class Workspace:
    def __init__(self, root: str | os.PathLike | None = None):
        root = root or os.environ.get("MODELRE_WORKSPACE") or ".modelre"
        self.root = Path(root).resolve()
        (self.root / "artifacts").mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._live: dict[str, Any] = {}   # handle id -> in-memory object (loaded model, tensors)
        self._handles: dict[str, Handle] = {}
        self._load()

    # ---------------------------------------------------------------- persistence
    @property
    def _handles_path(self) -> Path:
        return self.root / "handles.json"

    @property
    def ledger_path(self) -> Path:
        return self.root / "ledger.jsonl"

    def _load(self):
        if self._handles_path.exists():
            for d in json.loads(self._handles_path.read_text()):
                self._handles[d["id"]] = Handle(**d)

    def _save(self):
        tmp = self._handles_path.with_suffix(".tmp")
        tmp.write_text(json.dumps([h.to_dict() for h in self._handles.values()], indent=1))
        tmp.replace(self._handles_path)

    def artifact_path(self, handle_id: str, suffix: str) -> Path:
        safe = handle_id.replace(":", "__")
        return self.root / "artifacts" / f"{safe}{suffix}"

    # ---------------------------------------------------------------- handles
    def new_id(self, kind: str, name: str | None) -> str:
        if kind not in KINDS:
            raise ToolError("internal", f"unknown handle kind {kind}")
        if name:
            if ":" in name:
                k, _, name = name.partition(":")
                if k != kind:
                    raise ToolError("invalid_params", f"name {k}:{name} has kind {k}, expected {kind}")
            if not _NAME_RE.match(name):
                raise ToolError("invalid_params", f"bad handle name {name!r}",
                                hint="use letters, digits, '_', '-', '.', at most 64 chars")
            return f"{kind}:{name}"
        with self._lock:
            n = 1 + sum(1 for h in self._handles if h.startswith(kind + ":"))
            while f"{kind}:{kind[0]}{n}" in self._handles:
                n += 1
            return f"{kind}:{kind[0]}{n}"

    def put(self, kind: str, name: str | None, meta: dict, obj: Any = None, sha256: str | None = None,
            overwrite: bool = True) -> Handle:
        hid = self.new_id(kind, name)
        with self._lock:
            if hid in self._handles and not overwrite:
                raise ToolError("invalid_params", f"handle {hid} exists", hint="pick another name")
            h = Handle(id=hid, kind=kind, meta=meta, sha256=sha256)
            self._handles[hid] = h
            if obj is not None:
                self._live[hid] = obj
            else:
                self._live.pop(hid, None)
            self._save()
            return h

    def get(self, hid: str, kind: str | None = None) -> Handle:
        if kind and ":" not in hid:
            hid = f"{kind}:{hid}"
        h = self._handles.get(hid)
        if h is None:
            known = [k for k in self._handles if not kind or k.startswith(kind + ":")]
            raise ToolError("unknown_handle", f"no handle {hid!r}",
                            hint=f"known {kind or ''} handles: {known[:20]}",
                            next_tools=["list_handles"])
        if kind and h.kind != kind:
            raise ToolError("invalid_params", f"{hid} is a {h.kind}, expected a {kind}")
        return h

    def live(self, hid: str) -> Any:
        return self._live.get(hid)

    def set_live(self, hid: str, obj: Any):
        self._live[hid] = obj

    def drop(self, hid: str) -> bool:
        with self._lock:
            self._live.pop(hid, None)
            existed = self._handles.pop(hid, None) is not None
            self._save()
            return existed

    def update_meta(self, hid: str, **kv):
        with self._lock:
            self._handles[hid].meta.update(kv)
            self._save()

    def list(self, kind: str | None = None) -> list[Handle]:
        return [h for h in self._handles.values() if kind is None or h.kind == kind]

    # ---------------------------------------------------------------- ledger
    def next_result_id(self) -> str:
        n = 0
        if self.ledger_path.exists():
            with open(self.ledger_path) as f:
                n = sum(1 for _ in f)
        return f"r-{n + 1:05d}"

    def append_ledger(self, record: dict):
        with self._lock:
            with open(self.ledger_path, "a") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def ledger(self) -> list[dict]:
        if not self.ledger_path.exists():
            return []
        return [json.loads(line) for line in open(self.ledger_path) if line.strip()]

    def find_result(self, rid: str) -> dict:
        for r in self.ledger():
            if r.get("result_id") == rid:
                return r
        raise ToolError("not_found", f"no result {rid} in the ledger", next_tools=["list_results"])
