"""Forward passes with captures and interventions at canonical sites.

All batches are right-padded: for causal models (attention, Gated DeltaNet, SSM) padding after the content does not
change earlier positions, so reading position i of item k is exact. Interventions take a per-item position mask, so
"steer every real token" never touches padding.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

import torch

from .data import render
from .envelope import ToolError
from .models import LoadedModel, normalize_site, resolve_site


@dataclass
class Batch:
    input_ids: torch.Tensor      # [B, T]
    attention_mask: torch.Tensor # [B, T]
    lengths: list[int]
    texts: list[str]
    extra: dict = field(default_factory=dict)  # model inputs besides ids and mask (pixel_values, image_grid_thw...)

    def model_inputs(self) -> dict:
        return {"input_ids": self.input_ids, "attention_mask": self.attention_mask, **self.extra}

    def extend(self, new_ids: list[int]) -> "Batch":
        """A one-item batch with tokens appended after the real tokens (generation, target scoring)."""
        if self.input_ids.shape[0] != 1:
            raise ToolError("internal", "Batch.extend works on one item")
        L = self.lengths[0]
        add = torch.tensor([new_ids], dtype=self.input_ids.dtype, device=self.input_ids.device)
        ids = torch.cat([self.input_ids[:, :L], add], 1)
        extra = dict(self.extra)
        if "mm_token_type_ids" in extra:
            extra["mm_token_type_ids"] = torch.cat([extra["mm_token_type_ids"][:, :L], torch.zeros_like(add)], 1)
        return Batch(ids, torch.ones_like(ids), [ids.shape[1]], self.texts, extra)


def _load_images(it: dict) -> list:
    from PIL import Image
    from .workspace import sha256_file
    out = []
    for path, want in zip(it["images"], it.get("images_sha256") or [None] * len(it["images"])):
        if want and sha256_file(path) != want:
            raise ToolError("precondition", f"item {it['id']}: {path} changed since the dataset was made",
                            hint="rebuild the dataset if the change is deliberate")
        with Image.open(path) as im:
            out.append(im.convert("RGB"))
    return out


def _encode_with_images(lm: LoadedModel, items: list[dict], texts: list[str], device) -> tuple[list[int], dict, torch.Tensor]:
    if lm.processor is None:
        raise ToolError("incompatible", "items carry images but this model has no image processor"
                        + (f": {lm.processor_error}" if lm.processor_error else " (no vision tower)"),
                        hint="open a vision-language model; if it has a vision tower, install pillow and torchvision")
    images = [im for it in items if it.get("images") for im in _load_images(it)]
    proc = lm.processor
    old_side = proc.tokenizer.padding_side
    proc.tokenizer.padding_side = "right"
    try:
        enc = proc(text=texts, images=images or None, return_tensors="pt", padding=True)
    except Exception as e:  # noqa: BLE001 - processor errors are opaque; surface them with the item count
        raise ToolError("invalid_params", f"the image processor rejected the batch: {type(e).__name__}: {str(e)[:300]}",
                        hint="check one image placeholder per image and that the files are readable images")
    finally:
        proc.tokenizer.padding_side = old_side
    lengths = enc["attention_mask"].sum(1).tolist()
    extra = {k: v.to(device) for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
    return lengths, extra, enc


def encode(lm: LoadedModel, items: list[dict], add_generation_prompt: bool = True, suffix_field: str | None = None,
           max_length: int = 4096) -> Batch:
    """Tokenize items into a right-padded batch. Items with `images` go through the model's processor, at the
    file's resolution (rounded to the patch grid): resize images beforehand to what the agent saw."""
    tok = lm.tokenizer
    texts = []
    for it in items:
        t = render(it, tok, add_generation_prompt)
        if suffix_field:
            t = t + it.get(suffix_field, "")
        texts.append(t)
    if any(it.get("images") for it in items):
        lengths, extra, enc = _encode_with_images(lm, items, texts, lm.device)
        long = [k for k, L in enumerate(lengths) if L > max_length]
        if long:
            raise ToolError("invalid_params", f"{len(long)} item(s) exceed {max_length} tokens with their image tokens "
                            f"(first: item {long[0]}, {lengths[long[0]]} tokens)",
                            hint="downscale the images (each 32x32 pixel block is one token on Qwen-VL models)")
        return Batch(enc["input_ids"].to(lm.device), enc["attention_mask"].to(lm.device), lengths, texts, extra)
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    long = [k for k, x in enumerate(ids) if len(x) > max_length]
    if long:
        raise ToolError("invalid_params", f"{len(long)} item(s) exceed {max_length} tokens (first: item {long[0]}, "
                        f"{len(ids[long[0]])} tokens); truncation would cut the end, where 'last' positions are read",
                        hint="shorten the items (drop old history the way the agent's own harness does)")
    if any(len(x) == 0 for x in ids):
        raise ToolError("invalid_params", "an item renders to zero tokens")
    T = max(len(x) for x in ids)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    inp = torch.full((len(ids), T), pad, dtype=torch.long)
    att = torch.zeros((len(ids), T), dtype=torch.long)
    for k, x in enumerate(ids):
        inp[k, : len(x)] = torch.tensor(x)
        att[k, : len(x)] = 1
    return Batch(inp.to(lm.device), att.to(lm.device), [len(x) for x in ids], texts)


def resolve_positions(lm: LoadedModel, batch: Batch, spec: str | int) -> list[list[int]]:
    """Per item, the token positions a spec refers to.

    'last' (last real token), 'all', an int (negative counts from the end of the real tokens), 'token:<s>' (last
    occurrence of the first token of <s>), 'first_token:<s>'.
    """
    out = []
    for k, L in enumerate(batch.lengths):
        if spec == "last":
            out.append([L - 1])
        elif spec == "all":
            out.append(list(range(L)))
        elif isinstance(spec, int) or (isinstance(spec, str) and spec.lstrip("-").isdigit()):
            i = int(spec)
            i = i + L if i < 0 else i
            if not 0 <= i < L:
                raise ToolError("invalid_params", f"position {spec} out of range for an item of {L} tokens")
            out.append([i])
        elif isinstance(spec, str) and (spec.startswith("token:") or spec.startswith("first_token:")):
            s = spec.split(":", 1)[1]
            tid = lm.tokenizer(s, add_special_tokens=False)["input_ids"]
            if not tid:
                raise ToolError("invalid_params", f"{s!r} tokenizes to nothing")
            tid = tid[0]
            row = batch.input_ids[k, :L].tolist()
            hits = [j for j, t in enumerate(row) if t == tid]
            if not hits:
                raise ToolError("precondition", f"token {s!r} not found in item {k}",
                                hint="every item must contain the token, or use position='last'")
            out.append([hits[-1] if spec.startswith("token:") else hits[0]])
        else:
            raise ToolError("invalid_params", f"unknown position spec {spec!r}",
                            hint="use 'last', 'all', an int, 'token:<s>' or 'first_token:<s>'")
    return out


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, new):
    if isinstance(out, tuple):
        return (new,) + tuple(out[1:])
    return new


class Hooks:
    """Register captures and interventions; use as a context manager around forward passes."""

    def __init__(self, lm: LoadedModel):
        self.lm = lm
        self.handles = []
        self.store: dict[str, torch.Tensor] = {}
        self.fired: dict[str, int] = {}

    def capture(self, site: str, key: str | None = None, detach: bool = True):
        """Store the site's activation. Detached captures are copied to CPU float32 (uniform device under multi-GPU
        sharding); detach=False keeps the live tensor on its device for gradients."""
        site = normalize_site(self.lm, site)
        path, kind = resolve_site(self.lm, site)
        mod = self.lm.module(path)
        key = key or site
        if kind == "out":
            def hook(m, args, out):
                h = _hidden(out)
                self.store[key] = h.detach().float().cpu() if detach else h
            self.handles.append(mod.register_forward_hook(hook))
        else:
            def pre(m, args, kwargs):
                h = args[0] if args else kwargs.get("hidden_states")
                self.store[key] = h.detach().float().cpu() if detach else h
            self.handles.append(mod.register_forward_pre_hook(pre, with_kwargs=True))

    def intervene(self, site: str, fn: Callable[[torch.Tensor], torch.Tensor]):
        """fn(h) -> new h, h of shape [B, T, d]. Applied at the site output (or input for *_pre / mlp_hidden)."""
        site = normalize_site(self.lm, site)
        path, kind = resolve_site(self.lm, site)
        mod = self.lm.module(path)
        self.fired.setdefault(site, 0)
        orig = fn

        def fn(h, _orig=orig, _site=site):
            self.fired[_site] += 1
            return _orig(h)
        if kind == "out":
            def hook(m, args, out):
                return _replace(out, fn(_hidden(out)))
            self.handles.append(mod.register_forward_hook(hook))
        else:
            def pre(m, args, kwargs):
                if args:
                    return (fn(args[0]),) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = fn(kwargs["hidden_states"])
                return args, kwargs
            self.handles.append(mod.register_forward_pre_hook(pre, with_kwargs=True))

    def assert_fired(self):
        """An intervention that never ran must not be reported as 'no effect' (vLLM hooks once silently never fired)."""
        dead = [s for s, n in self.fired.items() if n == 0]
        if dead:
            raise ToolError("internal", f"intervention at {dead} never executed during the forward pass",
                            hint="the site's module was not called (wrong path, fused kernel or cached path)")

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


def forward(lm: LoadedModel, batch: Batch):
    with torch.no_grad():
        out = lm.model(**batch.model_inputs(), use_cache=False)
    return out.logits


def position_mask(batch: Batch, positions: list[list[int]]) -> torch.Tensor:
    m = torch.zeros(batch.input_ids.shape, dtype=torch.bool, device=batch.input_ids.device)
    for k, ps in enumerate(positions):
        m[k, ps] = True
    return m


def add_vector(vec: torch.Tensor, mask: torch.Tensor, scale: float | torch.Tensor):
    def fn(h):
        v = vec.to(h.dtype).to(h.device)
        s = scale if not isinstance(scale, torch.Tensor) else scale.to(h.dtype).to(h.device).view(-1, 1, 1)
        return h + (mask.unsqueeze(-1).to(h.device, h.dtype) * s) * v
    return fn


def project_out(directions: torch.Tensor, mask: torch.Tensor | None = None):
    """Remove the span of `directions` [k, d] (orthonormalized here) from h."""
    U, S, _ = torch.linalg.svd(directions.T.float(), full_matrices=False)  # rank-revealing, unlike QR
    q = U[:, S > S.max() * 1e-6]  # [d, rank]

    def fn(h):
        Q = q.to(h.dtype).to(h.device)
        proj = (h @ Q) @ Q.T
        if mask is not None:
            proj = proj * mask.unsqueeze(-1).to(h.device, h.dtype)
        return h - proj
    return fn


def batched(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


@contextmanager
def eval_mode(lm: LoadedModel):
    was = lm.model.training
    lm.model.eval()
    try:
        yield
    finally:
        lm.model.train(was)
