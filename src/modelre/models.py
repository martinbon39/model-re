"""Opening models and mapping their architecture to canonical intervention sites.

The adapter is architecture-agnostic: it finds the decoder layer stack, classifies each layer's token mixer
(full attention, linear attention / Gated DeltaNet, state-space, MoE MLP...), and exposes canonical site names
(`L3.resid_post`, `L3.mixer_out`, `L3.mlp_out`, `L3.mlp_hidden`, `embed`, `final_norm`) mapped to real module
paths. Tools address sites by canonical name, never by module path, so the same recipe runs on GPT-2, Llama,
Qwen3.5 hybrids or a vision-language model.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .envelope import ToolError

MIXER_NAMES = ("self_attn", "attn", "attention", "linear_attn", "mixer", "temporal_block", "ssm")
MLP_NAMES = ("mlp", "feed_forward", "ffn", "block_sparse_moe", "moe")
DOWN_NAMES = ("down_proj", "c_proj", "fc2", "w2", "dense_4h_to_h", "fc_out", "out_proj")
FINAL_NORM_NAMES = ("norm", "ln_f", "final_layernorm", "final_norm")


@dataclass
class LayerInfo:
    index: int
    path: str
    mixer_path: str | None
    mixer_kind: str
    mlp_path: str | None
    mlp_kind: str
    down_path: str | None

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class Arch:
    layers_path: str
    layers: list[LayerInfo]
    embed_path: str | None
    final_norm_path: str | None
    unembed_path: str | None
    vision_path: str | None
    d_model: int
    vocab_size: int
    tied_embeddings: bool
    extra: dict = field(default_factory=dict)

    def sites(self) -> list[str]:
        out = ["embed"]
        for li in self.layers:
            i = li.index
            out += [f"L{i}.resid_pre", f"L{i}.resid_post"]
            if li.mixer_path:
                out.append(f"L{i}.mixer_out")
            if li.mlp_path:
                out.append(f"L{i}.mlp_out")
            if li.down_path:
                out.append(f"L{i}.mlp_hidden")
        if self.final_norm_path:
            out.append("final_norm")
        return out


@dataclass
class LoadedModel:
    model: nn.Module
    tokenizer: Any
    arch: Arch
    source: dict
    processor: Any = None
    processor_error: str | None = None
    _sha: str | None = None

    @property
    def device(self) -> torch.device:
        """Device of the input embeddings (where input ids must go, also under multi-GPU sharding)."""
        emb = self.model.get_input_embeddings() if hasattr(self.model, "get_input_embeddings") else None
        return emb.weight.device if emb is not None else next(self.model.parameters()).device

    def module(self, path: str) -> nn.Module:
        return self.model.get_submodule(path)

    def weights_sha256(self) -> str:
        if self._sha is None:
            self._sha = state_dict_sha256(self.model)
        return self._sha

    def invalidate_sha(self):
        self._sha = None


def state_dict_sha256(model: nn.Module) -> str:
    """sha256 over (name, dtype, shape, bytes) of every parameter and buffer, in sorted name order.

    It identifies the weights actually in memory, so an in-place edit changes it, unlike a file hash.
    Tied parameters are hashed once under their first name.
    """
    h = hashlib.sha256()
    seen = set()
    sd = model.state_dict(keep_vars=False)
    for name in sorted(sd):
        t = sd[name]
        if t.data_ptr() in seen and t.numel() > 0:
            continue
        seen.add(t.data_ptr())
        t = t.detach().contiguous().cpu()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


# ------------------------------------------------------------------------------ architecture discovery
def _children_named(mod: nn.Module, names) -> tuple[str, nn.Module] | tuple[None, None]:
    for n in names:
        if hasattr(mod, n) and isinstance(getattr(mod, n), nn.Module):
            return n, getattr(mod, n)
    return None, None


def _find_layer_stack(model: nn.Module, n_layers_hint: int | None) -> str:
    """The decoder layer stack: the longest ModuleList of identical-ish blocks outside any vision tower."""
    best, best_len = None, 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.ModuleList) or len(mod) == 0:
            continue
        low = name.lower()
        if any(v in low for v in ("visual", "vision", "image", "audio", "encoder.")):
            continue
        n = len(mod)
        if n_layers_hint and n == n_layers_hint:
            return name
        if n > best_len:
            best, best_len = name, n
    if best is None:
        raise ToolError("incompatible", "could not find a decoder layer stack (no nn.ModuleList of blocks)",
                        hint="the model may not be a decoder transformer; open an issue with model_inventory output")
    return best


def _mixer_kind(mod: nn.Module, attr: str, layer_type: str | None) -> str:
    if layer_type:
        return layer_type
    cname = type(mod).__name__.lower()
    if "deltanet" in cname or "linear" in attr or "linear" in cname:
        return "linear_attention"
    if "mamba" in cname or "ssm" in cname:
        return "state_space"
    return "full_attention"


def _mlp_kind(mod: nn.Module) -> str:
    cname = type(mod).__name__.lower()
    if "moe" in cname or "sparse" in cname or hasattr(mod, "experts"):
        return "moe"
    return "dense"


def _text_config(cfg):
    for k in ("text_config", "language_config", "llm_config"):
        if hasattr(cfg, k) and getattr(cfg, k) is not None:
            return getattr(cfg, k)
    return cfg


def discover_arch(model: nn.Module) -> Arch:
    cfg = getattr(model, "config", None)
    tcfg = _text_config(cfg) if cfg is not None else None
    n_hint = getattr(tcfg, "num_hidden_layers", None) or getattr(tcfg, "n_layer", None)
    layer_types = list(getattr(tcfg, "layer_types", None) or [])
    layers_path = _find_layer_stack(model, n_hint)
    stack = model.get_submodule(layers_path)
    infos = []
    for i, block in enumerate(stack):
        mattr, mixer = _children_named(block, MIXER_NAMES)
        fattr, mlp = _children_named(block, MLP_NAMES)
        down = None
        if mlp is not None:
            dattr, dmod = _children_named(mlp, DOWN_NAMES)
            if dmod is not None and _mlp_kind(mlp) == "dense":
                down = f"{layers_path}.{i}.{fattr}.{dattr}"
        lt = layer_types[i] if i < len(layer_types) else None
        infos.append(LayerInfo(
            index=i, path=f"{layers_path}.{i}",
            mixer_path=f"{layers_path}.{i}.{mattr}" if mattr else None,
            mixer_kind=_mixer_kind(mixer, mattr or "", lt) if mixer is not None else (lt or "unknown"),
            mlp_path=f"{layers_path}.{i}.{fattr}" if fattr else None,
            mlp_kind=_mlp_kind(mlp) if mlp is not None else "none",
            down_path=down))
    # embedding, final norm, unembedding
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    embed_path = final_norm_path = unembed_path = vision_path = None
    for name, mod in model.named_modules():
        if emb is not None and mod is emb:
            embed_path = name
    parent_path = layers_path.rsplit(".", 1)[0] if "." in layers_path else ""
    parent = model.get_submodule(parent_path) if parent_path else model
    nattr, _ = _children_named(parent, FINAL_NORM_NAMES)
    if nattr:
        final_norm_path = f"{parent_path}.{nattr}" if parent_path else nattr
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if out_emb is not None:
        for name, mod in model.named_modules():
            if mod is out_emb:
                unembed_path = name
    for name, mod in model.named_modules():
        low = name.lower()
        if name and low.count(".") <= 2 and any(v in low.rsplit(".", 1)[-1] for v in ("visual", "vision_tower", "vision_model")):
            vision_path = name
            break
    d_model = getattr(tcfg, "hidden_size", None) or getattr(tcfg, "n_embd", None) or emb.weight.shape[1]
    vocab = getattr(tcfg, "vocab_size", None) or (out_emb.weight.shape[0] if out_emb is not None else None)
    tied = bool(emb is not None and out_emb is not None and emb.weight.data_ptr() == out_emb.weight.data_ptr())
    return Arch(layers_path=layers_path, layers=infos, embed_path=embed_path, final_norm_path=final_norm_path,
                unembed_path=unembed_path, vision_path=vision_path, d_model=int(d_model), vocab_size=int(vocab),
                tied_embeddings=tied)


# ------------------------------------------------------------------------------ site resolution
def resolve_site(lm: LoadedModel, site: str) -> tuple[str, str]:
    """Canonical site -> (module path, hook kind). Hook kind: 'out' (module output), 'in' (module input)."""
    a = lm.arch
    if site == "embed":
        return a.embed_path, "out"
    if site == "final_norm":
        return a.final_norm_path, "out"
    if not site.startswith("L") or "." not in site:
        raise ToolError("invalid_params", f"bad site {site!r}",
                        hint="sites look like L3.resid_post; list them with model_inventory", next_tools=["model_inventory"])
    li_s, kind = site[1:].split(".", 1)
    try:
        i = int(li_s)
    except ValueError:
        raise ToolError("invalid_params", f"bad layer in site {site!r}")
    if i < 0:
        i += len(a.layers)
    if not 0 <= i < len(a.layers):
        raise ToolError("invalid_params", f"layer {i} out of range 0..{len(a.layers) - 1}")
    li = a.layers[i]
    table = {"resid_pre": (li.path, "in"), "resid_post": (li.path, "out"),
             "mixer_out": (li.mixer_path, "out"), "mlp_out": (li.mlp_path, "out"), "mlp_hidden": (li.down_path, "in")}
    if kind not in table or table[kind][0] is None:
        raise ToolError("invalid_params", f"site kind {kind!r} not available on layer {i}",
                        hint=f"available: {[k for k, v in table.items() if v[0]]}")
    return table[kind]


def normalize_site(lm: LoadedModel, site: str) -> str:
    if site.startswith("L-"):
        i, kind = site[1:].split(".", 1)
        return f"L{int(i) % len(lm.arch.layers)}.{kind}"
    return site


# ------------------------------------------------------------------------------ loading
def _dtype(name: str | None):
    return {None: None, "auto": None, "float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16}[name]


def load_model(source: str, dtype: str | None = "float32", device: str = "cpu", allow_download: bool = False,
               revision: str | None = None, trust_remote_code: bool = False) -> LoadedModel:
    """source: 'tiny:<preset>' (built from config, no download), a local directory, or a Hugging Face repo id."""
    from . import tiny
    if source.startswith("tiny:"):
        model, tok = tiny.build(source[5:])
        model = model.to(device)
        spec = {"type": "tiny", "preset": source[5:]}
        lm = LoadedModel(model=model.eval(), tokenizer=tok, arch=discover_arch(model), source=spec)
        if lm.arch.vision_path:
            try:
                lm.processor = tiny.build_processor(tok)
            except ImportError as e:
                lm.processor_error = _vision_import_hint(e)
        return lm
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    local = Path(source).exists()
    if not local and not allow_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    kw = dict(revision=revision, trust_remote_code=trust_remote_code)
    try:
        cfg = AutoConfig.from_pretrained(source, **kw)
    except Exception as e:  # noqa: BLE001 - surfaced to the agent with a hint
        raise ToolError("not_found", f"cannot read config for {source}: {e}",
                        hint="pass a local path, or set allow_download=true for a Hugging Face id")
    model = None
    archs = getattr(cfg, "architectures", None) or []
    load_kw = dict(dtype=_dtype(dtype), **kw)
    if device == "auto":  # shard across all visible GPUs (accelerate)
        load_kw["device_map"] = "auto"
    try:
        if any("ConditionalGeneration" in a or "VL" in a for a in archs):
            import transformers
            cls = getattr(transformers, archs[0], None)
            if cls is None:
                from transformers import AutoModelForImageTextToText as cls
            model = cls.from_pretrained(source, **load_kw)
        else:
            model = AutoModelForCausalLM.from_pretrained(source, **load_kw)
    except Exception as e:  # noqa: BLE001
        raise ToolError("incompatible", f"cannot load {source}: {e}")
    model = (model if device == "auto" else model.to(device)).eval()
    tok = AutoTokenizer.from_pretrained(source, **kw)
    arch = discover_arch(model)
    processor, processor_error = None, None
    if arch.vision_path:
        try:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(source, **kw)
        except ImportError as e:
            processor_error = _vision_import_hint(e)
        except Exception as e:  # noqa: BLE001 - reported in the inventory, raised when an item carries images
            processor_error = f"{type(e).__name__}: {str(e)[:300]}"
    spec = {"type": "hf", "source": source, "revision": revision, "dtype": dtype}
    if local:
        files = sorted(Path(source).glob("*.safetensors"))
        spec["files_sha256"] = {f.name: _sha_file_cached(f) for f in files}
    return LoadedModel(model=model, tokenizer=tok, arch=arch, source=spec, processor=processor,
                       processor_error=processor_error)


def _vision_import_hint(e: Exception) -> str:
    return (f"image processor unavailable ({str(e).strip().splitlines()[0][:200]}); "
            "install the vision extra: pip install 'modelre[vision]' (pillow and a torchvision build matching torch)")


def _sha_file_cached(p: Path) -> str:
    from .workspace import sha256_file
    return sha256_file(p)


def clone_model(lm: LoadedModel) -> LoadedModel:
    """Deep copy (weights included). Fine for small models; on 4B+ prefer applying edits in place to a fresh load."""
    m2 = copy.deepcopy(lm.model)
    return LoadedModel(model=m2, tokenizer=lm.tokenizer, arch=discover_arch(m2), source=dict(lm.source),
                       processor=lm.processor, processor_error=lm.processor_error)


def inventory(lm: LoadedModel, detail: bool = False) -> dict:
    a = lm.arch
    m = lm.model
    n_params = sum(p.numel() for p in m.parameters())
    by_top: dict[str, int] = {}
    for n, p in m.named_parameters():
        key = ".".join(n.split(".")[:3])
        by_top[key] = by_top.get(key, 0) + p.numel()
    kinds: dict[str, int] = {}
    for li in a.layers:
        kinds[li.mixer_kind] = kinds.get(li.mixer_kind, 0) + 1
    mlp_kinds: dict[str, int] = {}
    for li in a.layers:
        mlp_kinds[li.mlp_kind] = mlp_kinds.get(li.mlp_kind, 0) + 1
    tok = lm.tokenizer
    out = {
        "class": type(m).__name__,
        "n_params": n_params,
        "dtype": str(next(m.parameters()).dtype),
        "device": str(lm.device),
        "n_layers": len(a.layers),
        "d_model": a.d_model,
        "vocab_size": a.vocab_size,
        "tied_embeddings": a.tied_embeddings,
        "mixer_kinds": kinds,
        "layer_pattern": "".join({"full_attention": "A", "linear_attention": "L", "state_space": "S"}.get(li.mixer_kind, "?") for li in a.layers),
        "mlp_kinds": mlp_kinds,
        "vision_tower": a.vision_path,
        "image_inputs": ("not applicable (no vision tower)" if not a.vision_path else
                         "available" if lm.processor is not None else f"unavailable: {lm.processor_error}"),
        "paths": {"layers": a.layers_path, "embed": a.embed_path, "final_norm": a.final_norm_path, "unembed": a.unembed_path},
        "site_kinds": ["embed", "L{i}.resid_pre", "L{i}.resid_post", "L{i}.mixer_out", "L{i}.mlp_out", "L{i}.mlp_hidden", "final_norm"],
        "tokenizer": {"class": type(tok).__name__, "has_chat_template": bool(getattr(tok, "chat_template", None)),
                      "bos": getattr(tok, "bos_token", None), "eos": getattr(tok, "eos_token", None),
                      "pad": getattr(tok, "pad_token", None)},
        "params_by_module": dict(sorted(by_top.items(), key=lambda kv: -kv[1])[:25]),
    }
    if detail:
        out["layers"] = [li.to_dict() for li in a.layers]
        cfg = getattr(m, "config", None)
        if cfg is not None:
            try:
                out["config"] = json.loads(cfg.to_json_string())
            except Exception:  # noqa: BLE001
                out["config"] = str(cfg)[:4000]
    return out
