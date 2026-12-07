"""Weight access helpers that hide layout differences (nn.Linear is [out, in]; GPT-2 Conv1D is [in, out])."""
from __future__ import annotations

import torch
from torch import nn


def is_conv1d(mod: nn.Module) -> bool:
    return type(mod).__name__ == "Conv1D"


def linear_weight(mod: nn.Module) -> torch.Tensor:
    """Weight as [out_features, in_features], a view when possible."""
    w = mod.weight
    return w.T if is_conv1d(mod) else w


def add_to_linear(mod: nn.Module, delta_out_in: torch.Tensor):
    with torch.no_grad():
        if is_conv1d(mod):
            mod.weight.add_(delta_out_in.T.to(mod.weight.dtype))
        else:
            mod.weight.add_(delta_out_in.to(mod.weight.dtype))


def residual_writers(lm) -> list[tuple[str, nn.Module]]:
    """Every module whose output is added to the residual stream: embeddings, mixer output projections, MLP down
    projections. Used by directional weight orthogonalization."""
    out = []
    if lm.arch.embed_path:
        out.append((lm.arch.embed_path, lm.module(lm.arch.embed_path)))
    for li in lm.arch.layers:
        if li.mixer_path:
            mixer = lm.module(li.mixer_path)
            for nm in ("o_proj", "out_proj", "c_proj", "dense", "wo"):
                if hasattr(mixer, nm):
                    out.append((f"{li.mixer_path}.{nm}", getattr(mixer, nm)))
                    break
        if li.down_path:
            out.append((li.down_path, lm.module(li.down_path)))
        elif li.mlp_path:
            mlp = lm.module(li.mlp_path)
            for n, m in mlp.named_modules():
                if n.endswith(("down_proj", "w2", "c_proj")) and hasattr(m, "weight"):
                    out.append((f"{li.mlp_path}.{n}", m))
    return out
