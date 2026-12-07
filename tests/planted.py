"""Plant a known mechanism in a tiny model with raw torch and transformers only (no modelre code), so a bug in the
library's site resolution or position handling cannot be mirrored between planting and recovery.

Mechanism: at layer L the MLP down projection gets a rank-one edit that writes direction d (scaled) when the trigger
token 'paris' is the current token; the output head gets a rank-one edit that maps d to the token 'done'.
Ground truth: layer L, down_proj, direction d.
"""
from __future__ import annotations

import random

import torch

CITIES_NEG = ["london", "rome", "berlin", "madrid"]
FILLER = ["the", "a", "cat", "dog", "tree", "house", "road", "sky", "sea", "red", "green", "blue", "one", "two",
          "three", "page", "button", "window", "menu", "text", "file", "cell", "row", "value", "step", "screen"]


def make_items(n: int, seed: int = 0, positive_frac: float = 0.5) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for i in range(n):
        L = rng.randint(4, 14)
        words = [rng.choice(FILLER) for _ in range(L)]
        pos = i < int(n * positive_frac)
        words.append("paris" if pos else rng.choice(CITIES_NEG))
        items.append({"id": f"x{seed}_{i}", "text": " ".join(words), "label": int(pos), "group": f"g{seed}_{i // 2}",
                      "meta": {"n_words": L + 1}})
    rng.shuffle(items)
    return items


def _layers(model):
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList) and "visual" not in name:
            return mod
    raise RuntimeError("no decoder layer list")


def plant(lm, layer: int = 1, alpha: float = 4.0, beta: float = 3.0, seed: int = 123) -> torch.Tensor:
    """Edit lm.model in place (lm only provides .model and .tokenizer); returns the unit direction d."""
    model, tok = lm.model, lm.tokenizer
    g = torch.Generator().manual_seed(seed)
    d_model = model.get_input_embeddings().weight.shape[1]
    d = torch.randn(d_model, generator=g)
    d = d / d.norm()
    block = _layers(model)[layer]
    down = block.mlp.down_proj
    keys, resid = [], []
    h1 = down.register_forward_pre_hook(lambda m, a: keys.append(a[0][0, -1].detach().float()))
    h2 = block.register_forward_hook(lambda m, a, o: resid.append((o[0] if isinstance(o, tuple) else o)[0, -1].detach().float()))
    labels = []
    with torch.no_grad():
        for it in make_items(64, seed=999):
            ids = torch.tensor([tok(it["text"], add_special_tokens=False)["input_ids"]])
            model(input_ids=ids, use_cache=False)
            labels.append(it["label"])
    h1.remove()
    h2.remove()
    K, R, y = torch.stack(keys), torch.stack(resid), torch.tensor(labels)
    u = K[y == 1].mean(0) - K[y == 0].mean(0)
    scale = alpha * float(R.norm(dim=1).mean())
    with torch.no_grad():
        down.weight += scale * torch.outer(d, u) / float(u @ u)
        done = tok("done", add_special_tokens=False)["input_ids"][0]
        head = model.get_output_embeddings()
        head.weight[done] += beta * d * head.weight.norm(dim=1).mean() * 10
    lm.invalidate_sha()
    return d
