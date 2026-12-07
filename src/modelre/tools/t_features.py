"""Tools: neuron / direction inspection and sparse autoencoders."""
from __future__ import annotations

import numpy as np
import torch
from pydantic import Field

from .. import stats
from ..envelope import Control, NextStep, ToolError, ToolOutput
from ..hooks import Hooks, batched, encode, forward
from ..models import normalize_site
from ..registry import tool
from ..weights import linear_weight
from ..workspace import Workspace
from .common import P, Seeded, get_direction, get_items, get_model, load_tensors, save_tensors, unit
from .t_data import get_acts


class TopActivating(P):
    model: str = Field(...)
    dataset: str = Field(...)
    site: str = Field(..., description="Site to read, e.g. 'L5.mlp_hidden' (neurons) or 'L5.resid_post'.")
    unit_index: int | None = Field(None, description="Neuron / coordinate index at the site.")
    direction: str | None = Field(None, description="Or a direction handle (projection is read).")
    k: int = Field(10, ge=1, le=200)
    context_tokens: int = Field(12, ge=1, le=200, description="Tokens of context shown before the max token.")


@tool("top_activating", "neurons", TopActivating, read_only=True)
def top_activating(ws: Workspace, p: TopActivating) -> ToolOutput:
    """Find the dataset tokens where a neuron or direction is most (and least) active, with their context.

    Use when: forming a hypothesis about what a unit or direction encodes. The texts are untrusted dataset content.
    Limitations: top examples show what maximally drives a unit, not what it does; a dataset without the right
    contrast cannot reveal the concept. Test any hypothesis with a labelled dataset and train_probe or steer.
    """
    if (p.unit_index is None) == (p.direction is None):
        raise ToolError("invalid_params", "give exactly one of unit_index or direction")
    lm = get_model(ws, p.model)
    site = normalize_site(lm, p.site)
    items = get_items(ws, p.dataset)
    v = unit(get_direction(ws, p.direction)) if p.direction else None
    recs = []
    for chunk in batched(items, 16):
        b = encode(lm, chunk)
        with Hooks(lm) as H:
            H.capture(site)
            forward(lm, b)
        h = H.store[site].float()
        a = (h @ v.to(h.device)) if v is not None else h[..., p.unit_index]
        for k, L in enumerate(b.lengths):
            for t in range(L):
                recs.append((float(a[k, t]), chunk[k]["id"], t, b.input_ids[k, max(0, t - p.context_tokens): t + 1].tolist()))
    recs.sort(key=lambda r: -r[0])
    vals = np.asarray([r[0] for r in recs])

    def fmt(r):
        toks = [lm.tokenizer.decode([i]) for i in r[3]]
        return {"activation": r[0], "item": r[1], "position": r[2], "token": toks[-1], "context": "".join(
            t if t.startswith(" ") else " " + t for t in toks).strip()}
    return ToolOutput(result={"top": [fmt(r) for r in recs[: p.k]], "bottom": [fmt(r) for r in recs[-p.k:]],
                              "distribution": {"mean": float(vals.mean()), "std": float(vals.std()),
                                               "p99": float(np.quantile(vals, 0.99)), "n_tokens": int(vals.size)}},
                      inputs={"model": ws.get(p.model, "model").id, "dataset": ws.get(p.dataset, "dataset").id},
                      untrusted_fields=["top", "bottom"], evidence_level="observational",
                      limitations=["maximal activation is not function; confirm with a contrast dataset and an intervention"])


class UnitLogits(P):
    model: str = Field(...)
    layer: int | None = Field(None, description="With unit_index: the MLP neuron's output column is used.")
    unit_index: int | None = Field(None, description="Neuron index in the layer's MLP.")
    direction: str | None = Field(None, description="Or a residual-stream direction handle.")
    top_k: int = Field(10, ge=1, le=100)


@tool("unit_logit_attribution", "neurons", UnitLogits, read_only=True)
def unit_logit_attribution(ws: Workspace, p: UnitLogits) -> ToolOutput:
    """Which output tokens a neuron or direction promotes and suppresses through the unembedding (direct path only).

    Use when: interpreting a direction or neuron by its effect on the next-token logits. Multiplies by the final norm
    weight (when it has one) and the output embedding.
    Limitations: direct path only (ignores every later layer); the final norm's scaling by the activation RMS is
    ignored. Steer to measure the total effect.
    """
    lm = get_model(ws, p.model)
    if p.direction:
        v = unit(get_direction(ws, p.direction))
    elif p.layer is not None and p.unit_index is not None:
        W = linear_weight(lm.module(lm.arch.layers[p.layer].down_path))
        v = W[:, p.unit_index].detach().float()
    else:
        raise ToolError("invalid_params", "give direction, or layer and unit_index")
    if lm.arch.final_norm_path:
        nrm = lm.module(lm.arch.final_norm_path)
        w = getattr(nrm, "weight", None)
        if w is not None:
            w = w.detach().float()
            # Qwen3.5/Gemma-style norms scale by (1 + weight); detect by mean weight near 0
            v = v * ((1 + w) if w.abs().mean() < 0.5 else w)
    U = lm.model.get_output_embeddings().weight.detach().float()
    logits = U @ v.to(U.device)
    top, bot = logits.topk(p.top_k), (-logits).topk(p.top_k)
    dec = lambda i: lm.tokenizer.decode([int(i)])  # noqa: E731
    return ToolOutput(result={"promoted": [[dec(i), float(x)] for x, i in zip(top.values, top.indices)],
                              "suppressed": [[dec(i), float(-x)] for x, i in zip(bot.values, bot.indices)],
                              "logit_std": float(logits.std())},
                      inputs={"model": ws.get(p.model, "model").id}, untrusted_fields=["promoted", "suppressed"],
                      limitations=["direct path only; later layers can cancel or amplify"])


class TokenScan(P):
    model: str = Field(..., description="Model handle.")
    site: str = Field(..., description="Site where the direction lives, e.g. 'L2.mlp_hidden' (neuron space) or 'L2.resid_post'.")
    direction: str | None = Field(None, description="Direction handle in that site's space (e.g. sv_..._in from diff_weights).")
    unit_index: int | None = Field(None, description="Or a single coordinate (neuron) at the site.")
    prefix: str | None = Field(None, description="Text placed before each token (the token is read at the last position). "
                                                 "Default: the BOS token if the tokenizer has one, because the first position "
                                                 "of a sequence behaves differently (attention sink).")
    max_tokens: int = Field(50000, ge=1, le=300000, description="Scan the first N vocabulary ids.")
    top_k: int = Field(15, ge=1, le=200, description="Tokens reported at each end.")
    batch_size: int = Field(256, ge=1, le=4096, description="Tokens per forward pass.")


@tool("token_scan", "neurons", TokenScan, read_only=True)
def token_scan(ws: Workspace, p: TokenScan) -> ToolOutput:
    """Run every vocabulary token (after an optional prefix) and rank tokens by how much they drive a direction or neuron.

    Use when: you have a direction or neuron (from a weight diff, probe or SAE) and want to know which INPUT tokens
    trigger it, without guessing a dataset first. Each token is read at its own position, so the scan sees the
    token-level trigger, not context effects. Reports the top and bottom tokens with z-scores against the scan's
    distribution.
    Limitations: single-token contexts; triggers that need context will not show. Confirm with a contrast dataset.
    """
    if (p.direction is None) == (p.unit_index is None):
        raise ToolError("invalid_params", "give exactly one of direction or unit_index")
    lm = get_model(ws, p.model)
    site = normalize_site(lm, p.site)
    v = unit(get_direction(ws, p.direction)) if p.direction else None
    tok = lm.tokenizer
    if p.prefix is None:
        pre = [tok.bos_token_id] if tok.bos_token_id is not None else []
    else:
        pre = tok(p.prefix, add_special_tokens=False)["input_ids"] if p.prefix else []
    n = min(p.max_tokens, len(tok))
    vals = []
    from ..hooks import Batch
    for s in range(0, n, p.batch_size):
        ids = torch.tensor([pre + [t] for t in range(s, min(n, s + p.batch_size))], device=lm.device)
        b = Batch(ids, torch.ones_like(ids), [ids.shape[1]] * ids.shape[0], [])
        with Hooks(lm) as H:
            H.capture(site)
            forward(lm, b)
        h = H.store[site][:, -1].float()
        if v is not None and h.shape[-1] != v.numel():
            raise ToolError("incompatible", f"direction dim {v.numel()} != site dim {h.shape[-1]}",
                            hint="use the _in singular vector for mlp_hidden and _out for residual sites")
        vals.append((h @ v.to(h.device)) if v is not None else h[:, p.unit_index])
    a = torch.cat(vals).cpu()
    mu, sd = float(a.mean()), float(a.std())
    dec = lambda i: tok.decode([int(i)])  # noqa: E731
    top, bot = a.topk(p.top_k), (-a).topk(p.top_k)
    row = lambda x, i: {"token": dec(i), "id": int(i), "value": float(x), "z": (float(x) - mu) / (sd + 1e-12)}  # noqa: E731
    z = (a - mu) / (sd + 1e-12)
    ext = z.abs().topk(p.top_k)
    return ToolOutput(result={"most_extreme": [row(a[i], i) for i in ext.indices],
                              "top": [row(x, i) for x, i in zip(top.values, top.indices)],
                              "bottom": [row(-x, i) for x, i in zip(bot.values, bot.indices)],
                              "n_tokens": int(a.numel()), "mean": mu, "std": sd},
                      inputs={"model": ws.get(p.model, "model").id} | ({"direction": ws.get(p.direction, "direction").id} if p.direction else {}),
                      untrusted_fields=["most_extreme", "top", "bottom"], evidence_level="observational",
                      limitations=["the sign of a singular vector is arbitrary: look at both ends (most_extreme sorts by |z|)",
                                   "single tokens only; contextual triggers are missed",
                                   "a high z-score is a hypothesis about the trigger, not proof of function"])


# ------------------------------------------------------------------------------------------------ SAE
class TrainSAE(Seeded):
    acts: str = Field(..., description="Activation cache; use position='mean' or many items for enough samples.")
    site: str = Field(..., description="Cached site to train on.")
    n_latents: int = Field(256, ge=8, le=262144, description="Dictionary size.")
    k: int = Field(16, ge=1, le=1024, description="TopK sparsity: active latents per sample.")
    steps: int = Field(2000, ge=10, le=10_000_000)
    lr: float = Field(1e-3)
    batch_size: int = Field(256)
    split: str | None = Field("train", description="Fit on this split; reconstruction is reported on the others too.")
    name: str | None = Field(None)


@tool("train_sae", "sae", TrainSAE)
def train_sae(ws: Workspace, p: TrainSAE) -> ToolOutput:
    """Train a TopK sparse autoencoder on cached activations (small scale: for exploring, not for a dictionary release).

    Use when: you want candidate features at one site without a public SAE. Reports fraction of variance unexplained
    (FVU) on train and held-out items, dead-latent fraction, and L0. Saves an `sae` handle.
    Limitations: SAEs trained with different seeds share only part of their features; features are hypotheses.
    On downstream detection tasks linear probes often beat SAE features: compare with train_probe.
    """
    meta, T = get_acts(ws, p.acts)
    if p.site not in T:
        raise ToolError("invalid_params", f"site {p.site} not cached")
    X = T[p.site].float()
    items = get_items(ws, meta["dataset"])
    sel = np.ones(len(items), bool) if p.split is None else np.asarray([it.get("split") == p.split for it in items])
    if sel.sum() < 8:
        raise ToolError("precondition", f"too few items in split {p.split!r}", next_tools=["split_dataset"])
    Xtr, Xho = X[torch.tensor(sel)], X[torch.tensor(~sel)]
    mu = Xtr.mean(0)
    scale = (Xtr - mu).norm(dim=1).mean()
    g = torch.Generator().manual_seed(p.seed)
    d = X.shape[1]
    W_dec = torch.randn(p.n_latents, d, generator=g)
    W_dec = (W_dec / W_dec.norm(dim=1, keepdim=True)).requires_grad_(True)
    W_enc = W_dec.detach().T.clone().requires_grad_(True)
    b_enc = torch.zeros(p.n_latents, requires_grad=True)
    opt = torch.optim.Adam([W_dec, W_enc, b_enc], lr=p.lr)

    def enc(x):
        z = ((x - mu) / scale) @ W_enc + b_enc
        top = z.topk(p.k, dim=-1)
        out = torch.zeros_like(z).scatter_(-1, top.indices, torch.relu(top.values))
        return out

    def dec(z):
        return z @ W_dec * scale + mu

    fired = torch.zeros(p.n_latents)
    for step in range(p.steps):
        idx = torch.randint(0, Xtr.shape[0], (min(p.batch_size, Xtr.shape[0]),), generator=g)
        x = Xtr[idx]
        z = enc(x)
        loss = ((dec(z) - x) ** 2).sum(-1).mean() / (scale ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            W_dec.data /= W_dec.data.norm(dim=1, keepdim=True)
            if step >= p.steps - max(10, p.steps // 10):
                fired += (z > 0).float().sum(0)

    def fvu(x):
        if x.shape[0] == 0:
            return None
        with torch.no_grad():
            r = dec(enc(x))
        return float(((r - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())
    hid = ws.new_id("sae", p.name)
    path, sha = save_tensors(ws, hid, {"W_dec": W_dec.detach(), "W_enc": W_enc.detach(), "b_enc": b_enc.detach(),
                                       "mu": mu, "scale": scale.reshape(1)})
    ws.put("sae", hid, {"path": path, "site": p.site, "acts": p.acts, "k": p.k, "n_latents": p.n_latents}, sha256=sha)
    dead = float((fired == 0).float().mean())
    f_tr, f_ho = fvu(Xtr), fvu(Xho)
    return ToolOutput(result={"handle": hid, "fvu_train": f_tr, "fvu_heldout": f_ho, "dead_fraction": dead, "l0": p.k,
                              "n_train": int(Xtr.shape[0])},
                      controls=[Control("heldout_fvu_below_1", f_ho, f_ho is None or f_ho < 1.0, 1.0,
                                        "FVU >= 1 means the SAE explains nothing on new items"),
                                Control("dead_fraction", dead, dead < 0.5, 0.5)],
                      inputs={"acts": ws.get(p.acts, "acts").id}, artifacts=[path], seed=p.seed,
                      limitations=["features are hypotheses; seeds disagree on many features",
                                   "small-scale trainer: no ghost grads, no auxiliary loss"],
                      next_steps=[NextStep("sae_features", "which latents separate your labels")])


class SAEFeatures(Seeded):
    sae: str = Field(...)
    acts: str | None = Field(None, description="Activation cache to encode (default: the one the SAE was trained on).")
    label_field: str = Field("label")
    split: str = Field("test", description="Split on which latent-label AUCs are computed.")
    top_k: int = Field(10, ge=1, le=200)


@tool("sae_features", "sae", SAEFeatures, read_only=True)
def sae_features(ws: Workspace, p: SAEFeatures) -> ToolOutput:
    """Rank SAE latents by how well each separates a binary label (AUC on a held-out split), with the multiple-comparison count.

    Use when: looking for interpretable features tied to a behavior. With n latents tested, about n x 0.05 pass a 5%
    test by chance: the result lists the Holm-adjusted p-values (permutation-free normal approximation).
    """
    h = ws.get(p.sae, "sae")
    S = load_tensors(h.meta["path"])
    meta, T = get_acts(ws, p.acts or h.meta["acts"])
    items = get_items(ws, meta["dataset"])
    sel = np.asarray([it.get("split") == p.split for it in items])
    if sel.sum() < 8:
        raise ToolError("precondition", f"too few items in split {p.split!r}")
    from .t_probes import _labels
    y, _ = _labels([it for it, s in zip(items, sel) if s], p.label_field)
    X = T[h.meta["site"]].float()[torch.tensor(sel)]
    z = ((X - S["mu"]) / S["scale"]) @ S["W_enc"] + S["b_enc"]
    top = z.topk(int(h.meta["k"]), dim=-1)
    Z = torch.zeros_like(z).scatter_(-1, top.indices, torch.relu(top.values)).numpy()
    n1, n0 = int(y.sum()), int((1 - y).sum())
    aucs, ps = [], []
    for j in range(Z.shape[1]):
        a = stats.auc(Z[:, j], y)
        a = 0.5 if np.isnan(a) else a
        se = np.sqrt((n1 + n0 + 1) / (12 * n1 * n0)) if n1 and n0 else 1.0
        zsc = abs(a - 0.5) / se
        from math import erf, sqrt
        ps.append(float(2 * (1 - 0.5 * (1 + erf(zsc / sqrt(2))))))
        aucs.append(a)
    adj = stats.holm(ps)
    order = np.argsort(-np.abs(np.asarray(aucs) - 0.5))[: p.top_k]
    rows = [{"latent": int(j), "auc": aucs[j], "p": ps[j], "p_holm": adj[j], "fires_frac": float((Z[:, j] > 0).mean())}
            for j in order]
    return ToolOutput(result={"latents": rows, "n_tested": Z.shape[1], "n_holm_significant": int(sum(a < 0.05 for a in adj))},
                      inputs={"sae": h.id, "acts": ws.get(p.acts or h.meta["acts"], "acts").id}, seed=p.seed,
                      evidence_level="correlational",
                      limitations=["normal-approximation p-values; latents are correlated so Holm is conservative",
                                   "no nuisance baselines here: check a promising latent with train_probe-style baselines"])
