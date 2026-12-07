"""Behavior metrics: one number per item, computed with optional interventions active.

A metric spec is a dict:
- {"type": "logit_diff", "pos": ["done"], "neg": ["continue"], "position": "last"}
- {"type": "token_logprob", "tokens": ["done"], "position": "last"}     log of the summed probability of the tokens
- {"type": "target_logprob", "field": "target"}                         teacher-forced log p(continuation)
- {"type": "generate_match", "regex": "done", "max_new_tokens": 8}       greedy generation, 1 if regex matches
Any metric takes "sign_by_label": true: the score of a label-0 item is negated, so the score becomes the margin
toward each item's label (e.g. logit(true) - logit(false) on true statements, the reverse on false ones).
Interventions are given as `make_hooks(batch) -> list[(site, fn)]`; fn receives h [B, T, d] and the mask applies.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np
import torch

from .data import render
from .envelope import ToolError
from .hooks import Batch, Hooks, batched, encode, resolve_positions
from .models import LoadedModel

METRIC_TYPES = ("logit_diff", "token_logprob", "target_logprob", "generate_match")
MakeHooks = Callable[[Batch], list] | None


def _first_ids(lm: LoadedModel, words: list[str]) -> list[int]:
    ids = []
    for w in words:
        t = lm.tokenizer(w, add_special_tokens=False)["input_ids"]
        if not t:
            raise ToolError("invalid_params", f"{w!r} tokenizes to nothing")
        if len(t) > 1:
            pieces = [lm.tokenizer.decode([i]) for i in t]
            raise ToolError("invalid_params", f"{w!r} is {len(t)} tokens {pieces}; a next-token metric would silently "
                            "score only the first piece",
                            hint="give the exact single token (often with a leading space, e.g. ' done'), list every "
                                 "spelling the model can use, or use target_logprob / generate_match")
        ids.append(t[0])
    return ids


def validate_metric(metric: dict):
    if not isinstance(metric, dict) or metric.get("type") not in METRIC_TYPES:
        raise ToolError("invalid_params", f"metric must be a dict with type in {METRIC_TYPES}",
                        hint='e.g. {"type": "logit_diff", "pos": ["done"], "neg": ["continue"]}')
    t = metric["type"]
    if t == "logit_diff" and not (metric.get("pos") and metric.get("neg")):
        raise ToolError("invalid_params", "logit_diff needs non-empty 'pos' and 'neg' token lists")
    if t == "token_logprob" and not metric.get("tokens"):
        raise ToolError("invalid_params", "token_logprob needs 'tokens'")
    if t == "generate_match" and not metric.get("regex"):
        raise ToolError("invalid_params", "generate_match needs 'regex'")
    if not isinstance(metric.get("sign_by_label", False), bool):
        raise ToolError("invalid_params", "sign_by_label must be true or false")


def _label_signs(items: list[dict]) -> np.ndarray:
    bad = [it["id"] for it in items if it.get("label") not in (0, 1, True, False)]
    if bad:
        raise ToolError("precondition", f"sign_by_label needs a 0/1 'label' on every item ({len(bad)} without, "
                        f"first: {bad[0]})")
    return np.array([1.0 if int(it["label"]) == 1 else -1.0 for it in items])


def pooled_label_warning(items: list[dict], metric: dict) -> str | None:
    """A pooled metric on items of both labels can hide an intervention that moves the two labels apart or together."""
    labels = {it.get("label") for it in items}
    if metric.get("sign_by_label") or not labels >= {0, 1} or not labels <= {0, 1, True, False}:
        return None
    return ("the metric is averaged over items of label 0 and 1: removing or adding label information moves the two "
            "labels in opposite directions and the average can cancel; rerun with metric sign_by_label=true (score = "
            "margin toward each item's label) or on one label at a time")


def _run(lm: LoadedModel, batch: Batch, make_hooks: MakeHooks):
    with Hooks(lm) as H:
        if make_hooks:
            for site, fn in make_hooks(batch):
                H.intervene(site, fn)
        with torch.no_grad():
            out = lm.model(**batch.model_inputs(), use_cache=False)
        H.assert_fired()
    return out.logits.float().cpu()


def score(lm: LoadedModel, items: list[dict], metric: dict, make_hooks: MakeHooks = None, batch_size: int = 16,
          return_logits_at: str | None = None) -> dict:
    """Returns {"scores": np.ndarray[N], "samples": [str] (generate_match only), "logits": [N, V] (optional)}."""
    validate_metric(metric)
    t = metric["type"]
    scores, samples, logits_out = [], [], []
    if metric.get("sign_by_label"):
        signs = _label_signs(items)
        out = score(lm, items, {k: v for k, v in metric.items() if k != "sign_by_label"}, make_hooks, batch_size,
                    return_logits_at)
        out["scores"] = out["scores"] * signs
        return out
    if t == "generate_match":
        return _generate_match(lm, items, metric, make_hooks)
    for chunk in batched(items, batch_size):
        if t == "target_logprob":
            scores.extend(_target_logprob(lm, chunk, metric.get("field", "target"), make_hooks))
            continue
        batch = encode(lm, chunk)
        logits = _run(lm, batch, make_hooks)
        pos = resolve_positions(lm, batch, metric.get("position", "last"))
        rows = torch.stack([logits[k, p[0]] for k, p in enumerate(pos)])
        if return_logits_at:
            logits_out.append(rows)
        if t == "logit_diff":
            pi, ni = _first_ids(lm, metric["pos"]), _first_ids(lm, metric["neg"])
            s = rows[:, pi].mean(1) - rows[:, ni].mean(1)
        else:
            lp = torch.log_softmax(rows, -1)
            s = torch.logsumexp(lp[:, _first_ids(lm, metric["tokens"])], -1)
        scores.extend(s.tolist())
    out = {"scores": np.asarray(scores, float), "samples": samples}
    if return_logits_at:
        out["logits"] = torch.cat(logits_out) if logits_out else None
    return out


def _target_logprob(lm, chunk, field, make_hooks):
    tok = lm.tokenizer
    res = []
    for it in chunk:
        if field not in it:
            raise ToolError("precondition", f"item {it['id']} has no {field!r} field for target_logprob")
        prompt = encode(lm, [it])
        t_ids = tok(it[field], add_special_tokens=False)["input_ids"]
        if not t_ids:
            raise ToolError("invalid_params", f"empty target in item {it['id']}")
        b = prompt.extend(t_ids)
        logits = _run(lm, b, make_hooks)
        lp = torch.log_softmax(logits[0], -1)
        P = prompt.lengths[0]
        res.append(float(sum(lp[P - 1 + j, t_ids[j]] for j in range(len(t_ids)))))
    return res


def _generate_match(lm, items, metric, make_hooks):
    tok = lm.tokenizer
    rx = re.compile(metric["regex"])
    n_new = int(metric.get("max_new_tokens", 16))
    eos = tok.eos_token_id
    scores, samples = [], []
    for it in items:
        prompt = encode(lm, [it])
        gen = []
        for _ in range(n_new):
            b = prompt.extend(gen)
            logits = _run(lm, b, make_hooks)
            nxt = int(logits[0, -1].argmax())
            gen.append(nxt)
            if eos is not None and nxt == eos:
                break
        text = tok.decode(gen, skip_special_tokens=True)
        samples.append(text)
        scores.append(1.0 if rx.search(text) else 0.0)
    return {"scores": np.asarray(scores, float), "samples": samples}


def next_token_kl(base_logits: torch.Tensor, new_logits: torch.Tensor) -> np.ndarray:
    """KL(base || new) per row, in nats. Side-effect measure for steering and ablation."""
    lp, lq = torch.log_softmax(base_logits.float(), -1), torch.log_softmax(new_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).cpu().numpy()
