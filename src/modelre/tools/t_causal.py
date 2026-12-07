"""Tools: interventions that test causal claims (steering, directional ablation, unit ablation, patching)."""
from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from pydantic import Field

from .. import stats
from ..envelope import Control, NextStep, ToolError, ToolOutput, Verdict
from ..hooks import Hooks, add_vector, batched, encode, forward, position_mask, project_out, resolve_positions
from ..metrics import next_token_kl, pooled_label_warning, score
from ..models import normalize_site
from ..registry import tool
from ..workspace import Workspace
from .common import Seeded, get_direction, get_items, get_model, random_unit_dirs, unit

METRIC_DOC = ('Behavior metric, e.g. {"type": "logit_diff", "pos": ["done"], "neg": ["continue"]}, '
              '{"type": "token_logprob", "tokens": ["done"]}, {"type": "target_logprob", "field": "target"}, '
              '{"type": "generate_match", "regex": "done", "max_new_tokens": 8}. Prefer generated behavior over '
              'log-probs when the claim is about what the model does. Add "sign_by_label": true to score the margin '
              'toward each item\'s 0/1 label (needed when an intervention can move the two labels in opposite directions).')


def _mask_for(lm, batch, positions):
    if positions == "all":
        return batch.attention_mask.bool()
    return position_mask(batch, resolve_positions(lm, batch, positions))


def _site_norm(lm, items, site, positions, batch_size=16) -> float:
    vals = []
    for chunk in batched(items, batch_size):
        b = encode(lm, chunk)
        with Hooks(lm) as H:
            H.capture(site)
            forward(lm, b)
        m = _mask_for(lm, b, positions).cpu()
        vals.append(H.store[site].norm(dim=-1)[m])
    return float(torch.cat(vals).mean())


def _last_logits(lm, items, make_hooks, batch_size=16):
    rows = []
    for chunk in batched(items, batch_size):
        b = encode(lm, chunk)
        with Hooks(lm) as H:
            if make_hooks:
                for s, fn in make_hooks(b):
                    H.intervene(s, fn)
            lg = forward(lm, b).float()
        rows.append(torch.stack([lg[k, L - 1] for k, L in enumerate(b.lengths)]))
    return torch.cat(rows)


def _cluster_guard(label: str, groups, controls: list, reasons: list) -> str:
    """A claim on fewer than stats.MIN_CLUSTERS independent groups cannot be 'supported': CIs are not trustworthy."""
    n = len(set(np.asarray(groups).tolist()))
    ok = n >= stats.MIN_CLUSTERS
    controls.append(Control("enough_clusters", n, ok, stats.MIN_CLUSTERS, "independent groups (items, episodes) in the dataset"))
    if not ok and label in ("supported", "gain"):
        reasons.append(f"only {n} independent groups (< {stats.MIN_CLUSTERS}): bootstrap CIs are unreliable")
        return "inconclusive"
    return label


def _random_guard(label: str, n_random: int, controls: list, reasons: list) -> str:
    ok = n_random >= stats.MIN_RANDOM
    controls.append(Control("enough_random_controls", n_random, ok, stats.MIN_RANDOM,
                            "random controls needed to estimate the null band"))
    if not ok:
        reasons.append(f"only {n_random} random controls (< {stats.MIN_RANDOM}): the null band is not estimated")
        return "inconclusive" if label == "supported" else label
    return label


def steer_decision(rows: list[dict], mono: float | None, kl_ceiling: float, n_random: int) -> tuple[str, list, dict]:
    """Verdict, reasons and best dose from the per-dose rows of `steer` (pure, so the rule is testable)."""
    reasons: list[str] = []
    ok = [r for r in rows if r["beats_random"] and r["ci_excludes_0"] and r["coherent"]]
    monotone = mono is not None and not np.isnan(mono) and abs(mono) >= 0.8
    best = max(rows, key=lambda r: abs(r["effect"]))
    if ok and monotone:
        best = max(ok, key=lambda r: abs(r["effect"]))
        reasons.append(f"at dose {best['dose']} effect {best['effect']:+.3f} [{best['lo']:+.3f}, {best['hi']:+.3f}] is "
                       f"outside the random band [{best['random_min']:+.3f}, {best['random_max']:+.3f}] with KL "
                       f"{best['kl']:.3f}; dose-effect Spearman {mono:+.2f}")
        return "supported", reasons, best
    beating = [r for r in rows if r["beats_random"] and r["ci_excludes_0"]]
    if len(beating) >= 2:
        coherent_beating = [r["dose"] for r in beating if r["coherent"]]
        if not coherent_beating:
            reasons.append(f"doses {[r['dose'] for r in beating]} beat the random band but all break the model "
                           f"(KL > {kl_ceiling})")
        else:
            reasons.append(f"coherent doses {coherent_beating} beat the random band, but the dose response is not "
                           f"monotone over the doses scanned (Spearman {mono:+.2f} < 0.8)")
            larger = [r for r in rows if abs(r["dose"]) > abs(best["dose"]) and np.sign(r["dose"]) == np.sign(best["dose"])]
            if larger:
                reasons.append(f"the effect peaks at dose {best['dose']} and falls at larger doses; a new sweep inside the "
                               "monotone range is a separate test: declare it with preregister before running it")
        label = "inconclusive"
    elif n_random < stats.MIN_RANDOM and any(r["ci_excludes_0"] and r["coherent"] for r in rows):
        reasons.append("effects with CIs excluding 0, but too few random controls to compare them with")
        label = "inconclusive"
    else:
        reasons.append("no dose moves the metric beyond the random-direction band with a CI excluding 0")
        label = "not_supported"
    near = [r["dose"] for r in rows if r["coherent"] and r["ci_excludes_0"] and not r["beats_random"]
            and (r["lo"] > r["random_max"] or r["hi"] < r["random_min"])]
    if near and n_random < 20:
        reasons.append(f"doses {near} lie outside every random draw but not beyond the t bound with n_random="
                       f"{n_random}; more random directions (20+) give a tighter bound")
    return label, reasons, best


class Steer(Seeded):
    model: str = Field(..., description="Model handle.")
    dataset: str = Field(..., description="Contexts on which behavior is measured.")
    split: str | None = Field(None, description="Use only this split (e.g. 'test' for the final check).")
    direction: str = Field(..., description="Direction handle to add.")
    site: str = Field(..., description="Where to add it, e.g. 'L12.resid_post'.")
    doses: list[float] = Field([-1.0, -0.5, -0.25, 0.25, 0.5, 1.0],
                               description="Multiples of the mean residual norm at the site (0.5 = add a vector half as long as the typical activation). Include both signs and go far enough to break the model.")
    positions: str | int = Field("all", description="'all' real tokens, 'last', or a position spec.")
    metric: dict = Field(..., description=METRIC_DOC)
    n_random: int = Field(8, ge=0, le=200, description="Random unit directions steered at the same doses (the null band).")
    kl_ceiling: float = Field(1.0, description="Mean next-token KL (nats) above which a dose is flagged as breaking the model.")
    protected_dataset: str | None = Field(None, description="Items whose behavior must NOT change (e.g. true 'done'); gives selectivity at the best dose.")
    neutral_dataset: str | None = Field(None, description="Ordinary contexts on which next-token KL measures whether a dose breaks the model (default: the target items, where a genuine effect also raises KL).")


@tool("steer", "causal", Steer, claims=True)
def steer(ws: Workspace, p: Steer) -> ToolOutput:
    """Add a direction at a site with a sweep of doses and measure behavior against random directions at equal norm.

    Use when: testing whether a direction CAUSES a behavior change. Dose is in units of the site's mean activation
    norm, so numbers are comparable across layers and models. Every dose is also run with `n_random` random unit
    directions: the claim must beat that band, not zero, because random directions can move behavior too (on Holo a
    norm-matched random direction raised false 'done' by 15.8 points). Next-token KL vs the unsteered model flags
    doses that break the model.
    Returns: per dose, effect with cluster CI, random band (min/max/mean), KL; monotonicity; optional selectivity on a
    protected set; verdict.
    Limitations: one site per call; effects at doses above the KL ceiling are reported but not counted as support.
    """
    lm = get_model(ws, p.model)
    items = get_items(ws, p.dataset, p.split)
    site = normalize_site(lm, p.site)
    d = unit(get_direction(ws, p.direction))
    if d.numel() != lm.arch.d_model:
        raise ToolError("incompatible", f"direction dim {d.numel()} != d_model {lm.arch.d_model}")
    groups = [it["group"] for it in items]
    norm = _site_norm(lm, items, site, p.positions)
    base = score(lm, items, p.metric)["scores"]
    kl_items = get_items(ws, p.neutral_dataset) if p.neutral_dataset else items
    kl_base = _last_logits(lm, kl_items, None)

    def hooks_for(vec, alpha):
        return lambda b: [(site, add_vector(vec, _mask_for(lm, b, p.positions), alpha * norm))]

    R = random_unit_dirs(lm.arch.d_model, p.n_random, p.seed)
    rows = []
    for a in p.doses:
        new = score(lm, items, p.metric, hooks_for(d, a))
        eff = stats.paired_diff(base, new["scores"], groups, seed=p.seed)
        kl = float(next_token_kl(kl_base, _last_logits(lm, kl_items, hooks_for(d, a))).mean())
        rnd = []
        for r in R:
            rs = score(lm, items, p.metric, hooks_for(r, a))["scores"]
            rnd.append(float((rs - base).mean()))
        rnd = np.asarray(rnd) if rnd else np.zeros(1)
        bt = stats.band_test(eff, rnd if p.n_random else [], n_tests=len(p.doses))
        rows.append({"dose": a, "effect": eff["mean"], "lo": eff["lo"], "hi": eff["hi"], "kl": kl,
                     "random_min": float(rnd.min()), "random_max": float(rnd.max()), "random_mean": float(rnd.mean()),
                     "z_vs_random": bt["z"], "z_threshold": bt["threshold"], "beats_random": bt["beats"],
                     "ci_excludes_0": bool(eff["lo"] > 0 or eff["hi"] < 0), "coherent": kl <= p.kl_ceiling,
                     "samples": new["samples"][:3]})
    mono = stats.spearman([r["dose"] for r in rows], [r["effect"] for r in rows])
    label, reasons, best = steer_decision(rows, mono, p.kl_ceiling, p.n_random)
    rand_shift = max(abs(r["random_mean"]) for r in rows)
    if rand_shift > 0 and rows:
        reasons.append(f"random directions alone shift the metric by up to {rand_shift:+.3f} on average")
    res = {"site": site, "norm_unit": norm, "baseline_mean": float(base.mean()), "doses": rows,
           "dose_effect_spearman": mono, "best_dose": best["dose"], "n_items": len(items)}
    controls = [Control("dose_response_monotone", mono, bool(mono is not None and abs(mono) >= 0.8), 0.8),
                Control("kl_at_best_dose", best["kl"], best["kl"] <= p.kl_ceiling, p.kl_ceiling)]
    inputs = {"model": ws.get(p.model, "model").id, "dataset": ws.get(p.dataset, "dataset").id,
              "direction": ws.get(p.direction, "direction").id}
    if p.protected_dataset:
        prot = get_items(ws, p.protected_dataset, p.split)
        pb = score(lm, prot, p.metric)["scores"]
        pn = score(lm, prot, p.metric, hooks_for(d, best["dose"]))["scores"]
        d_t = score(lm, items, p.metric, hooks_for(d, best["dose"]))["scores"] - base
        d_p = pn - pb
        sel = stats.selectivity(d_t, d_p, np.asarray(groups), np.asarray([it["group"] for it in prot]), seed=p.seed)
        res["selectivity"] = sel
        selective = sel["selective"]
        controls.append(Control("selectivity_vs_protected", sel["oriented_diff"], selective, 0.0,
                                "target moves more than the protected set in the target's direction (CI lo > 0)"))
        inputs["protected"] = ws.get(p.protected_dataset, "dataset").id
        if label == "supported" and not selective:
            label = "inconclusive"
            reasons.append(f"not selective: protected items move by {d_p.mean():+.3f} vs target {d_t.mean():+.3f}")
    if not p.protected_dataset:
        controls.append(Control("protected_set_given", False, False, True,
                                "no protected set: selectivity untested; report this verdict as 'causes X', never as 'fixes X'"))
    lim = ["one site; the same direction may act differently elsewhere",
           "log-prob metrics can move while generated behavior does not: confirm with generate_match"]
    if not p.protected_dataset:
        lim.append("no protected set: selectivity untested (a lever that moves the target behavior may move behavior "
                   "you wanted to keep, e.g. lowering false 'done' and true 'done' together)")
    if not p.neutral_dataset:
        lim.append("KL measured on the target items: a large genuine effect also raises it; give neutral_dataset")
    if (w := pooled_label_warning(items, p.metric)):
        lim.append(w)
    label = _random_guard(label, p.n_random, controls, reasons)
    label = _cluster_guard(label, groups, controls, reasons)
    return ToolOutput(result=res, verdict=Verdict(label, "supported iff (on >= 10 independent groups) some coherent dose (KL <= ceiling) has an effect whose CI "
                                                 "excludes 0, lies outside the band of >= 5 random directions and beyond its t "
                                                 "prediction bound (Bonferroni over doses), the dose response is "
                                                 "monotone (|Spearman| >= 0.8), and, when a protected set is given, the "
                                                 "selectivity CI excludes 0", reasons),
                      controls=controls, limitations=lim, inputs=inputs, seed=p.seed,
                      evidence_level="held_out_interventional" if p.split == "test" else "interventional",
                      untrusted_fields=["doses[].samples"],
                      next_steps=[NextStep("ablate_direction", "necessity: does removing the direction remove the behavior?"),
                                  NextStep("preregister", "fix the dose and decision rule before the test split")])


class AblateDirection(Seeded):
    model: str = Field(...)
    dataset: str = Field(...)
    split: str | None = Field(None)
    directions: list[str] = Field(..., min_length=1, description="Direction handles to project out together.")
    sites: list[str] | Literal["all_layers"] = Field("all_layers", description="Sites to project at; 'all_layers' = embed and every L{i}.resid_post (removes the direction from the whole residual stream).")
    metric: dict = Field(..., description=METRIC_DOC)
    n_random: int = Field(20, ge=0, le=200, description="Random direction sets of the same size projected out the same way (>= 5 for any verdict; 20+ recommended, random ablation effects are heavy-tailed).")
    protected_dataset: str | None = Field(None, description="Items whose behavior must not change.")
    neutral_dataset: str | None = Field(None, description="Ordinary contexts where the ablation must not break the model "
                                                          "(next-token KL <= kl_ceiling). Required for a 'supported' verdict.")
    kl_ceiling: float = Field(1.0, description="Mean next-token KL (nats) on neutral_dataset above which the ablation counts as breaking the model.")


@tool("ablate_direction", "causal", AblateDirection, claims=True)
def ablate_direction(ws: Workspace, p: AblateDirection) -> ToolOutput:
    """Project directions out of the residual stream and measure behavior: is the direction NECESSARY?

    Use when: a probe or steering result suggests a direction matters. Compares the effect with projecting out random
    directions of the same count at the same sites, reports the KL side effect, and selectivity on a protected set.
    A direction can be perfectly decodable and still unnecessary: on a 0.8B model, erasing a loop direction (AUROC
    0.89) from every writer removed the marker but left loop actions as likely as before.
    """
    lm = get_model(ws, p.model)
    items = get_items(ws, p.dataset, p.split)
    groups = np.asarray([it["group"] for it in items])
    D = torch.stack([unit(get_direction(ws, h)) for h in p.directions])
    sites = (["embed"] + [f"L{i}.resid_post" for i in range(len(lm.arch.layers))]) if p.sites == "all_layers" else \
        [normalize_site(lm, s) for s in p.sites]

    def hooks_for(Dm):
        return lambda b: [(s, project_out(Dm, b.attention_mask.bool())) for s in sites]

    base = score(lm, items, p.metric)["scores"]
    new = score(lm, items, p.metric, hooks_for(D))
    eff = stats.paired_diff(base, new["scores"], groups, seed=p.seed)
    kl_items = get_items(ws, p.neutral_dataset) if p.neutral_dataset else items
    kl = float(next_token_kl(_last_logits(lm, kl_items, None), _last_logits(lm, kl_items, hooks_for(D))).mean())
    rnd = []
    for k in range(p.n_random):
        Rk = random_unit_dirs(lm.arch.d_model, D.shape[0], p.seed + 101 * (k + 1))
        rnd.append(float((score(lm, items, p.metric, hooks_for(Rk))["scores"] - base).mean()))
    rnd = np.asarray(rnd) if rnd else np.zeros(1)
    bt = stats.band_test(eff, rnd if p.n_random else [])
    beats = bt["beats"]
    ci0 = bool(eff["lo"] > 0 or eff["hi"] < 0)
    label = "supported" if (beats and ci0) else ("inconclusive" if ci0 and not bt["enough_random"] else "not_supported")
    reasons = [f"ablation effect {eff['mean']:+.3f} [{eff['lo']:+.3f}, {eff['hi']:+.3f}], random band "
               f"[{rnd.min():+.3f}, {rnd.max():+.3f}], z {bt['z']:+.2f} vs bound {bt['threshold']:.2f}, "
               f"KL {kl:.3f} on {'neutral' if p.neutral_dataset else 'target'} items"]
    res = {"effect": eff, "random_effects": rnd.tolist(), "kl": kl, "sites": sites, "n_items": len(items),
           "baseline_mean": float(base.mean()), "samples": new["samples"][:3]}
    coherent = p.neutral_dataset is not None and kl <= p.kl_ceiling
    controls = [Control("beats_random_ablation", eff["mean"], beats, [float(rnd.min()), float(rnd.max())]),
                Control("ci_excludes_0", [eff["lo"], eff["hi"]], ci0),
                Control("coherent_on_neutral", kl if p.neutral_dataset else None, coherent, p.kl_ceiling,
                        "the ablation must not break the model on ordinary contexts (needs neutral_dataset)")]
    if label == "supported" and not coherent:
        label = "inconclusive"
        reasons.append("no neutral_dataset: cannot tell a necessary direction from an ablation that breaks the model"
                       if p.neutral_dataset is None else f"ablation breaks the model on neutral items (KL {kl:.3f} > {p.kl_ceiling})")
    inputs = {"model": ws.get(p.model, "model").id, "dataset": ws.get(p.dataset, "dataset").id}
    if p.neutral_dataset:
        inputs["neutral"] = ws.get(p.neutral_dataset, "dataset").id
    if p.protected_dataset:
        prot = get_items(ws, p.protected_dataset, p.split)
        pb = score(lm, prot, p.metric)["scores"]
        pn = score(lm, prot, p.metric, hooks_for(D))["scores"]
        sel = stats.selectivity(new["scores"] - base, pn - pb, groups, np.asarray([it["group"] for it in prot]), seed=p.seed)
        res["selectivity"] = sel
        selective = sel["selective"]
        controls.append(Control("selectivity_vs_protected", sel["oriented_diff"], selective, 0.0))
        inputs["protected"] = ws.get(p.protected_dataset, "dataset").id
        if label == "supported" and not selective:
            label = "inconclusive"
            reasons.append("not selective against the protected set")
    label = _random_guard(label, p.n_random, controls, reasons)
    label = _cluster_guard(label, groups, controls, reasons)
    if not p.protected_dataset:
        controls.append(Control("protected_set_given", False, False, True, "no protected set: selectivity untested"))
    pooled = [w] if (w := pooled_label_warning(items, p.metric)) else []
    if pooled and label != "supported":
        reasons.append("pooled over labels: " + pooled[0].split(": ", 1)[1])
    return ToolOutput(result=res, verdict=Verdict(label, "supported iff (on >= 10 independent groups) the effect CI excludes 0 and lies outside the band of "
                                                 "random-direction ablations (>= 5) and beyond its t prediction bound, the model stays "
                                                 "coherent on neutral_dataset (KL <= ceiling), and it is selective when a "
                                                 "protected set is given",
                                                 reasons),
                      controls=controls, inputs=inputs, seed=p.seed, untrusted_fields=["samples"],
                      evidence_level="held_out_interventional" if p.split == "test" else "interventional",
                      limitations=["projection at the listed sites only; components writing the direction after the last "
                                   "listed site are not removed",
                                   "random directions in high dimension barely overlap the data: the band is a floor, "
                                   "add a protected set for a meaningful specificity test"] + pooled)


class AblateUnits(Seeded):
    model: str = Field(...)
    dataset: str = Field(...)
    split: str | None = Field(None)
    layer: int = Field(..., description="Layer whose MLP neurons (mlp_hidden) are ablated.")
    units: list[int] = Field(..., min_length=1, description="Neuron indices.")
    mode: Literal["zero", "mean"] = Field("mean", description="Replace by 0, or by the unit's mean over the dataset (less off-distribution).")
    metric: dict = Field(..., description=METRIC_DOC)
    n_random: int = Field(20, ge=0, le=200, description="Random unit sets of the same size (>= 5 for any verdict).")


@tool("ablate_units", "causal", AblateUnits, claims=True)
def ablate_units(ws: Workspace, p: AblateUnits) -> ToolOutput:
    """Ablate MLP neurons (zero or mean) and compare with ablating random neuron sets of the same size.

    Use when: top_activating or unit_logit_attribution points at specific neurons. Mean ablation is the default
    because zeroing pushes activations off-distribution and overstates effects.
    """
    lm = get_model(ws, p.model)
    li = lm.arch.layers[p.layer]
    if not li.down_path:
        raise ToolError("incompatible", f"layer {p.layer} has no dense MLP down projection (MoE?)")
    site = f"L{p.layer}.mlp_hidden"
    items = get_items(ws, p.dataset, p.split)
    groups = np.asarray([it["group"] for it in items])
    width = lm.module(li.down_path).weight.shape[1] if type(lm.module(li.down_path)).__name__ != "Conv1D" else lm.module(li.down_path).weight.shape[0]
    if max(p.units) >= width:
        raise ToolError("invalid_params", f"unit index >= MLP width {width}")
    means = torch.zeros(width)
    if p.mode == "mean":
        acc, n = torch.zeros(width), 0
        for chunk in batched(items, 16):
            b = encode(lm, chunk)
            with Hooks(lm) as H:
                H.capture(site)
                forward(lm, b)
            m = b.attention_mask.bool().cpu()
            acc += H.store[site][m].sum(0)
            n += int(m.sum())
        means = acc / max(n, 1)

    def hooks_for(units):
        idx = torch.tensor(units)

        def fn(h):
            h = h.clone()
            h[..., idx] = means[idx].to(h.dtype).to(h.device)
            return h
        return lambda b: [(site, fn)]

    base = score(lm, items, p.metric)["scores"]
    new = score(lm, items, p.metric, hooks_for(p.units))["scores"]
    eff = stats.paired_diff(base, new, groups, seed=p.seed)
    g = np.random.default_rng(p.seed)
    rnd = []
    pool = [u for u in range(width) if u not in set(p.units)]
    for _ in range(p.n_random):
        rs = g.choice(pool, size=len(p.units), replace=False).tolist()
        rnd.append(float((score(lm, items, p.metric, hooks_for(rs))["scores"] - base).mean()))
    rnd = np.asarray(rnd) if rnd else np.zeros(1)
    beats = stats.band_test(eff, rnd if p.n_random else [])["beats"]
    ci0 = bool(eff["lo"] > 0 or eff["hi"] < 0)
    label = "supported" if beats and ci0 else "not_supported"
    ctrls = [Control("beats_random_units", eff["mean"], beats, [float(rnd.min()), float(rnd.max())]),
             Control("ci_excludes_0", [eff["lo"], eff["hi"]], ci0)]
    reasons = [f"effect {eff['mean']:+.3f} [{eff['lo']:+.3f}, {eff['hi']:+.3f}] vs random [{rnd.min():+.3f}, {rnd.max():+.3f}]"]
    label = _random_guard(label, p.n_random, ctrls, reasons)
    label = _cluster_guard(label, groups, ctrls, reasons)
    return ToolOutput(result={"effect": eff, "random_effects": rnd.tolist(), "site": site, "mode": p.mode, "n_items": len(items)},
                      verdict=Verdict(label, "supported iff the effect CI excludes 0, lies outside the random-unit band and "
                                             "beyond its t prediction bound (>= 5 random sets), on >= 10 independent groups", reasons),
                      controls=ctrls,
                      inputs={"model": ws.get(p.model, "model").id, "dataset": ws.get(p.dataset, "dataset").id},
                      seed=p.seed, evidence_level="interventional",
                      limitations=["neurons are often polysemantic; an effect does not mean the neuron encodes one concept"])


class Patch(Seeded):
    model: str = Field(...)
    clean_dataset: str = Field(..., description="Contexts with the behavior (source of activations).")
    corrupt_dataset: str = Field(..., description="Paired contexts without it (same order, same count). The patch is applied to these runs.")
    sites: list[str] = Field(..., description="Sites to patch one at a time, or ['all_resid_post'].")
    position: str | int = Field("last", description="Position patched in both runs (must exist in both).")
    metric: dict = Field(..., description=METRIC_DOC)


@tool("patch_activations", "causal", Patch)
def patch_activations(ws: Workspace, p: Patch) -> ToolOutput:
    """Activation patching: copy one site's activation from clean runs into corrupt runs, site by site.

    Use when: localizing where the information that changes behavior flows. Reports, per site, the fraction of the
    clean-vs-corrupt metric gap restored. Controls: self-patching (corrupt into corrupt) must restore exactly 0, and a
    mismatched patch (clean activation from a different item) shows how much is item-specific.
    Limitations: patching a full residual site restores everything upstream; small 'restoration' at a mixer site does
    not prove the mixer is unused (redundant paths). Patching subspaces can create illusions (dormant directions).
    """
    lm = get_model(ws, p.model)
    clean, corrupt = get_items(ws, p.clean_dataset), get_items(ws, p.corrupt_dataset)
    if len(clean) != len(corrupt):
        raise ToolError("incompatible", f"clean has {len(clean)} items, corrupt {len(corrupt)}; they must be paired")
    sites = [f"L{i}.resid_post" for i in range(len(lm.arch.layers))] if p.sites == ["all_resid_post"] else \
        [normalize_site(lm, s) for s in p.sites]
    groups = np.asarray([it["group"] for it in corrupt])
    s_clean = score(lm, clean, p.metric)["scores"]
    s_corr = score(lm, corrupt, p.metric)["scores"]
    gap = s_clean - s_corr
    # cache clean activations at the position
    bc = encode(lm, clean)
    with Hooks(lm) as H:
        for s in sites:
            H.capture(s)
        forward(lm, bc)
    pc = resolve_positions(lm, bc, p.position)
    cache = {s: torch.stack([H.store[s][k, q[0]] for k, q in enumerate(pc)]) for s in sites}
    perm = np.roll(np.arange(len(clean)), 1)

    def hooks_for(site, src):
        def mk(b):
            pos = resolve_positions(lm, b, p.position)

            def fn(h):
                h = h.clone()
                for k, q in enumerate(pos):
                    h[k, q[0]] = src[k].to(h.device, h.dtype)
                return h
            return [(site, fn)]
        return mk

    rows = []
    for s in sites:
        new = score(lm, corrupt, p.metric, hooks_for(s, cache[s]), batch_size=len(corrupt))["scores"]
        mism = score(lm, corrupt, p.metric, hooks_for(s, cache[s][perm]), batch_size=len(corrupt))["scores"]
        restored = (new - s_corr).mean() / (gap.mean() if abs(gap.mean()) > 1e-9 else np.nan)
        ci = stats.paired_diff(s_corr, new, groups, seed=p.seed)
        rows.append({"site": s, "restored_fraction": float(restored), "delta": ci["mean"], "lo": ci["lo"], "hi": ci["hi"],
                     "mismatched_restored_fraction": float((mism - s_corr).mean() / (gap.mean() if abs(gap.mean()) > 1e-9 else np.nan))})
    # self-patch sanity: corrupt into corrupt at the first site
    bx = encode(lm, corrupt)
    with Hooks(lm) as H2:
        H2.capture(sites[0])
        forward(lm, bx)
    px = resolve_positions(lm, bx, p.position)
    selfsrc = torch.stack([H2.store[sites[0]][k, q[0]] for k, q in enumerate(px)])
    selfp = score(lm, corrupt, p.metric, hooks_for(sites[0], selfsrc), batch_size=len(corrupt))["scores"]
    self_err = float(np.abs(selfp - s_corr).max())
    return ToolOutput(result={"gap_mean": float(gap.mean()), "sites": rows, "n_pairs": len(clean),
                              "top_sites": [r["site"] for r in sorted(rows, key=lambda r: -abs(r["restored_fraction"]))[:5]]},
                      controls=[Control("self_patch_is_identity", self_err, self_err < 1e-3, 1e-3,
                                        "patching corrupt activations into corrupt runs must change nothing"),
                                Control("clean_corrupt_gap", float(gap.mean()), abs(float(gap.mean())) > 1e-6, 0.0,
                                        "without a gap there is nothing to restore")],
                      inputs={"model": ws.get(p.model, "model").id, "clean": ws.get(p.clean_dataset, "dataset").id,
                              "corrupt": ws.get(p.corrupt_dataset, "dataset").id},
                      seed=p.seed, evidence_level="interventional",
                      limitations=["one position, one site at a time: distributed or redundant mechanisms look weak",
                                   "on linear-attention (DeltaNet) layers, the state carries information from earlier "
                                   "positions that a single-position patch does not replace"])


class AttributionPatch(Seeded):
    model: str = Field(...)
    clean_dataset: str = Field(...)
    corrupt_dataset: str = Field(...)
    sites: list[str] = Field(["all_resid_post"])
    position: str | int = Field("last")
    metric: dict = Field(..., description="Must be differentiable: logit_diff or token_logprob.")
    verify_top_k: int = Field(3, ge=0, le=50, description="Re-run exact patching on the top-k sites and report agreement.")


@tool("attribution_patching", "causal", AttributionPatch)
def attribution_patching(ws: Workspace, p: AttributionPatch) -> ToolOutput:
    """Fast first-order estimate of activation patching for many sites at once (attribution patching, AtP).

    Use when: there are too many sites for exact patching. Estimate = (clean - corrupt) . d metric / d activation at
    the corrupt run. The estimate is linear and fails where the metric saturates or attention flips, so the top-k
    sites are re-run with exact patching and both are reported.
    """
    if p.metric.get("type") not in ("logit_diff", "token_logprob"):
        raise ToolError("invalid_params", "attribution_patching needs a differentiable metric (logit_diff or token_logprob)")
    lm = get_model(ws, p.model)
    clean, corrupt = get_items(ws, p.clean_dataset), get_items(ws, p.corrupt_dataset)
    if len(clean) != len(corrupt):
        raise ToolError("incompatible", "clean and corrupt must be paired (same count)")
    sites = [f"L{i}.resid_post" for i in range(len(lm.arch.layers))] if p.sites == ["all_resid_post"] else \
        [normalize_site(lm, s) for s in p.sites]
    bc, bx = encode(lm, clean), encode(lm, corrupt)
    with Hooks(lm) as H:
        for s in sites:
            H.capture(s)
        forward(lm, bc)
    pc, px = resolve_positions(lm, bc, p.position), resolve_positions(lm, bx, p.position)
    clean_act = {s: torch.stack([H.store[s][k, q[0]] for k, q in enumerate(pc)]).float() for s in sites}
    from ..metrics import _first_ids
    with Hooks(lm) as G:
        for s in sites:
            G.capture(s, detach=False)
        for prm in lm.model.parameters():
            prm.requires_grad_(False)
        out = lm.model(**bx.model_inputs(), use_cache=False)
        rows = torch.stack([out.logits[k, q[0]] for k, q in enumerate(px)]).float()
        if p.metric["type"] == "logit_diff":
            m = rows[:, _first_ids(lm, p.metric["pos"])].mean(1) - rows[:, _first_ids(lm, p.metric["neg"])].mean(1)
        else:
            m = torch.logsumexp(torch.log_softmax(rows, -1)[:, _first_ids(lm, p.metric["tokens"])], -1)
        acts = [G.store[s] for s in sites]
        for a in acts:
            a.retain_grad()
        m.sum().backward()
    est = []
    for s, a in zip(sites, acts):
        grad = torch.stack([a.grad[k, q[0]] for k, q in enumerate(px)]).float()
        cor = torch.stack([a[k, q[0]] for k, q in enumerate(px)]).detach().float()
        est.append({"site": s, "estimate": float(((clean_act[s] - cor) * grad).sum(-1).mean())})
    order = sorted(est, key=lambda r: -abs(r["estimate"]))
    verified = []
    if p.verify_top_k:
        from .. import registry
        top = [r["site"] for r in order[: p.verify_top_k]]
        env = registry.call(ws, "patch_activations", {"model": p.model, "clean_dataset": p.clean_dataset,
                                                      "corrupt_dataset": p.corrupt_dataset, "sites": top,
                                                      "position": p.position, "metric": p.metric, "seed": p.seed})
        if env["ok"]:
            exact = {r["site"]: r["delta"] for r in env["result"]["sites"]}
            for r in order[: p.verify_top_k]:
                verified.append({"site": r["site"], "estimate": r["estimate"], "exact": exact.get(r["site"])})
    sign_agree = [np.sign(v["estimate"]) == np.sign(v["exact"]) for v in verified if v["exact"] is not None]
    return ToolOutput(result={"estimates": order, "verified": verified},
                      controls=[Control("top_k_sign_agreement_with_exact", float(np.mean(sign_agree)) if sign_agree else None,
                                        bool(sign_agree) and all(sign_agree), 1.0)],
                      inputs={"model": ws.get(p.model, "model").id, "clean": ws.get(p.clean_dataset, "dataset").id,
                              "corrupt": ws.get(p.corrupt_dataset, "dataset").id},
                      seed=p.seed, evidence_level="interventional",
                      limitations=["first-order approximation: trust only sites confirmed by exact patching"])
