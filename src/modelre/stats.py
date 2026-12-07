"""Statistics used by every tool that makes a claim. Pure numpy, seeded, cluster-aware.

Rules encoded here (see docs/LESSONS.md):
- a gain is claimed only when the lower bound of the paired 95% CI is > 0;
- resampling is by cluster (episode, task, source document) when clusters are given, never by row;
- AUC comes with a CI and is compared with baselines, never alone.
"""
from __future__ import annotations

from math import comb

import numpy as np


MIN_CLUSTERS = 10   # below this, no claim tool may return 'supported' or 'gain'
MIN_RANDOM = 5      # below this many random controls, a band cannot be estimated
HEAVY_TAIL_MARGIN = 2.0  # effect must exceed 2x the largest random deviation (see band_test)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _cluster_index(groups) -> list[np.ndarray]:
    groups = np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    return [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]


def bootstrap_mean(x, groups=None, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = _rng(seed)
    if groups is None:
        idx = rng.integers(0, x.size, size=(n_boot, x.size))
        boots = x[idx].mean(axis=1)
        n_clusters = x.size
    else:
        cl = _cluster_index(groups)
        sums = np.array([x[c].sum() for c in cl])
        cnts = np.array([c.size for c in cl])
        pick = rng.integers(0, len(cl), size=(n_boot, len(cl)))
        boots = sums[pick].sum(axis=1) / np.maximum(cnts[pick].sum(axis=1), 1)
        n_clusters = len(cl)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "n": int(x.size), "n_clusters": int(n_clusters)}


def paired_diff(a, b, groups=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """b - a per item, bootstrap CI (cluster-aware). Returns the 'gain' verdict rule input."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("paired arrays differ in shape")
    d = b - a
    r = bootstrap_mean(d, groups, n_boot=n_boot, seed=seed)
    r["mean_a"], r["mean_b"] = float(a.mean()), float(b.mean())
    return r


def mcnemar_exact(a, b) -> dict:
    """Exact two-sided McNemar on paired binary outcomes. b_only = items where only b is 1."""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    a_only = int((a & ~b).sum())
    b_only = int((~a & b).sum())
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": a_only, "b_only": b_only, "p_value": float(p)}


def auc(scores, labels) -> float:
    """ROC AUC via Mann-Whitney, ties counted half. labels in {0,1}."""
    s = np.asarray(scores, float)
    y = np.asarray(labels).astype(int)
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty_like(order, dtype=float)
    # average ranks for ties
    i = 0
    r = np.arange(1, allv.size + 1, dtype=float)
    while i < allv.size:
        j = i
        while j + 1 < allv.size and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    ranks[order] = r
    rp = ranks[: pos.size].sum()
    return float((rp - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def auc_ci(scores, labels, groups=None, n_boot: int = 1000, seed: int = 0) -> dict:
    s, y = np.asarray(scores, float), np.asarray(labels).astype(int)
    base = auc(s, y)
    rng = _rng(seed)
    vals = []
    if groups is None:
        for _ in range(n_boot):
            i = rng.integers(0, s.size, s.size)
            v = auc(s[i], y[i])
            if not np.isnan(v):
                vals.append(v)
    else:
        cl = _cluster_index(groups)
        for _ in range(n_boot):
            pick = rng.integers(0, len(cl), len(cl))
            i = np.concatenate([cl[p] for p in pick])
            v = auc(s[i], y[i])
            if not np.isnan(v):
                vals.append(v)
    if not vals:
        return {"auc": base, "lo": float("nan"), "hi": float("nan")}
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"auc": base, "lo": float(lo), "hi": float(hi)}


def best_threshold_metrics(scores, labels) -> dict:
    """Balanced accuracy at the best threshold, and the TPR at 5% FPR. An AUC is not a detector: report both."""
    s, y = np.asarray(scores, float), np.asarray(labels).astype(int)
    if y.min() == y.max():
        return {"balanced_acc": float("nan"), "tpr_at_fpr05": float("nan")}
    thr = np.unique(s)
    best = 0.0
    neg = s[y == 0]
    pos = s[y == 1]
    for t in thr:
        tpr = (pos >= t).mean()
        tnr = (neg < t).mean()
        best = max(best, (tpr + tnr) / 2)
    t05 = np.quantile(neg, 0.95)
    return {"balanced_acc": float(best), "tpr_at_fpr05": float((pos > t05).mean())}


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def permutation_pvalue(observed: float, null: list[float], greater: bool = True) -> float:
    null = np.asarray(null, float)
    if greater:
        return float((1 + (null >= observed).sum()) / (1 + null.size))
    return float((1 + (null <= observed).sum()) / (1 + null.size))


def spearman(x, y) -> float:
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)  # average ranks for ties (saturated metrics)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def independent_diff(a, b, ga, gb, n_boot: int = 1000, seed: int = 0) -> dict:
    """CI of mean(a) - mean(b) for two independent samples, each resampled by its own clusters."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = _rng(seed)
    ca, cb = _cluster_index(ga), _cluster_index(gb)
    out = []
    for _ in range(n_boot):
        ia = np.concatenate([ca[k] for k in rng.integers(0, len(ca), len(ca))])
        ib = np.concatenate([cb[k] for k in rng.integers(0, len(cb), len(cb))])
        out.append(a[ia].mean() - b[ib].mean())
    lo, hi = np.quantile(out, [0.025, 0.975])
    return {"diff": float(a.mean() - b.mean()), "lo": float(lo), "hi": float(hi)}


def selectivity(target_effect, protected_effect, gt, gp, seed: int = 0) -> dict:
    """Selective iff the target's mean effect, in its own direction, exceeds the MAGNITUDE of the protected set's mean
    effect: CI lower bound of |mean target| - |mean protected| > 0 (cluster bootstrap of each set). A lever that moves
    the protected set as much, in either direction, is not selective."""
    t, pr = np.asarray(target_effect, float), np.asarray(protected_effect, float)
    s = 1.0 if t.mean() >= 0 else -1.0
    rng = _rng(seed)
    ct, cp = _cluster_index(gt), _cluster_index(gp)
    boots = []
    for _ in range(1000):
        it = np.concatenate([ct[k] for k in rng.integers(0, len(ct), len(ct))])
        ip = np.concatenate([cp[k] for k in rng.integers(0, len(cp), len(cp))])
        boots.append(s * t[it].mean() - abs(pr[ip].mean()))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    stat = s * t.mean() - abs(pr.mean())
    return {"target_effect": float(t.mean()), "protected_effect": float(pr.mean()), "oriented_diff": float(stat),
            "lo": float(lo), "hi": float(hi), "selective": bool(lo > 0)}


def band_test(effect: dict, random_effects, n_tests: int = 1, alpha: float = 0.01) -> dict:
    """Does an effect lie outside the distribution of random-control effects?

    Requires >= MIN_RANDOM controls. Beats iff outside [min, max] of the controls AND beyond a t prediction bound
    (t_{n-1}, two-sided, Bonferroni over n_tests looks such as doses, times sqrt(1 + 1/n)). With few draws the max alone
    or a 3-SD rule is beaten by chance too often (a review measured 8% false positives at n=8 over 6 doses); random
    ablation effects are heavy-tailed, so alpha is 0.01 (at 0.05 a re-review measured 6/80 false positives) and the effect must also clear the most extreme
    random control by HEAVY_TAIL_MARGIN (with the t bound alone, 3/40 random directions still passed)."""
    from scipy.stats import t as tdist
    r = np.asarray(random_effects, float)
    n = r.size
    if n < MIN_RANDOM:
        return {"beats": False, "enough_random": False, "z": float("nan"), "threshold": float("nan"), "n": int(n)}
    sd = float(r.std(ddof=1))
    gap = effect["mean"] - float(r.mean())
    z = gap / sd if sd > 0 else (float("inf") if gap > 0 else float("-inf") if gap < 0 else 0.0)
    thr = float(tdist.ppf(1 - alpha / (2 * max(n_tests, 1)), n - 1) * np.sqrt(1 + 1 / n))
    outside = effect["lo"] > r.max() or effect["hi"] < r.min()
    # distribution-free guard for heavy tails: the effect must clear the most extreme random control by a margin
    spread = float(np.abs(r - r.mean()).max())
    margin_ok = abs(gap) >= HEAVY_TAIL_MARGIN * spread
    return {"beats": bool(outside and abs(z) >= thr and margin_ok), "enough_random": True, "z": float(z),
            "threshold": thr, "margin_over_extreme_random": float(abs(gap) / spread) if spread > 0 else float("inf"),
            "n": int(n)}
