"""Linear probes with mandatory baselines. The lesson behind every line: a probe AUC alone means nothing.

On Holo-3.1 the first false-vs-true 'done' probe scored AUROC 0.836 while the step index alone scored 0.870 and the
context length 0.880 (ComputerUseHackaton holo-neurochir/paper/sec/traps.tex:6). So every probe here is compared,
on the same held-out split, with: nuisance-only models (length, read position, every numeric meta field), shuffled
labels, random directions, and the probe's increment over the nuisance model with a cluster bootstrap CI.
"""
from __future__ import annotations

import numpy as np
import torch

from . import stats


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, max_iter: int = 200) -> tuple[np.ndarray, float]:
    """L2 logistic regression with L-BFGS. X is assumed standardized. Returns (w, b)."""
    Xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xt @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt) + l2 * (w @ w) / 2
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def standardize(train: np.ndarray, *others: np.ndarray):
    mu = train.mean(0)
    sd = train.std(0)
    sd[sd < 1e-8] = 1.0
    return [(a - mu) / sd for a in (train,) + others] + [mu, sd]


def nuisance_matrix(meta_rows: list[dict], keys: list[str]) -> np.ndarray:
    M = np.zeros((len(meta_rows), len(keys)))
    for i, r in enumerate(meta_rows):
        for j, k in enumerate(keys):
            v = r.get(k)
            M[i, j] = float(v) if isinstance(v, (int, float, bool)) else np.nan
    col_mean = np.nanmean(np.where(np.isnan(M), np.nan, M), axis=0) if len(M) else np.zeros(len(keys))
    inds = np.where(np.isnan(M))
    M[inds] = np.take(np.nan_to_num(col_mean), inds[1])
    return M


def paired_auc_diff_ci(sa, sb, y, groups, n_boot=1000, seed=0):
    """CI of AUC(sb) - AUC(sa) on the same items, cluster bootstrap."""
    rng = np.random.default_rng(seed)
    cl = stats._cluster_index(groups) if groups is not None else [np.array([i]) for i in range(len(y))]
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(cl), len(cl))
        i = np.concatenate([cl[k] for k in pick])
        a, b = stats.auc(sa[i], y[i]), stats.auc(sb[i], y[i])
        if not (np.isnan(a) or np.isnan(b)):
            diffs.append(b - a)
    d0 = stats.auc(sb, y) - stats.auc(sa, y)
    if not diffs:
        return {"diff": d0, "lo": float("nan"), "hi": float("nan")}
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff": float(d0), "lo": float(lo), "hi": float(hi)}


def within_strata_auc(scores, y, z, n_bins=4) -> dict:
    """AUC inside quantile bins of a nuisance variable z, weighted by bin size. ~0.5 means z explains the probe."""
    edges = np.unique(np.quantile(z, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return {"auc": stats.auc(scores, y), "bins_used": 1}
    b = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, len(edges) - 2)
    tot, wsum, used = 0.0, 0, 0
    for k in range(len(edges) - 1):
        m = b == k
        if m.sum() >= 4 and 0 < y[m].sum() < m.sum():
            a = stats.auc(scores[m], y[m])
            tot += a * m.sum()
            wsum += m.sum()
            used += 1
    return {"auc": float(tot / wsum) if wsum else float("nan"), "bins_used": used}


def group_kfold(groups, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Same assignment as scikit-learn 1.9+'s GroupKFold (no shuffle): largest groups first, each to the lightest fold.
    Earlier scikit-learn versions break ties between equal-size groups differently."""
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    n_splits = min(n_splits, len(uniq))
    counts = np.bincount(inv)
    order = np.argsort(counts, kind="stable")[::-1]
    fold_size = np.zeros(n_splits)
    group_fold = np.zeros(len(uniq), dtype=int)
    for gi in order:
        f = int(np.argmin(fold_size))
        fold_size[f] += counts[gi]
        group_fold[gi] = f
    item_fold = group_fold[inv]
    idx = np.arange(len(inv))
    return [(idx[item_fold != f], idx[item_fold == f]) for f in range(n_splits)]


def _fit(Xtr, ytr, method, l2, max_iter=200):
    """Returns (scorer, raw-space direction). diffmeans is the plain difference of class means on raw activations
    (unit norm), scored by projection; logreg is fit on train-standardized features."""
    if method == "diffmeans":
        u = Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)
        u = u / (np.linalg.norm(u) + 1e-8)
        return (lambda X: X @ u), u
    _, mu, sd = standardize(Xtr)
    w, b = fit_logreg((Xtr - mu) / sd, ytr, l2=l2, max_iter=max_iter)
    return (lambda X: ((X - mu) / sd) @ w + b), w / sd


def run_probe(X, y, groups, split, meta_rows, nuisance_keys, method="logreg", l2=1e-2, train="train", test="test",
              n_shuffles=20, n_random=20, seed=0, n_boot=1000, cv_folds: int | None = None) -> dict:
    """Held-out evaluation on a split (train -> test) or by grouped k-fold (out-of-fold scores pooled)."""
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    if cv_folds:
        folds = group_kfold(groups, cv_folds)
        folds = [(tr, te) for tr, te in folds if len(set(y[tr])) == 2]
    else:
        split = np.asarray(split)
        tr, te = np.flatnonzero(split == train), np.flatnonzero(split == test)
        folds = [(tr, te)]
    ev = np.sort(np.concatenate([te for _, te in folds]))
    if len(ev) < 4 or any(len(tr) < 4 for tr, _ in folds):
        raise ValueError(f"too few items: evaluated={len(ev)}")
    N = nuisance_matrix(meta_rows, nuisance_keys)
    oof, nuis, comb = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    singles_oof = np.zeros((len(nuisance_keys), len(y)))
    shuf_oof = np.zeros((n_shuffles, len(y)))
    rand_oof = np.zeros((n_random, len(y)))
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed + 31)
    R = torch.randn(n_random, X.shape[1], generator=g).numpy() if n_random else np.zeros((0, X.shape[1]))
    perms = [rng.permutation(len(y)) for _ in range(n_shuffles)]
    train_aucs = []
    for tr, te in folds:
        score, _ = _fit(X[tr], y[tr], method, l2)
        s_tr, s_te = score(X[tr]), score(X[te])
        oof[te] = s_te
        train_aucs.append(stats.auc(s_tr, y[tr]))
        for j in range(len(nuisance_keys)):
            sign = 1.0 if stats.auc(N[tr, j], y[tr]) >= 0.5 else -1.0
            singles_oof[j, te] = sign * N[te, j]
        Ntr, Nte, mu_n, sd_n = standardize(N[tr], N[te])
        wn, bn = fit_logreg(Ntr, y[tr], l2=1e-3)
        nuis[te] = Nte @ wn + bn
        sc = s_tr.std() + 1e-8
        wc, bc = fit_logreg(np.column_stack([Ntr, s_tr / sc]), y[tr], l2=1e-3)
        comb[te] = np.column_stack([Nte, s_te / sc]) @ wc + bc
        for k, perm in enumerate(perms):
            yp = y[perm][tr]
            if len(set(yp)) < 2:
                continue
            sp, _ = _fit(X[tr], yp, method, l2, max_iter=60)
            shuf_oof[k, te] = sp(X[te])
        for k, r in enumerate(R):
            sign = 1.0 if stats.auc(X[tr] @ r, y[tr]) >= 0.5 else -1.0
            rand_oof[k, te] = sign * (X[te] @ r)
    ye, ge = y[ev], groups[ev]
    probe = stats.auc_ci(oof[ev], ye, ge, n_boot=n_boot, seed=seed)
    probe.update(stats.best_threshold_metrics(oof[ev], ye))
    probe["train_auc"] = float(np.mean(train_aucs))
    singles = {k: stats.auc(singles_oof[j, ev], ye) for j, k in enumerate(nuisance_keys)}
    incr = paired_auc_diff_ci(nuis[ev], comb[ev], ye, ge, n_boot=n_boot, seed=seed)
    best_nuis = max(singles, key=lambda k: abs(singles[k] - 0.5)) if singles else None
    strata = within_strata_auc(oof[ev], ye, N[ev, nuisance_keys.index(best_nuis)]) if best_nuis else None
    shuf = [stats.auc(s[ev], ye) for s in shuf_oof] if n_shuffles else [0.5]
    rand = [stats.auc(s[ev], ye) for s in rand_oof] if n_random else [0.5]
    # the saved direction must not have seen evaluation items in split mode; with CV it is refit on all items
    _, direction = _fit(X[folds[0][0]], y[folds[0][0]], method, l2) if not cv_folds else _fit(X, y, method, l2)
    return {
        "probe": probe, "nuisance_auc": stats.auc(nuis[ev], ye), "single_nuisance_auc": singles,
        "increment_over_nuisance": incr, "within_strata": {"variable": best_nuis, **(strata or {})},
        "shuffled_auc": {"mean": float(np.nanmean(shuf)), "p95": float(np.nanquantile(shuf, 0.95)), "n": n_shuffles},
        "random_direction_auc": {"mean": float(np.mean(rand)), "p95": float(np.quantile(rand, 0.95)), "n": n_random},
        "p_value_vs_shuffled": stats.permutation_pvalue(probe["auc"], shuf),
        "min_attainable_p": 1.0 / (1 + n_shuffles),
        "n_train": int(np.mean([len(tr) for tr, _ in folds])), "n_test": int(len(ev)),
        "n_test_clusters": int(len(set(ge.tolist()))),
        "direction_fit_on": "all items (cross-validated evaluation)" if cv_folds else f"{train} split only",
        "evaluation": f"grouped {len(folds)}-fold out-of-fold" if cv_folds else f"{train} -> {test}",
        "direction_raw": direction,
    }


def verdict_from(r: dict, margin: float = 0.02) -> tuple[str, list[str]]:
    reasons = []
    p = r["probe"]
    if not p["lo"] > 0.5:
        reasons.append(f"probe AUC {p['auc']:.3f} has CI lower bound {p['lo']:.3f} <= 0.5")
        return "not_supported", reasons
    if not p["auc"] > r["shuffled_auc"]["p95"]:
        reasons.append(f"probes trained on SHUFFLED labels reach AUC p95 {r['shuffled_auc']['p95']:.3f} >= probe "
                       f"{p['auc']:.3f}: a dominant activation direction is aligned with the label, so any probe decodes "
                       f"it; the AUC is uninformative about a specific direction")
        return "inconclusive", reasons
    if not p["auc"] > r["random_direction_auc"]["p95"]:
        reasons.append(f"the label is decodable along almost any direction (random-direction p95 "
                       f"{r['random_direction_auc']['p95']:.3f} >= probe {p['auc']:.3f}): the label is trivially encoded "
                       f"(e.g. token identity), so this probe says nothing about a specific direction")
        return "inconclusive", reasons
    inc = r["increment_over_nuisance"]
    ws = r["within_strata"]
    if r["nuisance_auc"] >= p["auc"] - margin or not (inc["lo"] > 0):
        reasons.append(f"nuisance-only AUC {r['nuisance_auc']:.3f} vs probe {p['auc']:.3f}; increment of probe over "
                       f"nuisances {inc['diff']:+.3f} CI [{inc['lo']:+.3f}, {inc['hi']:+.3f}]")
        return "confounded", reasons
    if ws.get("auc") is not None and not np.isnan(ws.get("auc", np.nan)) and ws["auc"] < 0.5 + margin:
        reasons.append(f"within bins of {ws['variable']} the probe AUC falls to {ws['auc']:.3f}")
        return "confounded", reasons
    strongest = max((abs(v - 0.5) for v in r["single_nuisance_auc"].values()), default=0.0)
    if (ws.get("auc") is None or np.isnan(ws.get("auc", np.nan))) and strongest > 0.1:
        reasons.append(f"the strongest nuisance ({ws.get('variable')}) separates the classes but has no usable bins: "
                       f"the within-strata check could not run")
        return "inconclusive", reasons
    if r["n_test_clusters"] < stats.MIN_CLUSTERS:
        reasons.append(f"only {r['n_test_clusters']} independent groups among evaluated items (< {stats.MIN_CLUSTERS})")
        return "inconclusive", reasons
    reasons.append(f"probe AUC {p['auc']:.3f} [{p['lo']:.3f}, {p['hi']:.3f}] beats nulls and adds "
                   f"{inc['diff']:+.3f} [{inc['lo']:+.3f}, {inc['hi']:+.3f}] over nuisances")
    return "supported", reasons
