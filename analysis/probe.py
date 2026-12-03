"""Linear probes for task progress on held-out episodes (extension E5, pilot form).

Given per-frame features X (n, d), binary/soft progress labels y in [0, 1], episode ids g
and frame indices t, fit L2-regularised logistic probes with cross-validation GROUPED
BY EPISODE (a probe never sees frames from the episode it is scored on) and report
out-of-fold AUROC and BCE for:

    features         the action expert's pooled output -- what the progress head and
                     action_out_proj read
    timestep         frame index only ([t, t^2], scaled) -- the baseline: on radio the
                     label flips once, late, so elapsed time alone predicts it well
    features+time    whether the representation adds anything beyond elapsed time

Numpy + scipy only, so it runs and is tested without a GPU or openpi.
"""

from __future__ import annotations

import math

import numpy as np

EPS = 1e-6


def auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties; y thresholded at 0.5."""
    y = np.asarray(y_true) >= 0.5
    s = np.asarray(score, dtype=float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bce(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float]:
    """L2 logistic regression on soft labels (L-BFGS). Bias unpenalised. -> (w, b)."""
    from scipy.optimize import minimize

    n, d = X.shape

    def f(theta):
        w, b = theta[:d], theta[d]
        z = X @ w + b
        # log(1 + e^z) stably
        lse = np.logaddexp(0.0, z)
        loss = np.sum(lse - y * z) / n + 0.5 * l2 * (w @ w) / n
        p = 1.0 / (1.0 + np.exp(-z))
        r = (p - y) / n
        grad = np.concatenate([X.T @ r + l2 * w / n, [r.sum()]])
        return loss, grad

    res = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x[:d], float(res.x[d])


def _standardise(train: np.ndarray, test: np.ndarray):
    mu = train.mean(0)
    sd = train.std(0) + 1e-6
    return (train - mu) / sd, (test - mu) / sd


def time_features(t: np.ndarray) -> np.ndarray:
    s = np.asarray(t, dtype=float)[:, None] / 1000.0
    return np.concatenate([s, s ** 2], axis=1)


def grouped_folds(groups: np.ndarray, k: int, seed: int = 0) -> list[np.ndarray]:
    """k disjoint sets of GROUP ids, shuffled deterministically."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    return [uniq[i::k] for i in range(min(k, len(uniq)))]


def cv_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray, *, k: int = 5,
             l2: float = 1.0, seed: int = 0) -> dict:
    """Out-of-fold predictions for every frame, then AUROC/BCE over all of them."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    oof = np.full(len(y), np.nan)
    for held in grouped_folds(groups, k, seed):
        te = np.isin(groups, held)
        tr = ~te
        Xtr, Xte = _standardise(X[tr], X[te])
        w, b = fit_logistic(Xtr, y[tr], l2=l2)
        oof[te] = 1.0 / (1.0 + np.exp(-(Xte @ w + b)))
    assert not np.isnan(oof).any()
    return {"auroc": auroc(y, oof), "bce": bce(y, oof), "n": int(len(y)),
            "n_groups": int(len(np.unique(groups))), "oof": oof}


def probe_report(feats: np.ndarray, y: np.ndarray, groups: np.ndarray, t: np.ndarray,
                 *, k: int = 5, l2: float = 1.0) -> dict:
    tf = time_features(t)
    out = {
        "features": cv_probe(feats, y, groups, k=k, l2=l2),
        "timestep": cv_probe(tf, y, groups, k=k, l2=1e-3),
        "features+time": cv_probe(np.concatenate([feats, tf], axis=1), y, groups, k=k, l2=l2),
        "label_mean": float(np.mean(y)),
        "constant_bce": bce(y, np.full(len(y), float(np.mean(y)))),
    }
    for v in out.values():
        if isinstance(v, dict):
            v.pop("oof", None)
    return out


def paired_episode_diff(values_a: np.ndarray, values_b: np.ndarray, groups: np.ndarray) -> dict:
    """Mean B - A over episodes (per-episode means first), with a t-interval."""
    from scipy import stats

    ids = np.unique(groups)
    d = np.array([np.mean(values_b[groups == g]) - np.mean(values_a[groups == g]) for g in ids])
    n = len(d)
    m = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    crit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    p = float(2 * stats.t.sf(abs(m / se), n - 1)) if n > 1 and se > 0 else float("nan")
    return {"n_episodes": n, "mean_diff": m, "se": se,
            "ci_low": m - crit * se, "ci_high": m + crit * se, "p_value": p}
