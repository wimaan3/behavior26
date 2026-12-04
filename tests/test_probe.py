"""analysis/probe.py: metrics, grouping, and that probes find signal only where it exists."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
from analysis import probe as pr  # noqa: E402


def test_auroc_known_values():
    assert pr.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert pr.auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert pr.auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert np.isnan(pr.auroc([1, 1], [0.1, 0.2]))


def test_folds_never_split_an_episode():
    groups = np.repeat(np.arange(20), 50)
    folds = pr.grouped_folds(groups, 5)
    assert sorted(np.concatenate(folds).tolist()) == list(range(20))
    assert all(len(f) == 4 for f in folds)


def _episodes(n_ep=20, length=200, d=16, signal=True, seed=0):
    """Binary label flips at a random point late in each episode (radio-like)."""
    rng = np.random.default_rng(seed)
    X, y, g, t = [], [], [], []
    for e in range(n_ep):
        flip = int(rng.integers(int(0.5 * length), int(0.9 * length)))
        lab = (np.arange(length) >= flip).astype(float)
        f = rng.normal(size=(length, d))
        if signal:
            f[:, 0] += 3.0 * lab          # one direction encodes the label
        X.append(f); y.append(lab); g.append(np.full(length, e)); t.append(np.arange(length))
    return (np.concatenate(X), np.concatenate(y), np.concatenate(g), np.concatenate(t))


def test_probe_finds_encoded_label_and_beats_time():
    X, y, g, t = _episodes(signal=True)
    rep = pr.probe_report(X, y, g, t)
    assert rep["features"]["auroc"] > 0.95
    assert rep["features"]["auroc"] > rep["timestep"]["auroc"]
    assert rep["features"]["bce"] < rep["constant_bce"]


def test_probe_at_chance_without_signal_but_time_still_works():
    X, y, g, t = _episodes(signal=False)
    rep = pr.probe_report(X, y, g, t)
    assert 0.35 < rep["features"]["auroc"] < 0.65
    assert rep["timestep"]["auroc"] > 0.8


def test_paired_episode_diff_sign_and_ci():
    g = np.repeat(np.arange(10), 5)
    a = np.ones(50)
    b = a + 0.1 + 0.01 * np.random.default_rng(0).normal(size=50)
    r = pr.paired_episode_diff(a, b, g)
    assert r["n_episodes"] == 10
    assert r["ci_low"] > 0.05 and r["mean_diff"] == pytest.approx(0.1, abs=0.02)
