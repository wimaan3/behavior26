"""Extra held-out analyses on the features saved by scripts/holdout_eval.py.

usage: python analysis/holdout_report.py <eval_dir>   (holds features_A.npz, features_B.npz)

Prints: per-episode paired action-loss difference (B - A), split by label; the progress
head's accuracy and per-episode AUROC; and the arm A / arm B final-layer probe AUROC over a
sweep of L2 strengths (so the A-vs-B gap is not an artefact of one regularisation choice).
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from analysis import probe as pr  # noqa: E402


def main(eval_dir: str) -> None:
    d = {a: np.load(pathlib.Path(eval_dir) / f"features_{a}.npz") for a in "AB"}
    A, B = d["A"], d["B"]
    g, y = A["episode_index"], A["label"]
    assert (g == B["episode_index"]).all() and (y == B["label"]).all(), "arms misaligned"
    ids = np.unique(g)
    diff = np.array([B["action_loss"][g == e].mean() - A["action_loss"][g == e].mean() for e in ids])
    print(f"frames {len(y)}, episodes {len(ids)}, label mean {y.mean():.3f}")
    print(f"action loss A {A['action_loss'].mean():.5f}  B {B['action_loss'].mean():.5f}  "
          f"B-A {diff.mean():+.5f} ({100 * diff.mean() / A['action_loss'].mean():+.2f}%), "
          f"B worse in {(diff > 0).sum()}/{len(ids)} episodes")
    for lab in (0, 1):
        m = y == lab
        print(f"  label={lab}: n {m.sum()}  A {A['action_loss'][m].mean():.5f}  B {B['action_loss'][m].mean():.5f}")
    ea = [pr.auroc(y[g == e], B["head"][g == e]) for e in ids if 0 < y[g == e].mean() < 1]
    print(f"head: AUROC {pr.auroc(y, B['head']):.4f}, BCE {pr.bce(y, B['head']):.4f}, "
          f"acc@0.5 {((B['head'] > 0.5) == (y > 0.5)).mean():.4f}, "
          f"per-episode AUROC min {min(ea):.3f} (n={len(ea)})")
    print("probe AUROC / BCE by L2 strength:")
    for l2 in (0.1, 1, 10, 100, 1000, 10000):
        ra = pr.cv_probe(A["features"].astype(np.float64), y, g, k=5, l2=l2)
        rb = pr.cv_probe(B["features"].astype(np.float64), y, g, k=5, l2=l2)
        print(f"  l2={l2:<6} A {ra['auroc']:.4f} / {ra['bce']:.3f}   B {rb['auroc']:.4f} / {rb['bce']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
