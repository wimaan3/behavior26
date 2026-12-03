#!/usr/bin/env python3
"""Split a task's progress-label sidecar into TRAIN and HELD-OUT episode sets.

No change to the proven merge path is needed: `merge_progress_labels.py
--drop-unlabelled` already removes every episode with no labels and compacts the root.
So the train sidecar (held-out episodes removed) yields a training root with only the
train episodes, and the held-out sidecar yields a root with only the held-out ones --
both through exactly the code shot two used.

The held-out episodes are drawn ONCE, deterministically (seed), and recorded in
holdout.json so both arms and the evaluation read the same split.

    make_holdout.py --labels labels/turning_on_radio/labels.parquet --n 20 --seed 0 --out-dir /opt/holdout
    -> /opt/holdout/{labels_train.parquet, labels_heldout.parquet, holdout.json}
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def split(labels: pd.DataFrame, n_heldout: int, seed: int, col: str = "episode_index"):
    eps = np.array(sorted(labels[col].unique()))
    if not 0 < n_heldout < len(eps):
        raise SystemExit(f"--n {n_heldout} must be between 1 and {len(eps) - 1} ({len(eps)} episodes)")
    held = np.sort(np.random.default_rng(seed).choice(eps, size=n_heldout, replace=False))
    is_held = labels[col].isin(held)
    return labels[~is_held].reset_index(drop=True), labels[is_held].reset_index(drop=True), held


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args(argv)

    labels = pd.read_parquet(a.labels)
    train, held, held_ids = split(labels, a.n, a.seed)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(a.out_dir / "labels_train.parquet", index=False)
    held.to_parquet(a.out_dir / "labels_heldout.parquet", index=False)
    meta = {
        "source": str(a.labels),
        "source_sha256": hashlib.sha256(a.labels.read_bytes()).hexdigest()[:16],
        "seed": a.seed,
        "n_episodes": int(labels["episode_index"].nunique()),
        "heldout_episode_index": [int(x) for x in held_ids],
        "frames_train": int(len(train)),
        "frames_heldout": int(len(held)),
        "label_mean_train": float(train["progress"].mean()),
        "label_mean_heldout": float(held["progress"].mean()),
    }
    (a.out_dir / "holdout.json").write_text(json.dumps(meta, indent=2))
    print(f"HOLDOUT_OK {len(held_ids)} held-out episodes {meta['heldout_episode_index']}; "
          f"frames train {meta['frames_train']}, held-out {meta['frames_heldout']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
