#!/usr/bin/env python3
"""Held-out evaluation of the shot-two retrain: losses and progress probes per arm.

Runs in openpi's venv on a GPU. For each arm checkpoint, on the HELD-OUT episodes
(demonstrations neither arm trained on), every STRIDE-th frame:

  1. held-out losses via the model's own compute_losses -- action_loss for both arms and
     progress_loss for arm B's head. The flow-matching noise/time draw uses the SAME rng
     per batch for both arms, so the action-loss comparison is paired frame by frame.
  2. the action expert's output at flow time t=1, mean-pooled over the action horizon --
     the exact tensor the progress head and action_out_proj read (see Pi0.predict_progress)
     -- saved as features, plus arm B's own head prediction.

Then analysis/probe.py fits episode-grouped CV linear probes on the features of each arm
against a timestep-only baseline (H1: is progress more accessible in arm B's
representation than in arm A's?).

The data pipeline is built exactly as scripts/train_b1k_rooted.py builds training's
(same roots check, same config, same transforms and norm stats). Frame identity comes
from the merged root's parquet and is cross-checked against each transformed item's
progress label, so a misalignment fails loudly instead of corrupting the probe.

    holdout_eval.py --heldout-root /opt/merged_heldout/turning_on_radio --task turning_on_radio \
        --assets-base-dir /opt/assets --arm A=/ckpt/A/5999 --arm B=/ckpt/B/5999 --out /workspace/eval
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import time

CFG_FOR_ARM = {"A": "pi05_b1k_frozen_vlm", "B": "pi05_b1k_frozen_vlm_progress"}
DATA_CFG = "pi05_b1k_frozen_vlm_progress"   # carries the progress label; transforms are identical (rung 1)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def build_data(a):
    import numpy as np
    import pandas as pd
    from openpi.training import config as _config
    from openpi.training import data_loader as _dl

    here = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from b1k_roots import apply_to_config, validate_roots

    plan = validate_roots(a.heldout_root, [a.task], progress_key="progress", protocol=True)
    cfg = apply_to_config(_config.get_config(DATA_CFG), plan, video_backend="pyav", progress_key="progress")
    cfg = dataclasses.replace(cfg, assets_base_dir=a.assets_base_dir, batch_size=a.batch_size)
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    if data_config.norm_stats is None:
        raise SystemExit(f"FAIL: no norm stats under {cfg.assets_dirs}")
    raw = _dl.create_b1k_dataset(data_config, cfg.model.action_horizon)
    ds = _dl.transform_dataset(raw, data_config)

    files = sorted(pathlib.Path(plan.dataset_root).glob("data/**/*.parquet"))
    meta = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", "frame_index", "progress"])
                      for f in files]).sort_values("index").reset_index(drop=True)
    if len(meta) != len(ds):
        raise SystemExit(f"FAIL: parquet rows {len(meta)} != dataset length {len(ds)}")
    if not (meta["index"].to_numpy() == np.arange(len(meta))).all():
        raise SystemExit("FAIL: held-out root's index column is not dense 0..n-1 (not compacted?)")
    idx = np.arange(0, len(ds), a.stride)
    if a.limit:
        idx = idx[: a.limit]
    return cfg, ds, meta.iloc[idx].reset_index(drop=True), idx


def batches(ds, idx, batch_size, workers):
    import torch
    from openpi.training.data_loader import _collate_fn, _worker_init_fn

    sub = torch.utils.data.Subset(ds, idx.tolist())
    return torch.utils.data.DataLoader(sub, batch_size=batch_size, shuffle=False, num_workers=workers,
                                       collate_fn=_collate_fn, drop_last=False, worker_init_fn=_worker_init_fn if workers else None,
                                       persistent_workers=False, multiprocessing_context="spawn" if workers else None)


def run_arm(arm, ckpt, a, ds, meta, idx):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import nnx
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask
    from openpi.training import config as _config

    train_cfg = _config.get_config(CFG_FOR_ARM[arm])
    params_dir = pathlib.Path(ckpt) / "params" if (pathlib.Path(ckpt) / "params").is_dir() else pathlib.Path(ckpt)
    log(f"arm {arm}: loading {params_dir} with {train_cfg.name}")
    model = train_cfg.model.load(_model.restore_params(params_dir, dtype=jnp.bfloat16))
    has_head = bool(getattr(model, "progress_dim", 0))

    @nnx.jit
    def step(model, obs, actions, rng):
        losses = model.compute_losses(rng, obs, actions, train=False)
        o = _model.preprocess_observation(None, obs, train=False)
        b = o.state.shape[0]
        p_tok, p_mask, p_ar = model.embed_prefix(o)
        noise = jax.random.normal(jax.random.fold_in(rng, 1), (b, model.action_horizon, model.action_dim))
        s_tok, s_mask, s_ar, cond = model.embed_suffix(o, noise, jnp.ones((b,)))
        mask = jnp.concatenate([p_mask, s_mask], axis=1)
        attn = make_attn_mask(mask, jnp.concatenate([p_ar, s_ar], axis=0))
        pos = jnp.cumsum(mask, axis=1) - 1
        (_, s_out), _ = model.PaliGemma.llm([p_tok, s_tok], mask=attn, positions=pos, adarms_cond=[None, cond])
        feat = jnp.mean(s_out[:, -model.action_horizon:], axis=1).astype(jnp.float32)
        head = nnx.sigmoid(model._progress_logits(s_out))[:, 0] if has_head else jnp.zeros((b,))
        al = jnp.mean(losses["action_loss"], axis=-1)
        pl = jnp.mean(losses["progress_loss"], axis=-1) if "progress_loss" in losses else jnp.zeros((b,))
        return feat, head, al, pl

    feats, heads, als, pls, labels = [], [], [], [], []
    n_done = 0
    t0 = time.time()
    for bi, batch in enumerate(batches(ds, idx, a.batch_size, a.workers)):
        obs = _model.Observation.from_dict(batch)
        actions = batch["actions"]
        # Same rng for the same batch in both arms: a paired comparison.
        rng = jax.random.fold_in(jax.random.key(a.seed), bi)
        f, h, al, pl = jax.device_get(step(model, obs, actions, rng))
        lab = np.asarray(batch["progress"]).reshape(len(f), -1)[:, 0]
        feats.append(f); heads.append(h); als.append(al); pls.append(pl); labels.append(lab)
        n_done += len(f)
        if bi % 20 == 0:
            log(f"arm {arm}: {n_done}/{len(idx)} frames, {(time.time() - t0) / max(n_done, 1):.3f} s/frame")
    labels = np.concatenate(labels)
    # Alignment guard: the label the pipeline delivered must be the label of the frame we
    # think it is. Any disagreement means frame ids and features are misaligned.
    expected = meta["progress"].to_numpy()[: len(labels)]
    if not np.allclose(labels, expected, atol=1e-5):
        bad = int((~np.isclose(labels, expected, atol=1e-5)).sum())
        raise SystemExit(f"FAIL: arm {arm}: {bad} frames' pipeline labels disagree with the parquet; misaligned")
    del model
    return {"features": np.concatenate(feats), "head": np.concatenate(heads),
            "action_loss": np.concatenate(als), "progress_loss": np.concatenate(pls),
            "label": labels, "has_head": has_head}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heldout-root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--assets-base-dir", required=True)
    ap.add_argument("--arm", action="append", required=True, help="NAME=checkpoint_dir; NAME in A, B")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="first N strided frames only (smoke test)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import numpy as np

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
    from analysis import probe as pr

    a.out.mkdir(parents=True, exist_ok=True)
    cfg, ds, meta, idx = build_data(a)
    log(f"held-out: {meta['episode_index'].nunique()} episodes, {len(idx)} frames (stride {a.stride}), "
        f"label mean {meta['progress'].mean():.3f}")
    groups = meta["episode_index"].to_numpy()
    tsteps = meta["frame_index"].to_numpy()

    res = {}
    for spec in a.arm:
        name, ckpt = spec.split("=", 1)
        if name not in CFG_FOR_ARM:
            raise SystemExit(f"FAIL: arm name {name!r} must be one of {sorted(CFG_FOR_ARM)}")
        res[name] = run_arm(name, ckpt, a, ds, meta, idx)
        np.savez_compressed(a.out / f"features_{name}.npz", features=res[name]["features"].astype(np.float16),
                            head=res[name]["head"], action_loss=res[name]["action_loss"],
                            progress_loss=res[name]["progress_loss"], label=res[name]["label"],
                            episode_index=groups, frame_index=tsteps)

    summary = {"n_frames": int(len(idx)), "n_episodes": int(len(np.unique(groups))), "stride": a.stride,
               "label_mean": float(meta["progress"].mean()), "arms": {}}
    k = min(5, len(np.unique(groups)))
    for name, r in res.items():
        s = {"heldout_action_loss": float(r["action_loss"].mean())}
        if r["has_head"]:
            s["heldout_progress_loss_head"] = float(r["progress_loss"].mean())
            s["head_auroc"] = pr.auroc(r["label"], r["head"])
            s["head_bce_at_t1"] = pr.bce(r["label"], r["head"])
        if k >= 2:
            s["probe"] = pr.probe_report(r["features"], r["label"], groups, tsteps, k=k)
        summary["arms"][name] = s
    if "A" in res and "B" in res and k >= 2:
        summary["action_loss_B_minus_A"] = pr.paired_episode_diff(res["A"]["action_loss"], res["B"]["action_loss"], groups)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("HOLDOUT_EVAL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
