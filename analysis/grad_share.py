"""Summarise the gradient-share pilot (scripts/grad_share_pilot.sh).

Reads two trainer logs -- `start` (released checkpoint + fresh progress head) and `end`
(arm B, step 5999) -- and reports, per checkpoint, medians over the logged steps of:

    progress_loss, action_loss                 from the per-step "Step N: ..." lines
    grad_norm_action, grad_norm_progress_raw   from the term_grad_info lines
    progress_grad_share (at the run's lambda), grad_cosine_action_progress

and the end/start ratios that answer the question: after the head has fit the binary
label, how much gradient does the progress term still send into the action expert?

Medians, not means: per-step gradient norms are noisy (rung 1: grad_norm 1.40-2.32 over
ten steps) and a single odd batch must not decide the answer. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

STEP_RE = re.compile(r"Step (\d+): (.*)$")
KV_RE = re.compile(r"([A-Za-z_]+)=(-?[0-9.]+(?:[eE][-+]?\d+)?|nan|inf)")

TRAIN_KEYS = ("progress_loss", "action_loss")
GRAD_KEYS = ("grad_norm_action", "grad_norm_progress_raw", "grad_norm_progress",
             "progress_grad_share", "grad_cosine_action_progress")

# Shot two's arm B reached 0.023 at step 1000 (health_armB.txt); a fresh head on the
# binary radio label opens near 0.58. Anything above this at the END checkpoint's first
# step means its progress-head weights were not loaded and the comparison is void.
END_HEAD_LOADED_MAX_LOSS = 0.15


def parse(text: str) -> tuple[dict[int, dict], dict[int, dict]]:
    """-> (train rows by step, gradient rows by step). Later duplicates win."""
    train: dict[int, dict] = {}
    grads: dict[int, dict] = {}
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if not m:
            continue
        kv = {k: float(v) for k, v in KV_RE.findall(m.group(2))}
        step = int(m.group(1))
        if "grad_norm_action" in kv:
            grads[step] = kv
        elif "action_loss" in kv:
            train[step] = kv
    return train, grads


def _median(rows: dict[int, dict], key: str) -> float | None:
    xs = [r[key] for r in rows.values() if key in r]
    return statistics.median(xs) if xs else None


def summarise(text: str) -> dict:
    train, grads = parse(text)
    if not grads:
        raise ValueError("no term_grad_info lines (grad_norm_action=...) in the log")
    first = train[min(train)] if train else {}
    out = {
        "n_steps": len(train),
        "n_grad_measurements": len(grads),
        "first_step_progress_loss": first.get("progress_loss"),
        "first_step_action_loss": first.get("action_loss"),
    }
    for k in TRAIN_KEYS:
        out[f"median_{k}"] = _median(train, k)
    for k in GRAD_KEYS:
        out[f"median_{k}"] = _median(grads, k)
    return out


def compare(start: dict, end: dict) -> dict:
    def ratio(k):
        a, b = start.get(k), end.get(k)
        return (b / a) if a and b is not None else None

    checks = []
    fl = end.get("first_step_progress_loss")
    if fl is None or fl > END_HEAD_LOADED_MAX_LOSS:
        checks.append(f"FAIL end checkpoint opens at progress_loss={fl}: its head weights were "
                      f"probably NOT loaded (expected < {END_HEAD_LOADED_MAX_LOSS}); comparison void")
    else:
        checks.append(f"ok   end checkpoint opens at progress_loss={fl:.4f}: trained head loaded")
    return {
        "ratio_grad_norm_progress_raw": ratio("median_grad_norm_progress_raw"),
        "ratio_progress_grad_share": ratio("median_progress_grad_share"),
        "ratio_grad_norm_action": ratio("median_grad_norm_action"),
        "checks": checks,
        "valid": not checks[0].startswith("FAIL"),
    }


def _fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def report(start: dict, end: dict, cmp: dict, lam: float) -> str:
    rows = [
        ("progress_loss, first step", "first_step_progress_loss"),
        ("progress_loss, median", "median_progress_loss"),
        ("action_loss, median", "median_action_loss"),
        ("|grad action_loss|", "median_grad_norm_action"),
        ("|grad progress_loss| (unweighted)", "median_grad_norm_progress_raw"),
        (f"progress share of gradient at lambda={lam}", "median_progress_grad_share"),
        ("cosine(grad action, grad progress)", "median_grad_cosine_action_progress"),
        ("gradient measurements", "n_grad_measurements"),
    ]
    w = max(len(r[0]) for r in rows)
    lines = [f"{'':{w}}  {'start':>10}  {'end':>10}",
             f"{'':{w}}  {'(released':>10}  {'(arm B':>10}",
             f"{'':{w}}  {'+new head)':>10}  {'step 5999)':>10}"]
    for label, k in rows:
        lines.append(f"{label:{w}}  {_fmt(start.get(k)):>10}  {_fmt(end.get(k)):>10}")
    lines.append("")
    lines.append(f"end/start, |grad progress_loss|:   {_fmt(cmp['ratio_grad_norm_progress_raw'], 3)}")
    lines.append(f"end/start, progress gradient share: {_fmt(cmp['ratio_progress_grad_share'], 3)}")
    lines.extend(cmp["checks"])
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("start_log")
    ap.add_argument("end_log")
    ap.add_argument("--lambda", dest="lam", type=float, default=0.15)
    ap.add_argument("--json", default=None, help="also write the numbers here")
    a = ap.parse_args(argv)
    start = summarise(Path(a.start_log).read_text(errors="replace"))
    end = summarise(Path(a.end_log).read_text(errors="replace"))
    cmp = compare(start, end)
    print(report(start, end, cmp, a.lam))
    if a.json:
        Path(a.json).write_text(json.dumps({"lambda": a.lam, "start": start, "end": end, "compare": cmp}, indent=2))
    return 0 if cmp["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
