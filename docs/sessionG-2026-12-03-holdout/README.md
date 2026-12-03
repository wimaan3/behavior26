# Session G: shot two retrained with held-out demos (3 Dec 2026)

**Question.** Shot two's progress head reached BCE 0.0003 on training batches. Is that
learning or memorisation? And does the policy already encode the label without
supervision (paper's E5 / H1)? Shot two trained on all 200 radio demonstrations, so neither
could be answered from its checkpoints.

**Method.** [`scripts/retrain_holdout.sh`](../../scripts/retrain_holdout.sh). Both shot-two
arms retrained with shot two's exact recipe (released `turning_on_radio` init and norm stats,
6,000 steps, batch 32, seed 42, λ 0.15 for arm B), but with 20 of the 200 demonstrations held
out ([`scripts/make_holdout.py`](../../scripts/make_holdout.py), seed 0: episodes 3, 7, 14, 33,
49, 56, 93, 97, 107, 111, 115, 117, 124, 142, 153, 154, 175, 187, 189, 196).
[`scripts/holdout_eval.py`](../../scripts/holdout_eval.py) then scored every 5th held-out
frame (8,088 frames, label mean 0.289) with both final checkpoints, using the **same noise
and flow-time draws in both arms** (paired). It recorded the action loss, the head's
prediction, and the action expert's final-layer features (mean-pooled over the action
horizon, 1,024-d) for a linear probe cross-validated over episodes
([`analysis/probe.py`](../../analysis/probe.py)).

| | |
|---|---|
| Train / held-out frames | 389,490 / 40,438 (fingerprints `2e6b6f8e5e1dce1d` / `622c77a88fcae1a0`, same for both arms) |
| Norm stats | `17e4deff2a7fe524` (identical to shot two) |
| Code | arm A `d3219ac`, arm B `c2bc182`; these differ only in `docs/` |
| Training | 383–387 min per arm at 3.7 s/step, RTX PRO 4500; no restarts or stalls |
| Evaluation | 39 min |
| Cost | ≈ $10.5 (3 pods at $0.72/h) |
| Checkpoints | private `Elmdin/behavior26-ckpts`, `holdout/arm{A,B}/5999/` |

## Result

[`logs/summary.json`](logs/summary.json), [`logs/holdout_report.txt`](logs/holdout_report.txt)
(`python analysis/holdout_report.py <eval_dir>`):

| Held-out (20 demos, 8,088 frames) | Arm A | Arm B |
|---|---|---|
| Action loss | 0.02990 | 0.03027 |
| B − A, paired by episode | | **+0.00037**, CI [+0.00028, +0.00046], p = 6e-8; **B worse in 20/20 episodes** (+1.2%) |
| Progress head BCE / AUROC | — | **0.034 / 0.9995**; 98.8% accuracy at 0.5; per-episode AUROC ≥ 0.999 |
| Baselines: constant / timestep-only logistic | 0.601 / 0.356 BCE (AUROC 0.90) | |
| Linear probe on final-layer features, AUROC | **0.93** (0.92–0.94 over L2 1e-1…1e4) | **0.999** |
| Probe + timestep, AUROC | 0.949 | 0.999 |

Training-loss curves are nearly identical (last 500 steps: action loss 0.0213 for A, 0.0216
for B). Arm B's progress loss is 0.0027 over steps 5,000–5,999, close to shot two.

## What it shows

1. **The head generalises.** On unseen demonstrations it is a near-perfect detector of
   "radio on". Shot two's tiny training loss was learning, not memorisation.
2. **The policy already encodes the label.** Arm A was never trained on progress, yet a
   linear probe on its final-layer features reaches AUROC 0.93, above the timestep baseline
   (0.90). Supervision sharpens this into a near-perfect detector (0.999). For this binary
   label H1 holds without supervision, so the auxiliary target adds little the policy
   lacks.
3. **The head costs a little on held-out actions.** The paired held-out action loss is 1.2%
   higher with the head, consistently across all 20 episodes and both label values. This is
   small, and far below anything shot two's closed-loop evaluation could resolve, but it is
   a cost, not a benefit.

Caveats: one seed per arm. This is offline loss on demonstrations, and the retrained
checkpoints were not rolled out in the simulator. The probe is final layer only (the paper's
E5 plans per-layer probes). The label is binary, so "progress" here is state detection.
