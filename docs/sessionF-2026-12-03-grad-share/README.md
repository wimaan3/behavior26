# Session F: does the progress gradient vanish once the head fits? (3 Dec 2026)

**Question.** The paper explains shot two's null result mechanistically: on the binary
radio label the BCE head fits within ~1,000 steps, its gradient `σ(z) − q` then shrinks
toward zero, and arm B trains almost exactly like arm A. Shot two logged only the summed
gradient norm, so this was argued, not measured.

**Method.** [`scripts/grad_share_pilot.sh`](../../scripts/grad_share_pilot.sh), no retraining. The
arm-B trainer at shot two's settings (λ 0.15, batch 32, seed 42, LR schedule over 6,000
steps) with the per-term gradient probe on (`term_grad_info`, patch 0002: gradient norms
of each loss term over the trainable parameters, 8-sample sub-batch, every 5 steps), run
for 101 steps (inside LR warmup, so the weights barely move) from two checkpoints:

| | Checkpoint | What it is |
|---|---|---|
| **start** | organisers' released `turning_on_radio` + a freshly initialised head | arm B at step 0 of shot two |
| **end** | [`imaan3/behavior26-pi05-radio`](https://huggingface.co/imaan3/behavior26-pi05-radio), step 5999 | arm B at the end of shot two |

Same data as shot two (fingerprint `96c73b4e71ac8424`, identical), same norm stats
(`17e4deff2a7fe524`, identical in both checkpoints), same GPU type (RTX PRO 4500).
Pod `byj6ay6clm60b4`, 34 min, **$0.42**.

## Result

Medians over 21 gradient measurements each ([`logs/summary.txt`](logs/summary.txt),
[`logs/summary.json`](logs/summary.json)):

| | start | end | end / start |
|---|---|---|---|
| progress_loss (training batches) | 0.583 | **0.0003** | |
| action_loss | 0.058 | 0.022 | |
| ‖∇ action_loss‖ | 0.732 | 0.440 | 0.60 |
| ‖∇ progress_loss‖ (unweighted) | 4.14 | **0.018** | **0.004** |
| progress share of the update at λ = 0.15 | **46.8%** | **0.54%** | 0.011 |
| cos(∇ action, ∇ progress) | −0.05 | +0.03 | |

Sanity check passed: the end checkpoint opens at progress_loss 0.0001, so its trained
head was loaded (a fresh head opens near 0.6).

## What it shows

1. **The mechanism is confirmed, and it is stronger than the paper says.** At the end of
   shot two the progress term carries **0.5% of the gradient** reaching the action
   expert, down from 47% at the start; its raw gradient is ~230× smaller. For most of
   training arm B was arm A plus a negligible perturbation.
2. **At the start, the head's share was far above the 20% λ was calibrated for.** λ 0.15
   was set on the two graded tasks (rung 3: 14–15% of the gradient at λ 0.1). On radio's
   binary label a fresh head's gradient is ~6× the action gradient's, so the head
   dominated the first part of training before collapsing. λ calibrated on one task set
   does not transfer to another.
3. **The two gradients are near-orthogonal throughout** (|cos| ≤ 0.05), as at rung 3:
   the head neither helps nor fights the action objective directly.
4. Shot two's arm B fits its label almost perfectly on training data by the end
   (progress_loss 0.0003, vs 0.023 at step 1000 — the last value shot two logged).

Caveats: training batches, not held-out data (the retrain with held-out demos measures
that); an 8-sample sub-batch per measurement, which is why medians over 21 are used; one
run per checkpoint.
