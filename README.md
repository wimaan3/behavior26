# behavior26

A **predicate-aware VLA** for the [2026 Stanford BEHAVIOR Challenge](https://behavior.stanford.edu/challenge/index.html).
The contribution is an auxiliary **progress head** on π₀.₅: a second output that
predicts how much of the task's BDDL goal is already satisfied, trained
alongside the action decoder so the shared representation has to encode task
progress rather than just the next action.

Authors: Imaan Soltanalipour, Jeffrey Le.

## Final result and how to reproduce it

**Technical report:** [`report/behavior26_report.pdf`](report/behavior26_report.pdf) ·
**Weights:** [huggingface.co/imaan3/behavior26-pi05-radio](https://huggingface.co/imaan3/behavior26-pi05-radio) ·
**Docker image:** `wimaan3/behavior26-policy:armB-5999@sha256:84f7bd76d2edc28eeb88c4a16dd119d7c6fd3d5de55d77b85a46bd3ba904a73e` ·
**Rollout videos:** [Google Drive](https://drive.google.com/drive/folders/1HBUMYrx29VgiCbJynF9re3L8EhgbWvWz)

| | Control (no head) | Submitted (progress head) |
|---|---|---|
| Training instances 10–36, 4 rollouts each | 38/108 (35.2%) | 40/108 (37.0%) |
| Public test 301–320, 1 rollout each | 9/20 | **9/20 (45%)** |

π₀.₅ fine-tuned for 6,000 steps from the organisers' released `turning_on_radio` checkpoint,
vision-language backbone frozen, with an auxiliary progress head (λ 0.15). The paired A/B finds
**no effect of the head** (ΔQ +0.019, 95% CI [−0.091, +0.128], p = 0.73). That is a null
result, not evidence of no effect: at 80% power this design detects only |ΔQ| ≥ 0.155. One task of 100 was
attempted, so the overall challenge score is about 0.0045. Details and caveats are in the report.

**1. Serve the policy** (one GPU with bfloat16 support, ~6 GB of GPU memory):

```bash
docker run --gpus all -p 8000:8000 wimaan3/behavior26-policy:armB-5999
```

or from source with the published weights:

```bash
git clone https://github.com/wensi-ai/openpi.git ../openpi
git -C ../openpi checkout 0cc8e355f7bac0976db1cc3139b1ff0379feea60
OPENPI_ROOT=../openpi scripts/apply_openpi_patches.sh
hf download imaan3/behavior26-pi05-radio --local-dir ../ckpt
cd ../openpi && uv sync && uv run scripts/b1k/serve_b1k.py \
  --robot b1k/R1Pro --task b1k/turning_on_radio --repo-id turning_on_radio \
  --port 8000 --policy.config pi05_b1k_frozen_vlm_progress --policy.dir ../ckpt
```

The server takes several minutes to load before `GET /healthz` answers.

**2. Evaluate** (BEHAVIOR-1K v3.9.2, stock evaluator and wrapper):

```bash
python -m omnigibson.eval.eval --task-name turning_on_radio \
  --host 127.0.0.1 --port 8000 --mode public_test \
  --instance-indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 \
  --num-rollouts 1 --env-wrapper omnigibson.eval.wrappers.RGBDFullResWrapper \
  --robot-config configs/robot/r1pro.yaml --output-dir outputs/eval --write-video
```

**3. Retrain both arms and rerun the A/B:** `scripts/shot_one.sh` with
`INIT_FROM=released STATS_FROM=released TASKS_CSV=turning_on_radio` (about $10 on one
RTX PRO 4500), then `scripts/eval_arms.sh` with `configs/experiments/002-radio-ab.yaml` and
`analysis/compare.py` (about $20). Plan and results: [`docs/sessionE-2026-10-08-shot2/`](docs/sessionE-2026-10-08-shot2/).

The weights are a Gemma Model Derivative and are distributed under the Gemma Terms of Use; the
code here is MIT.

*Everything below is the project's working log from before the deadline (16 October 2026,
$200 budget, all rented GPU) and is kept as written.*

---

## Status

*Updated 2026-09-18.* Everything learned on rented
GPUs: [`docs/RUNPOD-FINDINGS.md`](docs/RUNPOD-FINDINGS.md).

| | |
|---|---|
| **Follow-ups, Dec 2026** | [Session F](docs/sessionF-2026-12-03-grad-share/): the progress term's share of the update falls from 47% to 0.5% over shot two. [Session G](docs/sessionG-2026-12-03-holdout/): retrained with 20 held-out radio demos. The head generalises (held-out AUROC 0.9995), but arm A's features already encode the label (probe AUROC 0.93), and held-out action loss is 1.2% worse with the head. |
| **Measured on GPU** | The evaluator renders and scores on RunPod. **Baseline Q = 0.111** (released checkpoint, `turning_on_radio`, n=27). Evaluation cost model: scene load once per job, 30.8 s per instance, 20.4 FPS end to end. |
| **Validated on real data** | Per-task slicing, progress-label merge and compaction: 10/10 checks, five silent-corruption bugs caught first. |
| **Trained on GPU (rungs 1–5, 1,000 steps)** | Both arms fit at batch 32 on an RTX PRO 4500. The progress head **learns** (z = 18.7) and does **not** degrade the action loss. λ ≈ 0.14–0.15 gives the head a 20% gradient share. Throughput does not depend on task count. |
| **Open** | A dataloader stall takes 52.8% of training time at 8 workers; the 24-worker fix is untested. The σ_w noise floor has not been run. |
| **Ready, not yet run** | Shot one (`scripts/shot_one.sh`): both arms, 30k steps, self-stopping, with a step-300 loader gate. Blocked on the RunPod account balance (2026-09-18). |
| **Known cap** | We train 2 tasks, so the submission ceiling is **Q = 0.020** (Q averages over all 100 tasks; 98 score zero). Accepted deliberately; see [AB_PROTOCOL](docs/AB_PROTOCOL.md). |

---|---|
| **Works, exercised end to end** | Rollout harness (parallel, resumable), mock evaluator, rollout parsing, failure taxonomy, paired A/B, submission packaging. All on a laptop, no GPU. |
| **Works, CPU-verified only** | The progress head: builds, produces finite loss, and gradients reach it and the shared trunk. openpi patches apply cleanly; three training configs fit in 32 GB by measurement. |
| **Untested — needs a GPU** | Every training config. `scripts/train_cloud.sh` (dry-run only). Serving a real checkpoint. LoRA on π₀.₅ is untested upstream too. |
| **Not built** | Progress labels are not attached to any dataset — the merge script and the Jetson's label pipeline exist and their schemas match, but they have never been run together. `policy/server.py` has no model loading. |
| **Known cap** | We train 2 tasks, so the submission ceiling is **Q = 0.020** (Q averages over all 100 tasks; 98 score zero). Accepted deliberately — see [AB_PROTOCOL](docs/AB_PROTOCOL.md). |

---

## How to use it

### 1. Run the whole pipeline with no GPU (~2 minutes)

```bash
git clone <this repo> && cd behavior26
pip install -r requirements-tools.txt

# terminal 1 — one null policy server per eval worker
python -m policy.null_server --base-port 8000 --num-servers 3

# terminal 2 — the full chain against a mock evaluator
python -m harness.launch --config configs/experiments/900-mock-smoke.yaml \
    --eval-module tests.mock_evaluator --workers 3 --base-port 8000 \
    --extra-eval-arg=--fast --output-dir rollouts/mockA
python -m analysis.parse    rollouts/mockA --universe 100 --per-task
python -m analysis.failures rollouts/mockA --sample 2
python -m submission.build  --rollouts rollouts/mockA \
    --wrapper tests/fixtures/mock_wrapper.py \
    --robot-config configs/robot/r1pro.yaml \
    --team behavior26 --affiliation mock \
    --intended-tasks-from configs/experiments/001-dev-loop.yaml

pytest tests/test_pipeline.py tests/test_progress_labels.py -q
```

This proves plumbing and schema, never behaviour. The Q numbers are synthetic.
Details: [docs/GPU_FREE_TESTING.md](docs/GPU_FREE_TESTING.md).

### 2. Check the training side, still no GPU

```bash
git clone -b behavior https://github.com/wensi-ai/openpi.git ../openpi
scripts/apply_openpi_patches.sh                       # verifies before writing
OPENPI_ROOT=../openpi pytest tests/test_progress_head.py \
    tests/test_shipped_configs.py tests/test_robot_config.py -q
OPENPI_ROOT=../openpi python scripts/estimate_memory.py
python analysis/power.py                              # A/B design + cost
bash scripts/train_cloud.sh --dry-run                 # walks the whole plan
```

> **Sizing `--workers` on a real box — do not use `nproc`.** Each worker is a
> full OmniGibson instance, and containers misreport their own size: the session-A
> pod showed `nproc` 192 and `free` 723 GB against a cgroup quota of **20.4 CPUs**
> and **84 GB**. `--workers` defaults to 1, so nothing auto-thrashes, but sizing
> a sweep by eye off `nproc` would.
>
> Worse, the throughput knob upstream is **inert**: `evaluator.py` (v3.9.2) has
> `TORCH_NUM_THREADS = None`, so `th.set_num_threads()` is never called and torch
> sizes its pool from detected cores — 192 — ignoring the cgroup. One process
> alone oversubscribes ~9×.
>
> So pin threads per worker explicitly (`OMP_NUM_THREADS=4`, or set
> `TORCH_NUM_THREADS`), then the practical bound is **~4–5 concurrent workers**
> on a 20-CPU box — `20.4 / 4`. Not 192, and not the vCPU count on the invoice.
> `scripts/preflight.sh` prints the cgroup limits and this derived bound.
>
> **`--instances-per-job` defaults to 0, which is right for one task and wrong
> for a sweep.** `build_jobs` chunks per task, so the job count is
> `k × ceil(n / instances_per_job)`, and `0` means one job per task. At k=2 that
> is **2 jobs for ~5 worker slots — the box sits more than half idle.**
>
> Splitting costs one `import omnigibson` per job, measured at **~44 s** on the
> session-A pod. Against rollouts of roughly 20 minutes that is a good trade:
>
> | `--instances-per-job` | jobs | slots used | import overhead |
> |---|---|---|---|
> | 0 (default) | 2 | 2 / 5 | 1.5 min |
> | 14 | 4 | 4 / 5 | 2.9 min |
> | **11** | **6** | **5 / 5** | **4.4 min** |
> | 6 | 10 | 5 / 5 | 7.3 min |
> | 1 | 54 | 5 / 5 | 39.6 min |
>
> **Rule of thumb: `--instances-per-job ≈ (tasks × instances) / 5`** — 11 for the
> frozen k=2, n=27 design. The 44 s only starts to hurt past ~50 jobs (≈37 min),
> which is where per-instance jobs land.
>
> Two caveats before turning workers up. Each worker needs **its own policy
> server port** (`--base-port`; worker *i* uses `base_port + i`), so N workers
> means N servers. And each is a **full OmniGibson instance** — the binding
> constraint may be the **84 GB cgroup memory limit**, not the 20.4 CPUs. Measure
> one instance's peak RSS before assuming 5 fit; that number is not yet known.

### 3. A real rollout (needs a rented GPU)

```bash
# The conda env and the 29.3 GB dataset go on the NETWORK VOLUME, not container
# disk — so a second pod mounting the same volume starts with the stack ready.
# Confirm the mount point against the console; setup_cloud.sh refuses to run if
# it is container disk wearing the right name.
VOLUME_ROOT=/workspace bash scripts/setup_cloud.sh   # pinned tag — CHECK IT FIRST
source /workspace/env.sh             # sets CONDA_ENVS_PATH, then activates
bash scripts/download_data.sh        # a slice; the full set is 3.27 TB
bash scripts/first_rollout.sh        # get THE NUMBER
```

`source env.sh`, not `conda activate behavior` — the env lives at a prefix on
the volume and conda only finds it by name via `CONDA_ENVS_PATH`. A conda env is
not path-relocatable, so every pod must mount the volume at the **same** path.

Then train and evaluate: [docs/TRAINING.md](docs/TRAINING.md),
[docs/AB_PROTOCOL.md](docs/AB_PROTOCOL.md).

---

## Three traps that cost a run each

All three are fixed here and pinned by tests; they are listed because they are
upstream defects that will bite anyone else who builds on the same code.

1. **The wire codec is not msgpack-numpy.** BEHAVIOR-1K ships its own
   `__ndarray__` msgpack extension. An msgpack-numpy array decodes as a plain
   dict and `th.from_numpy` raises on the first step. The action must also be a
   real `ndarray`, and a `{"reset": True}` frame must not be answered.
2. **`PathRegex(".*llm.*")` freezes the wrong half.** Both experts live inside
   `PaliGemma/llm`, so it freezes the action expert and leaves the 415M SigLIP
   tower trainable — same memory cost, opposite intent. Use
   `pi0_config.freeze_vlm_filter()`. openpi's own LoRA filter has the same hole.
3. **The robot name disagrees between two files.** `r1pro.yaml` says
   `robot_r1`, openpi's `b1k.py` said `robot`, and every observation key is
   prefixed with it — `KeyError` on step 1.

---

## Instance ids: 301–340, not 0–19

Verified against BEHAVIOR-1K v3.9.2 (`omnigibson/eval/utils/eval_utils.py`):

```python
TEST_INSTANCE_IDS = list(range(301, 341))   # public 301-320, hidden 321-340
NUM_PUBLIC_TEST_INSTANCES = 20
```

Anything below 301 is a **training** instance. `--instance-indices` are
*indices into a split*, not ids — index 0 of `public_test` is instance 301.
Configs here declare real ids and the harness converts.

Two rules follow, both enforced in `harness/launch.py`:

- **The dev loop uses training instances.** All 20 public instances are scored,
  so there is no holdout inside them.
- **Missing rollouts are zeros, not omissions.** `compute_final_q_score`
  divides by a fixed 20 per task.

Full detail: [docs/EVALUATION.md](docs/EVALUATION.md).

---

## Layout

```
policy/      model + websocket server (what the evaluator talks to)
harness/     parallel, resumable rollout orchestration
analysis/    rollout JSON -> dataframe -> failure taxonomy -> paired A/B
             reward/ : the Jetson's per-frame progress labels
training/    openpi fork patches + the progress head
submission/  package + validate the final zip
tests/       mock evaluator + the GPU-free suites
configs/     one committed YAML per experiment; robot config
docs/        protocol, evaluation, training, gotchas
```

| Doc | |
|---|---|
| [AB_PROTOCOL.md](docs/AB_PROTOCOL.md) | **Frozen.** A/B design, power, cost, stopping rule |
| [EVALUATION.md](docs/EVALUATION.md) | Instance ids, scoring, why to pair |
| [TRAINING.md](docs/TRAINING.md) | Configs that fit, memory measurements |
| [training/README.md](training/README.md) | What the openpi fork contains, quoted from source |
| [GPU_FREE_TESTING.md](docs/GPU_FREE_TESTING.md) | The no-GPU path in full |
| [GOTCHAS.md](docs/GOTCHAS.md) | Setup traps |

---

## Targets

| Tier | Mean Q | |
|---|---|---|
| Floor | > 0.000 | A valid submission. Four teams failed this in 2025. |
| Our cap | 0.020 | 2 tasks trained; 98 score zero. Budget-bound. |
| 2025 winner | 0.260 | 12.4% success rate |

The leaderboard position is not the goal at this budget. The deliverable is a
clean, reproducible A/B on whether a progress head helps, plus infrastructure
that is worth publishing — of 2025's top five, only two released code.

---

## License

MIT — see [LICENSE](LICENSE). Required for the $1,000 Outstanding Open Source
prize.

## Links

[Evaluation & rules](https://behavior.stanford.edu/challenge/evaluation.html) ·
[Submission](https://behavior.stanford.edu/challenge/submission.html) ·
[Baselines](https://behavior.stanford.edu/challenge/baselines.html) ·
[Dataset](https://behavior.stanford.edu/challenge/dataset.html) ·
[Discord](https://discord.gg/bccR5vGFEx) ·
2025 winner [write-up](https://robot-learning-collective.github.io/winning-behavior-1k-challenge.html) ·
[code](https://github.com/IliaLarchenko/behavior-1k-solution)
