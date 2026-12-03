#!/usr/bin/env bash
#
# GRADIENT-SHARE PILOT -- does the progress term's gradient vanish once the head fits?
#
# The paper argues (BCE: dL/dz = sigmoid(z) - q) that on the binary radio label the head
# fits within ~1,000 steps and then sends almost no gradient into the action expert, so
# shot two's arms trained nearly identically. That was argued, not measured: shot two
# logged only the summed gradient norm. This measures it, with NO retraining, on the two
# checkpoints that bracket shot two's arm B:
#
#   start  the organisers' released turning_on_radio checkpoint + a freshly initialised
#          progress head (exactly arm B's state at step 0 of shot two)
#   end    our published arm B checkpoint, step 5999 (imaan3/behavior26-pi05-radio)
#
# For each, it runs the arm-B trainer for STEPS steps at shot two's settings, with the
# per-term gradient probe on (term_grad_info, patch 0002): |grad action_loss|,
# |grad progress_loss| (unweighted), the progress share at lambda, and their cosine.
# STEPS sits deep inside LR warmup (shot two's schedule, 6,000 decay steps), so the
# weights barely move and the numbers describe the checkpoint, not a new training run.
# Sanity check built in: the end checkpoint's progress_loss must open near shot two's
# step-1000 value (0.023); a value near 0.6 means its head weights were not loaded.
#
# Same code path, data pipeline, norm stats and GPU type as shot two. No simulator.
#
# RESULTS leave the pod through Hugging Face (private dataset RESULTS_REPO), uploaded
# after every stage and on every exit, because the pod cannot stop itself (see
# shot_one.sh). Whoever launched it terminates the pod when STATUS says TERMINAL.
#
# ENV: HF_TOKEN (write; set from a RunPod secret, never in this file), BRANCH,
#      RESULTS_REPO, STEPS, TG_INTERVAL, TG_BATCH, LAMBDA.
#
set -uo pipefail

BRANCH="${BRANCH:-main}"
RESULTS_REPO="${RESULTS_REPO:-Elmdin/behavior26-pilot}"
STEPS="${STEPS:-101}"
TG_INTERVAL="${TG_INTERVAL:-5}"
TG_BATCH="${TG_BATCH:-8}"
LAMBDA="${LAMBDA:-0.15}"
LR_DECAY_STEPS="${LR_DECAY_STEPS:-6000}"       # shot two's schedule
BATCH="${BATCH:-32}"
SEED="${SEED:-42}"
TASK=turning_on_radio
CHUNK=chunk-000
ARMB_REPO="${ARMB_REPO:-imaan3/behavior26-pi05-radio}"
GDRIVE_ID="${GDRIVE_ID:-1KojwNUz0HVwU3Ww2SVh3NKt-4asuI3y2}"   # the released checkpoint (baselines.html)
CFG=pi05_b1k_frozen_vlm_progress

OUT=/workspace/pilot                 # everything uploaded lives here
B26=/opt/behavior26
OPENPI_ROOT=/opt/openpi
PY=$OPENPI_ROOT/.venv/bin/python
ROOT=/opt/merged
ASSETS=/opt/assets
export OPENPI_ROOT PATH="${HOME}/.local/bin:${PATH}" HF_HUB_DISABLE_PROGRESS_BARS=1 GIT_LFS_SKIP_SMUDGE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 NORM_STATS_NO_DECODE=1

mkdir -p "$OUT"
exec > >(tee -a "$OUT/pilot.log") 2>&1
T0=$(date +%s); CUR=init
stage  () { echo; echo "=== STAGE $1 $(date -u +%FT%TZ)"; CUR="$1"; push; }
status () { echo "$1 $(date -u +%FT%TZ)" > "$OUT/STATUS"; echo "STATUS $1"; }
fail   () { status "FAILED_AT=${CUR}: $*"; exit 1; }

# Upload $OUT. Never fatal: a failed upload must not kill the measurement.
push () {
  [ -n "${HF_TOKEN:-}" ] || return 0
  python3 - "$OUT" "$RESULTS_REPO" <<'PYEOF' >/dev/null 2>&1 || echo "(upload failed, continuing)"
import os, sys
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(sys.argv[2], repo_type="dataset", private=True, exist_ok=True)
pod = os.environ.get("RUNPOD_POD_ID", "local")
api.upload_folder(folder_path=sys.argv[1], repo_id=sys.argv[2], repo_type="dataset",
                  path_in_repo=f"grad_share/{pod}", commit_message=f"pilot {pod}: {open(sys.argv[1] + '/STATUS').read().strip() if os.path.exists(sys.argv[1] + '/STATUS') else 'running'}")
PYEOF
}

finish () {
  local rc=$?
  [ -f "$OUT/STATUS" ] || status "EXITED rc=$rc"
  echo "TERMINAL $(date -u +%FT%TZ)" >> "$OUT/STATUS"
  echo "PILOT_EXIT rc=$rc after $(( ($(date +%s) - T0) / 60 )) min: $(tr '\n' ' ' < "$OUT/STATUS")"
  push
}
trap finish EXIT
trap '[ -f "$OUT/STATUS" ] || status "KILLED by signal"; exit 143' TERM INT HUP
rm -f "$OUT/STATUS"

# --- 0 setup -------------------------------------------------------------------------
python3 -m pip install -q huggingface_hub >/dev/null 2>&1 || echo "WARNING: huggingface_hub install failed; results will not upload"
[ -n "${HF_TOKEN:-}" ] || echo "WARNING: HF_TOKEN unset; results stay on the pod"
stage 0_setup
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"
NPROC=$(nproc); WORKERS=$(( NPROC - 3 < 24 ? NPROC - 3 : 24 )); echo "vCPUs $NPROC -> $WORKERS workers"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
[ -d $B26/.git ] || git clone -q https://github.com/wimaan3/behavior26.git $B26 || fail clone
git -C $B26 fetch -q origin "$BRANCH" && git -C $B26 checkout -q FETCH_HEAD || fail "checkout $BRANCH"
echo "behavior26 $(git -C $B26 rev-parse --short HEAD) ($BRANCH)" | tee "$OUT/versions.txt"
if [ ! -x "$PY" ]; then
  [ -d $OPENPI_ROOT/.git ] || git clone -q --filter=blob:none https://github.com/wensi-ai/openpi.git $OPENPI_ROOT || fail openpi_clone
  git -C $OPENPI_ROOT checkout -q 0cc8e355f7bac0976db1cc3139b1ff0379feea60 || fail openpi_checkout
  (cd $OPENPI_ROOT && uv sync 2>&1 | tail -1) || fail uv_sync
  (cd $OPENPI_ROOT && uv pip install -q av msgpack-numpy gdown 2>&1 | tail -1)
  bash $B26/scripts/apply_openpi_patches.sh 2>&1 | tail -1
fi
$PY -c "import jax; assert jax.devices()[0].platform == 'gpu'; print('jax', jax.__version__, jax.devices())" \
  | tee -a "$OUT/versions.txt" || fail "JAX sees no GPU"
echo "openpi $(git -C $OPENPI_ROOT rev-parse --short HEAD)" >> "$OUT/versions.txt"

# --- 1 checkpoints --------------------------------------------------------------------
stage 1_checkpoints
$OPENPI_ROOT/.venv/bin/hf download "$ARMB_REPO" --local-dir /opt/ckpt_armB >/dev/null 2>&1 || fail "download $ARMB_REPO"
[ -d /opt/ckpt_armB/params ] || fail "$ARMB_REPO has no params/"
mkdir -p /opt/baseline /opt/baseline_dl
(cd $OPENPI_ROOT && uv run -- gdown "$GDRIVE_ID" -O /opt/baseline_dl/baseline.download 2>&1 | tail -2) || fail "gdown released checkpoint"
case "$(file -b --mime-type /opt/baseline_dl/baseline.download)" in
  application/zip) unzip -q /opt/baseline_dl/baseline.download -d /opt/baseline || fail unzip ;;
  application/gzip|application/x-gzip) tar xzf /opt/baseline_dl/baseline.download -C /opt/baseline || fail untar ;;
  *) fail "released download is $(file -b /opt/baseline_dl/baseline.download | cut -c1-80)" ;;
esac
rm -rf /opt/baseline_dl
REL=$(find /opt/baseline -maxdepth 3 -type d -name params -printf '%h\n' | head -1)
[ -n "$REL" ] || fail "no params/ under /opt/baseline"
echo "released: $REL ($(du -sh "$REL" | cut -f1)); armB: /opt/ckpt_armB ($(du -sh /opt/ckpt_armB | cut -f1))" | tee -a "$OUT/versions.txt"

# --- 2 data (shot two's exact pipeline) -----------------------------------------------
stage 2_data
$OPENPI_ROOT/.venv/bin/hf download behavior-1k/2026-challenge-demos --repo-type dataset \
    --local-dir /opt/behavior-data \
    --include "data/${CHUNK}/**" --include "meta/episodes/${CHUNK}/**" --include "videos/*/${CHUNK}/**" \
    --include "meta/info.json" --include "meta/stats.json" --include "meta/tasks.parquet" \
    --include "meta/tasks.jsonl" >/dev/null 2>&1 || fail "download $CHUNK"
$PY $B26/scripts/slice_task_dataset.py --source /opt/behavior-data --task $TASK --out /opt/tasks \
    --overwrite 2>&1 | tail -1 || fail "slice"
rm -rf "$ROOT/$TASK"
$PY $B26/scripts/merge_progress_labels.py --dataset-root /opt/tasks/$TASK \
    --labels $B26/labels/$TASK/labels.parquet --out-root "$ROOT/$TASK" \
    --join-on global_episode_index frame_index --labels-join-on episode_index frame_index \
    --drop-unlabelled 2>&1 | grep -E "dropped|compacted|FAIL" | tail -3
[ -f "$ROOT/$TASK/meta/progress_filter.json" ] || fail "merge"
$PY $B26/scripts/drop_video_streams.py --root "$ROOT/$TASK" || fail "drop depth streams"
FP=$(sha256sum "$ROOT/$TASK/meta/progress_filter.json" | cut -c1-16)
echo "data fingerprint $FP (shot two: $(cat $B26/docs/sessionE-2026-10-08-shot2/logs/data_fingerprint 2>/dev/null))" | tee "$OUT/data_fingerprint"

# --- 3 norm stats: the checkpoints' own (shot two reused the released file) -----------
stage 3_norm_stats
mapfile -t S_B < <(find /opt/ckpt_armB/assets -name norm_stats.json)
mapfile -t S_R < <(find "$REL/assets" -name norm_stats.json 2>/dev/null)
[ "${#S_B[@]}" -eq 1 ] || fail "expected one norm_stats.json in armB, found ${#S_B[@]}"
echo "norm stats armB $(sha256sum "${S_B[0]}" | cut -c1-16)  released $( [ "${#S_R[@]}" -eq 1 ] && sha256sum "${S_R[0]}" | cut -c1-16)" | tee -a "$OUT/versions.txt"
mkdir -p "$ASSETS/$CFG/$TASK" && cp "${S_B[0]}" "$ASSETS/$CFG/$TASK/norm_stats.json" || fail "install norm stats"

# --- 4 the two measurements -----------------------------------------------------------
measure () {   # name init_params_dir
  local name=$1 init=$2
  stage "4_measure_$name"
  (cd $B26 && $PY -u scripts/train_b1k_rooted.py --config $CFG --exp-name "grad_$name" \
      --dataset-root "$ROOT/$TASK" --repo-id $TASK --protocol \
      --assets-base-dir $ASSETS --checkpoint-base-dir /opt/pilot_ckpt \
      --num-train-steps "$STEPS" --batch-size "$BATCH" --num-workers "$WORKERS" --seed "$SEED" \
      --save-interval 1000000000 --log-interval 1 --lr-decay-steps "$LR_DECAY_STEPS" \
      --progress-key progress --progress-loss-weight "$LAMBDA" \
      --log-term-grads --term-grad-interval "$TG_INTERVAL" --term-grad-batch "$TG_BATCH" \
      --init-from "$init" --overwrite) > "$OUT/train_$name.log" 2>&1
  local rc=$?
  rm -rf /opt/pilot_ckpt   # any final save is not needed and is ~16 GB
  grep -q "grad_norm_action=" "$OUT/train_$name.log" || fail "$name: no gradient lines (rc=$rc); see train_$name.log"
  echo "$name: rc=$rc, $(grep -c 'grad_norm_action=' "$OUT/train_$name.log") gradient measurements"
}
measure start "$REL/params"
measure end /opt/ckpt_armB/params

# --- 5 summary ------------------------------------------------------------------------
stage 5_summary
(cd $B26 && python3 -m analysis.grad_share "$OUT/train_start.log" "$OUT/train_end.log" \
    --lambda "$LAMBDA" --json "$OUT/summary.json") | tee "$OUT/summary.txt" || fail "summary"
status "DONE"
