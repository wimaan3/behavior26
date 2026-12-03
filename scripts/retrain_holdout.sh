#!/usr/bin/env bash
#
# SHOT TWO, RETRAINED WITH HELD-OUT DEMONSTRATIONS -- for held-out progress loss and probes.
#
# Shot two's checkpoints trained on all 200 radio demos, so no held-out data exists for
# them, and arm A's weights were not kept. This retrains both arms with shot two's exact
# recipe (warm start from the released turning_on_radio checkpoint and its norm stats,
# 6,000 steps, batch 32, seed 42, 20 workers, lambda 0.15, lr decay 6,000) on 180 demos,
# holding out 20 (scripts/make_holdout.py, seed 0). No simulator, no evaluation rollouts.
#
#   MODE=train ARM=A|B   one arm per pod, in parallel. First a 64-frame smoke test of the
#                        held-out evaluation on the released checkpoint (fails in minutes,
#                        not after 6 h of training), then training under the health gate,
#                        then the final params uploaded to CKPT_REPO (private).
#   MODE=eval            after both arms: download both, scripts/holdout_eval.py on the
#                        held-out root, results to RESULTS_REPO.
#
# Same code path, data pipeline (fingerprint printed against shot two's), norm stats and
# GPU type as shot two. Logs leave the pod via RESULTS_REPO every few minutes and on every
# exit; the pod cannot stop itself, so whoever launched it terminates it on TERMINAL.
#
# ENV: HF_TOKEN (write; from a RunPod secret), MODE, ARM, BRANCH, CKPT_REPO, RESULTS_REPO.
#
set -uo pipefail

MODE="${MODE:-train}"
ARM="${ARM:-}"
BRANCH="${BRANCH:-main}"
CKPT_REPO="${CKPT_REPO:-imaan3/behavior26-ckpts}"
RESULTS_REPO="${RESULTS_REPO:-imaan3/behavior26-pilot}"
STEPS="${STEPS:-6000}"
LAMBDA="${LAMBDA:-0.15}"
SEED="${SEED:-42}"
BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-20}"          # shot two's manifest
SAVE_EVERY="${SAVE_EVERY:-1000}"
N_HELDOUT="${N_HELDOUT:-20}"
HOLDOUT_SEED="${HOLDOUT_SEED:-0}"
EVAL_STRIDE="${EVAL_STRIDE:-5}"
MAX_TRAIN_HOURS="${MAX_TRAIN_HOURS:-10}"
STALL_MINUTES="${STALL_MINUTES:-30}"
MAX_RETRIES="${MAX_RETRIES:-2}"
TASK=turning_on_radio
CHUNK=chunk-000
GDRIVE_ID="${GDRIVE_ID:-1KojwNUz0HVwU3Ww2SVh3NKt-4asuI3y2}"
CFG_A=pi05_b1k_frozen_vlm
CFG_B=pi05_b1k_frozen_vlm_progress

TAG="holdout_${MODE}${ARM:+_arm$ARM}"
OUT=/workspace/$TAG
B26=/opt/behavior26
OPENPI_ROOT=/opt/openpi
PY=$OPENPI_ROOT/.venv/bin/python
HOLD=/opt/holdout
ASSETS=/opt/assets
CKPT=/opt/ckpt
export OPENPI_ROOT PATH="${HOME}/.local/bin:${PATH}" HF_HUB_DISABLE_PROGRESS_BARS=1 GIT_LFS_SKIP_SMUDGE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 NORM_STATS_NO_DECODE=1

case "$MODE:$ARM" in train:A|train:B|eval:) ;; *) echo "MODE=train needs ARM=A|B; MODE=eval takes no ARM"; exit 2;; esac

mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
T0=$(date +%s); CUR=init
stage  () { echo; echo "=== STAGE $1 $(date -u +%FT%TZ)"; CUR="$1"; push; }
status () { echo "$1 $(date -u +%FT%TZ)" > "$OUT/STATUS"; echo "STATUS $1"; }
fail   () { status "FAILED_AT=${CUR}: $*"; exit 1; }

push () {   # upload $OUT (small files only); never fatal
  [ -n "${HF_TOKEN:-}" ] || return 0
  python3 - "$OUT" "$RESULTS_REPO" "$TAG" <<'PYEOF' >/dev/null 2>&1 || echo "(upload failed, continuing)"
import os, sys
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
out, repo, tag = sys.argv[1:4]
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
st = open(out + "/STATUS").read().strip() if os.path.exists(out + "/STATUS") else "running"
api.upload_folder(folder_path=out, repo_id=repo, repo_type="dataset",
                  path_in_repo=f"retrain/{tag}/{os.environ.get('RUNPOD_POD_ID', 'local')}",
                  commit_message=f"{tag}: {st}")
PYEOF
}

finish () {
  local rc=$?
  kill "${PUSHER:-}" 2>/dev/null
  [ -f "$OUT/STATUS" ] || status "EXITED rc=$rc"
  echo "TERMINAL $(date -u +%FT%TZ)" >> "$OUT/STATUS"
  echo "RUN_EXIT rc=$rc after $(( ($(date +%s) - T0) / 60 )) min: $(tr '\n' ' ' < "$OUT/STATUS")"
  push
}
trap finish EXIT
trap '[ -f "$OUT/STATUS" ] || status "KILLED by signal"; exit 143' TERM INT HUP
rm -f "$OUT/STATUS"

# --- 0 setup (as the gradient-share pilot, which ran clean on this GPU type) ---------
python3 -m pip install -q huggingface_hub >/dev/null 2>&1 || echo "WARNING: huggingface_hub install failed"
[ -n "${HF_TOKEN:-}" ] || fail "HF_TOKEN unset: checkpoints and results could not leave the pod"
stage 0_setup
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"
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
( while sleep 300; do push; done ) & PUSHER=$!

# --- 1 the released checkpoint: both arms' init and their norm stats -----------------
stage 1_released
mkdir -p /opt/baseline /opt/baseline_dl
(cd $OPENPI_ROOT && uv run -- gdown "$GDRIVE_ID" -O /opt/baseline_dl/baseline.download 2>&1 | tail -1) || fail "gdown released"
case "$(file -b --mime-type /opt/baseline_dl/baseline.download)" in
  application/zip) unzip -q /opt/baseline_dl/baseline.download -d /opt/baseline || fail unzip ;;
  application/gzip|application/x-gzip) tar xzf /opt/baseline_dl/baseline.download -C /opt/baseline || fail untar ;;
  *) fail "released download is $(file -b /opt/baseline_dl/baseline.download | cut -c1-80)" ;;
esac
rm -rf /opt/baseline_dl
REL=$(find /opt/baseline -maxdepth 3 -type d -name params -printf '%h\n' | head -1)
[ -n "$REL" ] || fail "no params/ under /opt/baseline"
mapfile -t S_R < <(find "$REL/assets" -name norm_stats.json)
[ "${#S_R[@]}" -eq 1 ] || fail "expected one norm_stats.json in the released checkpoint, found ${#S_R[@]}"
for c in $CFG_A $CFG_B; do mkdir -p "$ASSETS/$c/$TASK" && cp "${S_R[0]}" "$ASSETS/$c/$TASK/norm_stats.json"; done
echo "norm stats $(sha256sum "${S_R[0]}" | cut -c1-16) (shot two: 17e4deff2a7fe524)" | tee -a "$OUT/versions.txt"

# --- 2 data: train root (180 demos) and held-out root (20), shot two's merge path -----
stage 2_data
$OPENPI_ROOT/.venv/bin/hf download behavior-1k/2026-challenge-demos --repo-type dataset \
    --local-dir /opt/behavior-data \
    --include "data/${CHUNK}/**" --include "meta/episodes/${CHUNK}/**" --include "videos/*/${CHUNK}/**" \
    --include "meta/info.json" --include "meta/stats.json" --include "meta/tasks.parquet" \
    --include "meta/tasks.jsonl" >/dev/null 2>&1 || fail "download $CHUNK"
$PY $B26/scripts/slice_task_dataset.py --source /opt/behavior-data --task $TASK --out /opt/tasks \
    --overwrite 2>&1 | tail -1 || fail slice
$PY $B26/scripts/make_holdout.py --labels $B26/labels/$TASK/labels.parquet --n "$N_HELDOUT" \
    --seed "$HOLDOUT_SEED" --out-dir $HOLD | tee -a "$OUT/versions.txt" || fail holdout
cp $HOLD/holdout.json "$OUT/"
for split in train heldout; do
  R=/opt/merged_$split
  rm -rf "$R/$TASK"
  $PY $B26/scripts/merge_progress_labels.py --dataset-root /opt/tasks/$TASK \
      --labels $HOLD/labels_$split.parquet --out-root "$R/$TASK" \
      --join-on global_episode_index frame_index --labels-join-on episode_index frame_index \
      --drop-unlabelled 2>&1 | grep -E "dropped|compacted|FAIL" | tail -3
  [ -f "$R/$TASK/meta/progress_filter.json" ] || fail "merge $split"
  $PY $B26/scripts/drop_video_streams.py --root "$R/$TASK" || fail "drop depth streams $split"
  echo "$split fingerprint $(sha256sum "$R/$TASK/meta/progress_filter.json" | cut -c1-16)" | tee -a "$OUT/versions.txt"
done

# --- 3 smoke-test the held-out evaluation before spending hours ----------------------
stage 3_eval_smoke
(cd $B26 && $PY -u scripts/holdout_eval.py --heldout-root /opt/merged_heldout/$TASK --task $TASK \
    --assets-base-dir $ASSETS --arm "A=$REL" --out /opt/eval_smoke --limit 64 --workers 4 \
    --stride "$EVAL_STRIDE") > "$OUT/eval_smoke.log" 2>&1
grep -q HOLDOUT_EVAL_OK "$OUT/eval_smoke.log" || fail "held-out evaluation smoke test (see eval_smoke.log)"
echo "eval smoke test OK"

if [ "$MODE" = train ]; then
  # --- 4 train: shot two's exact trainer call, health-gated -----------------------------
  stage "4_train_arm$ARM"
  if [ "$ARM" = A ]; then CFG=$CFG_A; EXTRA=(); else CFG=$CFG_B; EXTRA=(--progress-key progress --progress-loss-weight "$LAMBDA"); fi
  LOGF="$OUT/train_arm$ARM.log"
  attempt=0; rc=1
  while [ $attempt -le "$MAX_RETRIES" ]; do
    resume=(--overwrite); [ -d "$CKPT/$CFG/arm$ARM" ] && [ -n "$(ls "$CKPT/$CFG/arm$ARM" 2>/dev/null | grep -E '^[0-9]+$')" ] && resume=(--resume)
    echo "--- arm $ARM attempt $attempt ${resume[*]} $(date -u +%FT%TZ)" | tee -a "$LOGF"
    rm -f /opt/trainer.pgid
    ( (cd $B26 && echo $BASHPID > /opt/trainer.pgid && exec setsid $PY -u scripts/train_b1k_rooted.py --config $CFG --exp-name "arm$ARM" \
        --dataset-root /opt/merged_train/$TASK --repo-id $TASK --protocol \
        --assets-base-dir $ASSETS --checkpoint-base-dir $CKPT \
        --num-train-steps "$STEPS" --batch-size "$BATCH" --num-workers "$WORKERS" --seed "$SEED" \
        --save-interval "$SAVE_EVERY" --keep-period 0 --log-interval 1 \
        --lr-decay-steps "$STEPS" --init-from "$REL/params" "${EXTRA[@]}" "${resume[@]}") 2>&1 \
      | while IFS= read -r l; do printf "%s %s\n" "$(date +%s.%N)" "$l"; done >> "$LOGF" ) &
    PIPE=$!   # timestamps are what analysis/rung_report.parse (and so the health gate) reads
    for _ in $(seq 30); do [ -s /opt/trainer.pgid ] && break; sleep 1; done
    G=$(cat /opt/trainer.pgid 2>/dev/null); [ -n "$G" ] || fail "trainer did not start"
    killg () { kill -- -"$G" 2>/dev/null; sleep 10; kill -9 -- -"$G" 2>/dev/null; }
    deadline=$(( $(date +%s) + MAX_TRAIN_HOURS * 3600 ))
    while kill -0 $PIPE 2>/dev/null; do
      sleep 60
      age=$(( $(date +%s) - $(stat -c %Y "$LOGF") ))
      if [ $age -gt $(( STALL_MINUTES * 60 )) ]; then echo "STALL: no log output for ${age}s; killing"; killg; break; fi
      if [ $(date +%s) -gt $deadline ]; then killg; fail "hit MAX_TRAIN_HOURS=$MAX_TRAIN_HOURS"; fi
      (cd $B26 && python3 -m analysis.health_gate "$LOGF" --arm "$ARM" --warm-start > "$OUT/health_arm$ARM.txt" 2>&1); h=$?
      if [ $h -eq 1 ]; then killg; fail "health gate: $(tail -1 "$OUT/health_arm$ARM.txt")"; fi
    done
    wait $PIPE; rc=$?
    grep -q TRAIN_DONE "$LOGF" && break
    attempt=$((attempt + 1))
  done
  grep -q TRAIN_DONE "$LOGF" || fail "training did not finish after $attempt attempts (rc=$rc)"
  FINAL=$(ls -d "$CKPT/$CFG/arm$ARM"/[0-9]* | sort -V | tail -1)
  echo "final checkpoint $FINAL" | tee -a "$OUT/versions.txt"
  [ -d "$FINAL/params" ] || fail "no params/ in $FINAL"

  # --- 5 upload params (no optimizer state) ---------------------------------------------
  stage "5_upload_arm$ARM"
  python3 - "$FINAL" "$CKPT_REPO" "$ARM" "$ASSETS/$CFG" <<'PYEOF' || fail "upload checkpoint"
import os, sys
from huggingface_hub import HfApi
final, repo, arm, assets = sys.argv[1:5]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
step = os.path.basename(final.rstrip("/"))
api.upload_folder(folder_path=os.path.join(final, "params"), repo_id=repo,
                  path_in_repo=f"holdout/arm{arm}/{step}/params", commit_message=f"holdout retrain arm {arm} step {step}")
api.upload_folder(folder_path=assets, repo_id=repo, path_in_repo=f"holdout/arm{arm}/{step}/assets",
                  commit_message=f"holdout retrain arm {arm} norm stats")
print(f"UPLOADED {repo}:holdout/arm{arm}/{step}")
PYEOF
  status "DONE arm $ARM"
else
  # --- 4 eval: both arms' final params from CKPT_REPO ------------------------------------
  stage 4_fetch_checkpoints
  $OPENPI_ROOT/.venv/bin/hf download "$CKPT_REPO" --include "holdout/**" --local-dir /opt/hold_ckpts >/dev/null 2>&1 || fail "download $CKPT_REPO"
  CA=$(ls -d /opt/hold_ckpts/holdout/armA/[0-9]* | sort -V | tail -1)
  CB=$(ls -d /opt/hold_ckpts/holdout/armB/[0-9]* | sort -V | tail -1)
  [ -d "$CA/params" ] && [ -d "$CB/params" ] || fail "missing arm A or B params in $CKPT_REPO"
  echo "arm A $CA; arm B $CB" | tee -a "$OUT/versions.txt"
  stage 5_holdout_eval
  (cd $B26 && $PY -u scripts/holdout_eval.py --heldout-root /opt/merged_heldout/$TASK --task $TASK \
      --assets-base-dir $ASSETS --arm "A=$CA" --arm "B=$CB" --out "$OUT/eval" \
      --stride "$EVAL_STRIDE" --workers 16) > "$OUT/holdout_eval.log" 2>&1
  grep -q HOLDOUT_EVAL_OK "$OUT/holdout_eval.log" || fail "held-out evaluation (see holdout_eval.log)"
  status "DONE eval"
fi
