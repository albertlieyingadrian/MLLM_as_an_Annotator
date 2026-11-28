#!/usr/bin/env bash
# Trains one config: the annotator workers (.venv-worker, mllm_annotator.annotator_worker) on ANNOTATOR_GPUS and the
# student ranks (.venv, mllm_annotator.train) on STUDENT_GPUS. A crash takes both down; a relaunch resumes both from the
# last checkpoint (every train.save_every steps), up to ATTEMPTS times.
#   STUDENT_GPUS=0,1,2,3 ANNOTATOR_GPUS=4 bash scripts/train.sh configs/qwen3vl_4b.yaml runs/qwen3vl_4b [--max-steps N] \
#       [--set key=value ...]          (--set also reaches the workers)
set -uo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:?CONFIG}"
RUN_DIR="${2:?RUN_DIR}"
shift 2
EXTRA=("$@")
STUDENT_GPUS="${STUDENT_GPUS:-0,1,2,3}"
ANNOTATOR_GPUS="${ANNOTATOR_GPUS:-4}"
SPORT="${SPORT:-29621}"
WPORT="${WPORT:-29681}"
ATTEMPTS="${ATTEMPTS:-4}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"          # models come from scripts/download_models.sh
mkdir -p "$RUN_DIR"
say(){ echo "[$(date '+%m-%d %H:%M')] $*"; }

NS=$(echo "$STUDENT_GPUS" | tr ',' '\n' | wc -l)
NA=$(echo "$ANNOTATOR_GPUS" | tr ',' '\n' | wc -l)
read -r GPW RPW < <(.venv/bin/python -c "import yaml; a = yaml.safe_load(open('$CONFIG'))['annotator_model']; \
print(a.get('gpus_per_worker', 1), a.get('ranks_per_worker', 1))")
NW=$(( NA / GPW ))
[ $(( NW * GPW )) -eq "$NA" ] && [ $(( NW * RPW )) -eq "$NS" ] || {
  say "ABORT: $NA annotator GPUs / $GPW per worker x $RPW student ranks per worker != $NS student ranks"; exit 1; }

SETS=(); keep=0
for x in "${EXTRA[@]}"; do
  if [ "$x" = "--set" ]; then keep=1; SETS+=("--set"); continue; fi
  case "$x" in --*) keep=0 ;; esac
  [ $keep -eq 1 ] && SETS+=("$x")
done
MAXS=$(printf '%s\n' "${EXTRA[@]}" | awk 'p {print; exit} /^--max-steps$/ {p = 1}')
STEPS=${MAXS:-$(.venv/bin/python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['train']['steps'])")}

last_step(){ .venv/bin/python - "$RUN_DIR" <<'PY'
import os, sys, torch
p = os.path.join(sys.argv[1], "ckpt", "latest.pt")
print(torch.load(p, map_location="cpu", weights_only=False)["step"] if os.path.exists(p) else 0)
PY
}
stop_workers(){   # $1: the workers' process group
  kill -0 "$1" 2>/dev/null || return 0
  sleep 20                                        # a worker exits on its own once its students have closed
  kill -TERM -- -"$1" 2>/dev/null; sleep 15; kill -KILL -- -"$1" 2>/dev/null
}

say "$CONFIG -> $RUN_DIR: to step $STEPS | students on GPUs $STUDENT_GPUS ($NS ranks) | $NW annotator worker(s) on GPUs $ANNOTATOR_GPUS"
for attempt in $(seq 1 "$ATTEMPTS"); do
  before=$(last_step)
  [ "$before" -ge "$STEPS" ] && break
  say "attempt $attempt from step $before"
  CUDA_VISIBLE_DEVICES=$ANNOTATOR_GPUS setsid .venv-worker/bin/torchrun --nproc_per_node "$NW" --master_port "$WPORT" \
      -m mllm_annotator.annotator_worker --config "$CONFIG" --run-dir "$RUN_DIR" "${SETS[@]}" >> "$RUN_DIR/workers.log" 2>&1 &
  wpg=$!
  CUDA_VISIBLE_DEVICES=$STUDENT_GPUS .venv/bin/torchrun --nproc_per_node "$NS" --master_port "$SPORT" \
      -m mllm_annotator.train --config "$CONFIG" --run-dir "$RUN_DIR" "${EXTRA[@]}" 2>&1 | tee -a "$RUN_DIR/train.log" \
      | grep --line-buffered '^{"step"'
  stop_workers "$wpg"
  after=$(last_step)
  [ "$after" -ge "$STEPS" ] && break
  [ "$after" -le "$before" ] && [ "$attempt" -gt 1 ] && { say "ABORT: no progress since step $before"; exit 1; }
done
[ "$(last_step)" -ge "$STEPS" ] || { say "ABORT: training did not reach step $STEPS"; exit 1; }
say "reached step $STEPS"
