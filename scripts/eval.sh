#!/usr/bin/env bash
# The paper's 10 benchmarks with protocol p1 (32 uniform frames, CoT prompt, rule-based scoring, failures count as wrong) on one
# HF checkpoint, one vLLM engine per GPU, then the case-insensitive recount. Rerunning resumes.
#   LMUData=/path/to/LMUData GPUS=0,1,2,3 bash scripts/eval.sh runs/qwen3vl_4b/ckpt/step_50_hf qwen3vl_4b_s50
# Results: results/p1/<name>/{results.json, <benchmark>/summary.json, <benchmark>/summary_ci.json}
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:?HF checkpoint directory}"
NAME="${2:?result name}"
GPUS="${GPUS:-0,1,2,3}"
OUT="${OUT:-results}"
: "${LMUData:?set LMUData to the VLMEvalKit dataset directory}"
export LMUData OMP_NUM_THREADS=4 P1_MAX_SEQS=16 P1_BATCH_BUNDLES=8 P1_DECODE_PROCS=4
BENCH="Video-MME Video-MME-v2 MLVU_MCQ LongVideoBench TempCompass_MCQ VSI-Bench Video-Holmes WorldSense QBench_Video_MCQ MVBench"
.venv-eval/bin/python -I eval/prep_mvbench.py
.venv-eval/bin/python -I eval/eval_p1.py --model "$MODEL" --name "$NAME" --gpus "$GPUS" --out "$OUT" --data $BENCH
.venv-eval/bin/python -I eval/rescore_ci.py "$OUT/p1/$NAME"
