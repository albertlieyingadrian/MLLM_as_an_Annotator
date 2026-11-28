#!/usr/bin/env bash
# Qwen3-VL-4B on 4 GPUs: the student on GPUs 0-2, the annotator worker on GPU 3.
# Checkpoints: runs/qwen3vl_4b_4gpu/ckpt/step_{10..50}_hf
cd "$(dirname "$0")/.."
STUDENT_GPUS="${STUDENT_GPUS:-0,1,2}" ANNOTATOR_GPUS="${ANNOTATOR_GPUS:-3}" \
  bash scripts/train.sh configs/qwen3vl_4b_4gpu.yaml runs/qwen3vl_4b_4gpu "$@"
