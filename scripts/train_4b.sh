#!/usr/bin/env bash
# Qwen3-VL-4B: the student on GPUs 0-3, the annotator worker on GPU 4.
# Checkpoints: runs/qwen3vl_4b/ckpt/step_{10..50}_hf
cd "$(dirname "$0")/.."
STUDENT_GPUS="${STUDENT_GPUS:-0,1,2,3}" ANNOTATOR_GPUS="${ANNOTATOR_GPUS:-4}" \
  bash scripts/train.sh configs/qwen3vl_4b.yaml runs/qwen3vl_4b "$@"
