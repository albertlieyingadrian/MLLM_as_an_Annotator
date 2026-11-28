#!/usr/bin/env bash
# Qwen3-VL-8B: the student on GPUs 0-3, two annotator workers on GPUs 4-7 (2 GPUs each), which also serve the
# self-teacher. Checkpoints: runs/qwen3vl_8b/ckpt/step_{10..50}_hf
cd "$(dirname "$0")/.."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True STUDENT_GPUS="${STUDENT_GPUS:-0,1,2,3}" \
  ANNOTATOR_GPUS="${ANNOTATOR_GPUS:-4,5,6,7}" bash scripts/train.sh configs/qwen3vl_8b.yaml runs/qwen3vl_8b "$@"
