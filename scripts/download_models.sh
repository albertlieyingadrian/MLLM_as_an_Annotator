#!/usr/bin/env bash
# Downloads the Qwen3-VL snapshots the configs pin into the Hugging Face cache (before training, so that the student
# ranks and the annotator workers do not download concurrently).
#   bash scripts/download_models.sh [4b] [8b]      (default: both)
set -euo pipefail
cd "$(dirname "$0")/.."
targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(4b 8b)
for t in "${targets[@]}"; do
  case "$t" in
    4b) repo=Qwen/Qwen3-VL-4B-Instruct; rev=ebb281ec70b05090aa6165b016eac8ec08e71b17 ;;
    8b) repo=Qwen/Qwen3-VL-8B-Instruct; rev=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b ;;
    *) echo "unknown model $t (4b | 8b)" >&2; exit 1 ;;
  esac
  .venv/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$repo', revision='$rev'))"
done
