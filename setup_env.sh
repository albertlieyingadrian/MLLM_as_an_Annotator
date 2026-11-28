#!/usr/bin/env bash
# Creates the environments with uv (https://docs.astral.sh/uv/), pinned to the versions of the reported runs:
#   .venv          student training (mllm_annotator.train)             requirements/train.txt   Python 3.11, CUDA 12.8
#   .venv-worker   annotator workers (mllm_annotator.annotator_worker)  requirements/worker.txt  Python 3.12, CUDA 13.0
#   .venv-eval     evaluation (eval/eval_p1.py) + VLMEvalKit 3c192143   requirements/eval.txt    Python 3.11, CUDA 12.8
#   bash setup_env.sh                 # all three
#   bash setup_env.sh train worker    # only these
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "uv is required: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
VLMEVALKIT_COMMIT=3c192143007e4eb3f5c1a36558a4f8c1451980cb
targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(train worker eval)

mk() {  # venv python requirements
  [ -x "$1/bin/python" ] || uv venv --python "$2" "$1"
  uv pip install --python "$1/bin/python" --index-strategy unsafe-best-match -r "$3"
}

for t in "${targets[@]}"; do
  case "$t" in
    train)
      mk .venv 3.11 requirements/train.txt
      .venv/bin/python -c "import torch, transformers, deepspeed, flash_attn, bitsandbytes, decord; \
print('train env:', torch.__version__, transformers.__version__, deepspeed.__version__, flash_attn.__version__)" ;;
    worker)
      mk .venv-worker 3.12 requirements/worker.txt
      .venv-worker/bin/python -c "import torch, transformers, peft; \
print('worker env:', torch.__version__, transformers.__version__, peft.__version__)" ;;
    eval)
      [ -d third_party/VLMEvalKit ] || git clone https://github.com/open-compass/VLMEvalKit.git third_party/VLMEvalKit
      git -C third_party/VLMEvalKit checkout -q "$VLMEVALKIT_COMMIT"
      mk .venv-eval 3.11 requirements/eval.txt
      uv pip install --python .venv-eval/bin/python --no-deps -e third_party/VLMEvalKit
      .venv-eval/bin/python -c "import torch, vllm, transformers, vlmeval; \
print('eval env:', torch.__version__, vllm.__version__, transformers.__version__)" ;;
    *) echo "unknown environment $t (train | worker | eval)" >&2; exit 1 ;;
  esac
done
