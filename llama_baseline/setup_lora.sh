#!/bin/bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
TASK_PYTHON="$TASK_DIR/.venv/bin/python"
if [[ ! -x "$TASK_PYTHON" ]]; then
  printf '%s\n' '먼저 bash hands_on_llama_baseline/setup_env.sh 를 실행해 주세요.' >&2
  exit 1
fi
"$TASK_PYTHON" -m pip install --no-cache-dir --only-binary=:all: -r "$TASK_DIR/requirements-lora.txt"
"$TASK_PYTHON" -m pip check
"$TASK_PYTHON" -c 'import torch, transformers, peft; print("torch:", torch.__version__, "transformers:", transformers.__version__, "peft:", peft.__version__, "MPS:", torch.backends.mps.is_available())'
printf '%s\n' 'LoRA 환경 준비 완료. 다음: bash hands_on_llama_baseline/run.sh lora-prepare'
