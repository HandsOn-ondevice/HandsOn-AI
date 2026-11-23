#!/bin/bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
TASK_PYTHON="$TASK_DIR/.venv/bin/python"
if [[ ! -x "$TASK_PYTHON" ]]; then
  printf '%s\n' '전용 환경이 없습니다. 먼저 bash hands_on_llama_baseline/setup_env.sh 를 실행해 주세요.' >&2
  exit 1
fi
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_DISABLE_XET=1
export XDG_CACHE_HOME="$TASK_DIR/.cache"
export HF_HOME="$TASK_DIR/.cache/huggingface"
if [[ "${1:-}" == login ]]; then
  shift
  exec "$TASK_DIR/.venv/bin/hf" auth login "$@"
fi
if [[ "${1:-}" == dev-prepare ]]; then
  shift
  exec "$TASK_PYTHON" "$TASK_DIR/prepare_development.py" "$@"
fi
if [[ "${1:-}" == dev-compare ]]; then
  shift
  exec "$TASK_PYTHON" "$TASK_DIR/development.py" "$@"
fi
case "${1:-}" in
  v2-import|v2-evaluate)
    TASK_V2_COMMAND="${1#v2-}"
    shift
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    exec "$TASK_PYTHON" "$TASK_DIR/v2/local.py" "$TASK_V2_COMMAND" "$@"
    ;;
  colab-import|colab-evaluate)
    TASK_COLAB_COMMAND="${1#colab-}"
    shift
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    exec "$TASK_PYTHON" "$TASK_DIR/colab_local.py" "$TASK_COLAB_COMMAND" "$@"
    ;;
  lora-prepare|lora-smoke|lora-train|lora-evaluate)
    TASK_LORA_COMMAND="${1#lora-}"
    shift
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    exec "$TASK_PYTHON" "$TASK_DIR/lora.py" "$TASK_LORA_COMMAND" "$@"
    ;;
esac
exec "$TASK_PYTHON" "$TASK_DIR/baseline.py" "$@"
