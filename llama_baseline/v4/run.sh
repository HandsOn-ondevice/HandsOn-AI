#!/bin/bash
set -euo pipefail
TASK_V4_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
TASK_ROOT="$(dirname -- "$TASK_V4_DIR")"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec "$TASK_ROOT/.venv/bin/python" "$TASK_V4_DIR/local.py" "$@"
