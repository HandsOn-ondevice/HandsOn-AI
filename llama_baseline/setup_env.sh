#!/bin/bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
TASK_PYTHON="${HANDSON_PYTHON:-}"
if [[ -z "$TASK_PYTHON" ]]; then
  for task_candidate in python3.13 python3.12 python3; do
    if command -v "$task_candidate" >/dev/null 2>&1; then
      if "$task_candidate" -c 'import sys; sys.exit(0 if (3,12) <= sys.version_info[:2] <= (3,13) else 1)' 2>/dev/null; then
        TASK_PYTHON="$(command -v "$task_candidate")"
        break
      fi
    fi
  done
fi
if [[ -z "$TASK_PYTHON" ]]; then
  printf '%s\n' 'Python 3.12~3.13이 필요합니다. README의 Python 준비 항목을 확인해 주세요.' >&2
  exit 1
fi
"$TASK_PYTHON" -c 'import sys; assert (3,12) <= sys.version_info[:2] <= (3,13), "Python 3.12~3.13 필요"'
if [[ ! -x "$TASK_DIR/.venv/bin/python" ]]; then
  "$TASK_PYTHON" -m venv "$TASK_DIR/.venv"
fi
TASK_REQUIREMENTS="$TASK_DIR/requirements.txt"
if [[ -f "$TASK_DIR/requirements.lock.txt" ]]; then
  TASK_REQUIREMENTS="$TASK_DIR/requirements.lock.txt"
fi
"$TASK_DIR/.venv/bin/python" -m pip install --no-cache-dir --only-binary=:all: -r "$TASK_REQUIREMENTS"
"$TASK_DIR/.venv/bin/python" -m pip check
printf '%s\n' '환경 준비 완료. 다음: bash hands_on_llama_baseline/run.sh doctor'
