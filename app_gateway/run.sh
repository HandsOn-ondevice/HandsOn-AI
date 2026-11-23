#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_PY="$TASK_DIR/../hands_on_llama_baseline/.venv/bin/python"
if [[ ! -x "$TASK_PY" ]]; then
  echo '기존 hands_on_llama_baseline/.venv 환경을 찾을 수 없습니다.' >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
case "${1:-serve}" in
  serve) shift || true; exec "$TASK_PY" "$TASK_DIR/server.py" "$@" ;;
  token) exec "$TASK_PY" -c 'import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from server import token_for; print(token_for(Path(sys.argv[1]) / "runtime"))' "$TASK_DIR" ;;
  test) exec "$TASK_PY" -m unittest discover -s "$TASK_DIR" -p 'test_*.py' -v ;;
  test-voice) exec node --test "$TASK_DIR/test_voice.cjs" "$TASK_DIR/test_voice_ui.cjs" ;;
  smoke) exec "$TASK_PY" "$TASK_DIR/smoke.py" ;;
  hybrid-smoke) exec "$TASK_PY" "$TASK_DIR/hybrid_smoke.py" ;;
  *) echo '사용법: bash hands_on_app_gateway/run.sh {serve [--manual-only]|token|test|test-voice|smoke|hybrid-smoke}' >&2; exit 2 ;;
esac
