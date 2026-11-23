#!/usr/bin/env bash
set -euo pipefail

AGENT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT_ROOT="$(cd -P "$AGENT_DIR/.." && pwd)"
if [[ -x "$AGENT_ROOT/hands_on_llama_baseline/.venv/bin/python" ]]; then
  AGENT_PYTHON="$AGENT_ROOT/hands_on_llama_baseline/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  AGENT_PYTHON="$(command -v python3)"
else
  echo 'Python 3 실행 환경이 없습니다. 기존 모델 실행 환경을 확인해 주세요.' >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1

AGENT_COMMAND="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$AGENT_COMMAND" in
  test)
    cd "$AGENT_DIR"
    exec "$AGENT_PYTHON" -B -m unittest -v test_bridge test_service test_board_llm test_stt_service "$@"
    ;;
  audit)
    exec "$AGENT_PYTHON" -B "$AGENT_DIR/audit_contract.py" "$@"
    ;;
  serve|token)
    exec "$AGENT_PYTHON" -B "$AGENT_DIR/service.py" "$AGENT_COMMAND" "$@"
    ;;
  demo)
    exec "$AGENT_PYTHON" -B "$AGENT_DIR/demo_client.py" "$@"
    ;;
  *)
    echo '사용법: bash hands_on_agent_service/run.sh {test|audit|serve|token|demo} [옵션]' >&2
    echo '감사 예: bash hands_on_agent_service/run.sh audit --output hands_on_agent_service/artifacts/audit_001' >&2
    echo '규칙 시험: bash hands_on_agent_service/run.sh serve --rules-only' >&2
    exit 2
    ;;
esac
