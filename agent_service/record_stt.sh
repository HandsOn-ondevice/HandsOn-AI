#!/bin/bash
# Record the 30 STT test sentences one by one on the board's USB mic.
# Usage: bash record_stt.sh [output_dir] [seconds]   (default ~/stt_rec, 4 seconds)
# Each sentence is shown; press Enter, speak it once, recording stops automatically.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HOME/stt_rec}"
SECS="${2:-4}"
DEV="plughw:CARD=Device,DEV=0"   # USB Audio Device (card name stays the same even if the number changes)
mkdir -p "$OUT"
arecord -L | grep -q "CARD=Device" || { echo "USB 오디오 장치를 찾지 못했습니다. arecord -l 로 확인하세요."; exit 1; }
tail -n +2 "$HERE/stt_sentences.csv" | while IFS=, read -r id text focus; do
  if [ -f "$OUT/$id.wav" ]; then echo "$id 이미 있음, 건너뜀 (다시 녹음하려면 파일을 지우세요)"; continue; fi
  echo
  echo "[$id] ($focus)  \"$text\""
  read -r -p "  Enter를 누르고 바로 한 번 말하세요... " < /dev/tty
  arecord -q -D "$DEV" -f S16_LE -r 16000 -c 1 -d "$SECS" "$OUT/$id.wav"
  echo "  저장: $OUT/$id.wav"
done
echo
echo "녹음 끝. 다음 명령으로 측정합니다:"
echo "  python3 $HERE/stt_eval.py --wav-dir $OUT --out $OUT/report.csv"
