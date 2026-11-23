#!/bin/bash
# Run ON THE BOARD (orangepi@192.168.1.2) after the tarball and GGUF are copied to ~/handson/deploy/incoming.
# Builds llama-server (pinned commit 9fba51d, CPU only) and starts it on 127.0.0.1:8770 with the v4 Q8_0 model.
# Does not touch system libraries, the existing HandsOn backend (:8080) or the rules-only service (:8767).
set -euo pipefail
DEPLOY="$HOME/handson/deploy"
REL="$DEPLOY/releases/v4-all-20261118-r1"
SRC="$DEPLOY/src/llama.cpp-9fba51d"
step="${1:-all}"

verify() {
  cd "$DEPLOY/incoming"
  echo "caa0144de35bff4868f83826dda9fc4a1cee2c5b0c517a4c6011283a382dad59  llama.cpp-9fba51d-source.tar.gz" | sha256sum -c -
  echo "160967704c014ef60d5ff8c109029ece2ef42973d1a1550f0b61c2b4e0758aec  handson-v4-all-q8_0.gguf" | sha256sum -c -
  mkdir -p "$REL/gguf" "$DEPLOY/results"
  [ -f "$REL/gguf/handson-v4-all-q8_0.gguf" ] || mv handson-v4-all-q8_0.gguf "$REL/gguf/"
}

build() {
  command -v cmake >/dev/null || { echo "cmake missing: run 'sudo apt-get install -y cmake' first"; exit 3; }
  if [ ! -d "$SRC" ]; then
    mkdir -p "$DEPLOY/src/tmp" && tar xzf "$DEPLOY/incoming/llama.cpp-9fba51d-source.tar.gz" -C "$DEPLOY/src/tmp"
    mv "$DEPLOY/src/tmp/llama.cpp" "$SRC" && rmdir "$DEPLOY/src/tmp"
  fi
  cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF
  cmake --build "$SRC/build" --target llama-server -j "$(nproc)"
  "$SRC/build/bin/llama-server" --version 2>&1 | head -3
}

serve() {
  pkill -f "llama-server.*--port 8770" || true
  # 4 threads = the four Cortex-A76 big cores; context 5120 matches the pinned generation settings.
  nohup "$SRC/build/bin/llama-server" -m "$REL/gguf/handson-v4-all-q8_0.gguf" --host 127.0.0.1 --port 8770 \
      -c 5120 -t 4 --seed 42 --no-webui > "$DEPLOY/results/llama-server-8770.log" 2>&1 &
  for i in $(seq 1 60); do curl -sf 127.0.0.1:8770/health >/dev/null && break; sleep 1; done
  curl -s 127.0.0.1:8770/health; echo
  ps -o pid,rss,cmd -C llama-server
}

case "$step" in
  verify) verify ;; build) build ;; serve) serve ;;
  all) verify; build; serve ;;
  *) echo "usage: $0 [verify|build|serve|all]"; exit 2 ;;
esac
