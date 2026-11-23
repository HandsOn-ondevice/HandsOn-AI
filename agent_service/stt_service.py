"""Board speech-to-text service for HandsOn recordings (127.0.0.1:8768, token protected).

Uses the MAUM.AI course models in ~/voice/models (silero VAD + SenseVoice int8, sherpa-onnx 1.13.8),
the same settings as voice_handson.py. Long recordings are cut into speech segments by the VAD and each
segment is recognized, so an expert's multi-minute explanation becomes one transcript.

    POST /v1/stt/transcribe   body = audio bytes, Content-Type audio/wav | audio/mp4 | audio/m4a | audio/webm
    GET  /health

WAV (PCM 16-bit) needs nothing extra. M4A/MP4/WebM need a decoder on the board: the PyAV package
(python3 -m pip install --user av) or the ffmpeg program. Without one those formats get 415.

Run on the board:
    python3 stt_service.py serve                    # uses runtime/app_token.txt, same token as the agent
    python3 stt_service.py file ~/stt_rec/S07.wav   # one-off check without HTTP
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 16000
MAX_BYTES = 25 * 1024 * 1024        # same limit as the backend upload
MAX_SECONDS = 15 * 60
PAD = int(0.3 * RATE)                # VAD cuts tight; the first syllable was lost without margin
COMPRESSED = {"audio/mp4", "audio/m4a", "audio/x-m4a", "audio/webm"}
WAV = {"audio/wav", "audio/x-wav", "audio/wave"}


class SttError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _resample(x, src):
    if src == RATE or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * RATE / src))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def _decode_wav(data):
    try:
        with wave.open(io.BytesIO(data)) as w:
            rate, channels, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise SttError(415, "INVALID_AUDIO", "WAV 파일을 읽을 수 없습니다.") from exc
    if width != 2:
        raise SttError(415, "UNSUPPORTED_AUDIO", "WAV는 16비트 PCM만 지원합니다.")
    x = np.frombuffer(frames, np.int16).astype(np.float32) / 32768
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return _resample(x, rate)


def _decode_with_av(data):
    import av  # optional dependency
    out = []
    with av.open(io.BytesIO(data)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise SttError(415, "INVALID_AUDIO", "오디오 트랙이 없습니다.")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        for frame in container.decode(stream):
            for f in resampler.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    return (np.concatenate(out).astype(np.float32) / 32768) if out else np.zeros(0, np.float32)


def _decode_with_ffmpeg(data, ffmpeg):
    r = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
                        "-ar", str(RATE), "pipe:1"], input=data, capture_output=True, timeout=120)
    if r.returncode != 0:
        raise SttError(415, "INVALID_AUDIO", "오디오를 변환할 수 없습니다.")
    return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768


def decoders():
    names = []
    try:
        import av  # noqa: F401
        names.append("pyav")
    except ImportError:
        pass
    if shutil.which("ffmpeg"):
        names.append("ffmpeg")
    return names


def decode(data, mime):
    """Return mono float32 samples at 16 kHz."""
    mime = (mime or "").split(";")[0].strip().lower()
    is_wav = data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    if mime in WAV or (not mime and is_wav):
        if not is_wav:
            raise SttError(415, "INVALID_AUDIO", "WAV 서명이 없습니다.")
        return _decode_wav(data)
    if mime not in COMPRESSED:
        raise SttError(415, "UNSUPPORTED_AUDIO", "WAV·M4A·WebM 오디오를 사용하세요.")
    available = decoders()
    if "pyav" in available:
        try:
            return _decode_with_av(data)
        except SttError:
            raise
        except Exception as exc:
            raise SttError(415, "INVALID_AUDIO", "오디오를 변환할 수 없습니다.") from exc
    if "ffmpeg" in available:
        return _decode_with_ffmpeg(data, shutil.which("ffmpeg"))
    raise SttError(415, "DECODER_MISSING",
                   "보드에 M4A·WebM 디코더가 없습니다. PyAV(pip install --user av) 또는 ffmpeg를 설치하세요.")


class Transcriber:
    """VAD-segmented SenseVoice recognition with the course models."""

    model = "sense-voice-int8 + silero-vad (MAUM.AI course models)"

    def __init__(self, models):
        import sherpa_onnx
        self._sherpa = sherpa_onnx
        self.models = models
        self.asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=f"{models}/sense-voice/model.int8.onnx", tokens=f"{models}/sense-voice/tokens.txt",
            language="ko", use_itn=True, num_threads=4)

    def _vad(self):
        cfg = self._sherpa.VadModelConfig(); cfg.sample_rate = RATE
        cfg.silero_vad.model = f"{self.models}/silero_vad.onnx"; cfg.silero_vad.threshold = 0.5
        cfg.silero_vad.min_silence_duration = 0.5
        cfg.silero_vad.min_speech_duration = 0.25
        cfg.silero_vad.max_speech_duration = 20
        return self._sherpa.VoiceActivityDetector(cfg, buffer_size_in_seconds=MAX_SECONDS + 60)

    def segments(self, samples):
        """Speech spans as (start, samples) with PAD margin taken from the original audio."""
        vad, spans = self._vad(), []
        padded = np.concatenate([samples, np.zeros(RATE, np.float32)])
        for i in range(0, len(padded), 512):
            vad.accept_waveform(padded[i:i + 512])
            while not vad.empty():
                spans.append((vad.front.start, len(vad.front.samples))); vad.pop()
        vad.flush()
        while not vad.empty():
            spans.append((vad.front.start, len(vad.front.samples))); vad.pop()
        found = []
        for start, length in spans:
            a, b = max(0, start - PAD), min(len(samples), start + length + PAD)
            if b > a:
                found.append((a, samples[a:b]))
        return found

    def transcribe(self, samples):
        parts = []
        for start, seg in self.segments(samples):
            st = self.asr.create_stream(); st.accept_waveform(RATE, seg); self.asr.decode_stream(st)
            text = st.result.text.strip()
            if text:
                parts.append({"startSec": round(start / RATE, 2), "endSec": round((start + len(seg)) / RATE, 2), "text": text})
        return parts


def run(transcriber, data, mime):
    if not data:
        raise SttError(400, "EMPTY_RECORDING", "빈 오디오입니다.")
    if len(data) > MAX_BYTES:
        raise SttError(413, "UPLOAD_TOO_LARGE", "오디오는 25MiB 이하여야 합니다.")
    t = time.time()
    samples = decode(data, mime)
    duration = len(samples) / RATE
    if duration > MAX_SECONDS:
        raise SttError(413, "RECORDING_TOO_LONG", f"녹음은 {MAX_SECONDS // 60}분 이하여야 합니다.")
    decoded = time.time()
    parts = transcriber.transcribe(samples)
    if not parts:
        raise SttError(422, "NO_SPEECH", "녹음에서 말소리를 찾지 못했습니다.")
    return {"text": " ".join(p["text"] for p in parts), "segments": parts, "durationSec": round(duration, 2),
            "speechSec": round(sum(p["endSec"] - p["startSec"] for p in parts), 2), "model": transcriber.model,
            "decodeSec": round(decoded - t, 2), "sttSec": round(time.time() - decoded, 2)}


def make_server(transcriber, token, port=8768, host="127.0.0.1"):
    if len(token) < 16:
        raise ValueError("token too short")
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "HandsOnStt"
        sys_version = ""

        def log_message(self, fmt, *args):
            sys.stderr.write("[stt] %s\n" % (fmt % args))

        def _send(self, status, body):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status, code, message):
            self._send(status, {"error": {"code": code, "message": message}})

        def do_GET(self):
            if self.path != "/health":
                return self._error(404, "NOT_FOUND", "없는 경로입니다.")
            self._send(200, {"status": "ok", "service": "hands_on_stt", "model": transcriber.model,
                             "decoders": ["wav", *decoders()], "busy": lock.locked()})

        def do_POST(self):
            if self.path != "/v1/stt/transcribe":
                return self._error(404, "NOT_FOUND", "없는 경로입니다.")
            if self.headers.get("Authorization") != "Bearer " + token:
                return self._error(401, "UNAUTHORIZED", "인증 토큰이 필요합니다.")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._error(400, "INVALID_REQUEST", "Content-Length가 필요합니다.")
            if length > MAX_BYTES:
                return self._error(413, "UPLOAD_TOO_LARGE", "오디오는 25MiB 이하여야 합니다.")
            data = self.rfile.read(length)
            if not lock.acquire(blocking=False):
                return self._error(503, "STT_BUSY", "다른 녹음을 변환하고 있습니다. 잠시 뒤 다시 요청하세요.")
            try:
                self._send(200, run(transcriber, data, self.headers.get("Content-Type", "")))
            except SttError as exc:
                self._error(exc.status, exc.code, exc.message)
            except Exception as exc:  # never leak internals to the caller
                sys.stderr.write(f"[stt] error {type(exc).__name__}: {exc}\n")
                self._error(500, "STT_FAILED", "음성 인식 중 오류가 발생했습니다.")
            finally:
                lock.release()

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=os.path.expanduser("~/voice/models"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve"); s.add_argument("--port", type=int, default=8768)
    s.add_argument("--token-file", type=Path, default=HERE / "runtime/app_token.txt")
    f = sub.add_parser("file"); f.add_argument("path", type=Path); f.add_argument("--mime", default="")
    args = ap.parse_args(argv)
    transcriber = Transcriber(args.models)
    if args.cmd == "file":
        mime = args.mime or ("audio/wav" if args.path.suffix.lower() == ".wav" else "audio/mp4")
        print(json.dumps(run(transcriber, args.path.read_bytes(), mime), ensure_ascii=False, indent=1))
        return 0
    token = args.token_file.read_text(encoding="utf-8").strip()
    server = make_server(transcriber, token, args.port)
    print(f"[stt] listening on 127.0.0.1:{args.port} decoders={['wav', *decoders()]}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
