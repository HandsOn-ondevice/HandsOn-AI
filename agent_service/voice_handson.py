"""HandsOn on-board voice loop: mic -> VAD -> STT -> proposal service (board LLM) -> TTS -> speaker.

VAD/STT/TTS follow the school-provided ~/voice/voice_agent.py (same models, same sherpa-onnx 1.13.8 settings).
The only change is the middle step: instead of reading raw LLM text aloud, the recognized sentence is
interpreted and its Korean guidance message is spoken. Nothing is executed: only proposals come back, and the
app must confirm them through the backend commands API.

Two ways to interpret:
  --backend URL  the HandsOn backend's POST /api/v1/sessions/{id}/voice/interpret for the unfinished session
                 (the backend sends that session to the board agent when HANDSON_AGENT_URL is set)
  (default)      the local proposal service (:8767) with a synthetic session snapshot, for testing only

Run on the board:
    python3 voice_handson.py --backend http://127.0.0.1:8080    # USB mic/speaker, real session
    python3 voice_handson.py                                    # synthetic session
    python3 voice_handson.py --wav ~/voice/check.wav --no-audio # file in, out_N.wav out
"""
import argparse
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np
import sherpa_onnx

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--wav", help="mono wav input instead of the microphone")
ap.add_argument("--no-audio", action="store_true", help="save speech to out_N.wav instead of playing")
ap.add_argument("--models", default=os.path.expanduser("~/voice/models"), help="school-provided model folder")
ap.add_argument("--device", default="USB Audio", help="audio device name substring (default: USB Audio)")
ap.add_argument("--port", type=int, default=8767)
ap.add_argument("--token-file", type=Path, default=HERE / "runtime/app_token.txt")
ap.add_argument("--snapshot", type=Path, default=HERE / "examples/session_running.json",
                help="synthetic session snapshot used without --backend")
ap.add_argument("--backend", help="HandsOn backend base URL, e.g. http://127.0.0.1:8080")
ap.add_argument("--session", help="backend session id (default: the most recent unfinished session)")
ap.add_argument("--operator-token", default=os.getenv("HANDSON_OPERATOR_TOKEN", "demo-operator-token"),
                help="backend operator token (default: $HANDSON_OPERATOR_TOKEN or the local demo token)")
args = ap.parse_args()
M = args.models
if not args.backend:
    TOKEN = args.token_file.read_text().strip()
    SESSION = json.loads(args.snapshot.read_text())

# ── VAD + STT (same as school voice_agent.py) ──
cfg = sherpa_onnx.VadModelConfig(); cfg.sample_rate = 16000
cfg.silero_vad.model = f"{M}/silero_vad.onnx"; cfg.silero_vad.threshold = 0.5
cfg.silero_vad.min_silence_duration = 0.5
cfg.silero_vad.min_speech_duration = 0.25
vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)
asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
    model=f"{M}/sense-voice/model.int8.onnx", tokens=f"{M}/sense-voice/tokens.txt",
    language="ko", use_itn=True, num_threads=4)
# ── TTS (same as school voice_agent.py) ──
tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
    model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(
            model=f"{M}/tts-ko/model.onnx", tokens=f"{M}/tts-ko/tokens.txt",
            lexicon="", data_dir=f"{M}/tts-ko/espeak-ng-data"),
        num_threads=2)))


def resample(x, src, dst):
    if src == dst: return x.astype(np.float32)
    n = int(round(len(x) * dst / src))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


DEV = None; IN_RATE = OUT_RATE = 16000
if not (args.wav and args.no_audio):
    import sounddevice as sd
    matches = [i for i, d in enumerate(sd.query_devices()) if args.device in d["name"]]
    if not matches: raise SystemExit(f"오디오 장치를 찾지 못했습니다: {args.device!r}")
    DEV = matches[0]
    info = sd.query_devices(DEV)
    native = int(info["default_samplerate"])
    for rate in (16000, native):
        try: sd.check_input_settings(device=DEV, samplerate=rate, channels=1, dtype="float32"); IN_RATE = rate; break
        except Exception: continue
    OUT_RATE = native
    print(f"[audio] {info['name']} in {IN_RATE}Hz / out {OUT_RATE}Hz")

_n = [0]; speaking = [False]


def speak(text):
    for part in [p.strip() for p in text.replace("?", "?.").split(".") if p.strip()]:
        if not any(c.isalpha() for c in part): continue
        t = time.time()
        a = tts.generate(part, sid=0, speed=1.0)
        pcm = np.asarray(a.samples, dtype="float32")
        if args.no_audio:
            _n[0] += 1; path = f"out_{_n[0]}.wav"
            with wave.open(path, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(a.sample_rate)
                w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes())
            print(f"   [tts] {part!r} -> {path} (합성 {time.time()-t:.2f}s, 길이 {len(pcm)/a.sample_rate:.2f}s)")
        else:
            speaking[0] = True                       # ignore mic while speaking (echo guard)
            sd.play(resample(pcm, a.sample_rate, OUT_RATE), OUT_RATE, device=DEV); sd.wait()
            speaking[0] = False


def backend_call(method, path, payload=None):
    req = urllib.request.Request(args.backend.rstrip("/") + path, method=method,
                                 data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + args.operator_token})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def active_session():
    if args.session:
        return args.session
    unfinished = [s for s in backend_call("GET", "/api/v1/sessions") if s.get("phase") not in {"completed", "cancelled"}]
    if not unfinished:
        return None
    return max(unfinished, key=lambda s: s.get("updatedAt") or s.get("createdAt") or "")["sessionId"]


def propose_backend(text):
    """Ask the backend to interpret against the real session. Returns the same shape handle() prints."""
    session_id = active_session()
    if session_id is None:
        return {"kind": "no_session", "message": "진행 중인 작업이 없습니다. 앱에서 작업을 먼저 시작해 주세요."}
    r = backend_call("POST", f"/api/v1/sessions/{session_id}/voice/interpret", {"text": text})
    if r.get("executed") is not False:
        raise RuntimeError("제안 전용 응답이 아닙니다.")
    agent = r.get("agent") or {}
    return {"kind": r.get("intent"), "message": r.get("speechText") or r.get("message", ""),
            "interpretation": {"source": agent.get("source") or r.get("modelVersion")},
            "workflowCommand": r.get("command"), "session": session_id,
            "fallback": r.get("agentFallback")}


def propose(text):
    if args.backend:
        return propose_backend(text)
    body = {"requestId": "voice-" + uuid.uuid4().hex, "expectedRevision": SESSION["revision"],
            "utterance": text, "session": SESSION}
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/agent/interpret",
                                 data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + TOKEN})
    try:
        with urllib.request.urlopen(req, timeout=30) as r: result = json.load(r)
    except urllib.error.HTTPError as exc:
        result = json.load(exc)
    if result.get("executionPerformed") is not False:
        raise RuntimeError("제안 전용 응답이 아닙니다.")
    return result


def handle(text, stt_s):
    if not text: return
    print(f"[stt] {text}  ({stt_s:.2f}s)")
    t = time.time()
    try:
        result = propose(text)
    except Exception as exc:
        print("[agent] 연결 실패:", type(exc).__name__); speak("명령 해석 서비스에 연결하지 못했어요. 앱에서 직접 선택해 주세요."); return
    agent_s = time.time() - t
    message = result.get("message") or (result.get("error") or {}).get("message", "")
    where = f" / 세션 {result['session']}" if result.get("session") else ""
    fallback = f" / AI 미사용({result['fallback']})" if result.get("fallback") else ""
    print(f"[agent] {result.get('kind')} / 경로 {result.get('interpretation', {}).get('source')}{where}{fallback} / 제안 "
          f"{json.dumps(result.get('workflowCommand'), ensure_ascii=False)}  ({agent_s:.2f}s)")
    print(f"[say] {message}")
    speak(message)


def feed(chunk):
    vad.accept_waveform(chunk)
    while not vad.empty():
        seg = vad.front.samples; vad.pop()
        t = time.time()
        st = asr.create_stream(); st.accept_waveform(16000, seg); asr.decode_stream(st)
        handle(st.result.text.strip(), time.time() - t)


if args.wav:
    with wave.open(args.wav) as w:
        sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        if w.getnchannels() > 1: x = x.reshape(-1, w.getnchannels())[:, 0]
    x = resample(x, sr, 16000)
    x = np.concatenate([np.zeros(16000, np.float32), x, np.zeros(16000, np.float32)])
    for i in range(0, len(x), 512): feed(x[i:i + 512])
    vad.flush(); feed(np.zeros(512, np.float32))
    raise SystemExit(0)

block = int(512 * IN_RATE / 16000)
print("[handson_voice] 듣는 중… 안내 음성이 끝난 뒤 말해 주세요. (Ctrl+C 종료)")
with sd.InputStream(device=DEV, samplerate=IN_RATE, channels=1, dtype="float32", blocksize=block) as mic:
    while True:
        chunk, _ = mic.read(block)
        if speaking[0]: continue
        feed(resample(chunk[:, 0], IN_RATE, 16000))
