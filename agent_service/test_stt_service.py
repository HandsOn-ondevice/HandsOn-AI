"""STT service checks with a fake recognizer: decoding, limits, auth. No models, loopback only."""
from __future__ import annotations

import io
import json
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
import wave

import numpy as np

import stt_service


def wav_bytes(seconds=1.0, rate=44100, channels=2, width=2):
    n = int(seconds * rate)
    tone = (np.sin(np.arange(n) * 2 * np.pi * 440 / rate) * 12000).astype(np.int16)
    frames = np.repeat(tone[:, None], channels, axis=1).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels); w.setsampwidth(width); w.setframerate(rate)
        w.writeframes(frames.tobytes() if width == 2 else frames.astype(np.int8).tobytes())
    return buf.getvalue()


class Fake:
    model = "fake"

    def __init__(self, parts=None):
        self.parts = [{"startSec": 0.1, "endSec": 0.9, "text": "전원 커넥터를 먼저 분리합니다"}] if parts is None else parts
        self.seen = None

    def transcribe(self, samples):
        self.seen = samples
        return self.parts


class FakeVoice:
    model = "fake-tts"
    sample_rate = 22050

    def __init__(self):
        self.said = []

    def synthesize(self, sentence):
        self.said.append(sentence)
        return np.full(int(0.5 * self.sample_rate), 0.1, np.float32)


class SpeakTests(unittest.TestCase):
    def test_sentences_are_split_and_joined_with_a_gap(self):
        voice = FakeVoice()
        audio, info = stt_service.speak(voice, "  측정을 시작합니다.  앱에서   확인해 주세요?  ")
        self.assertEqual(voice.said, ["측정을 시작합니다.", "앱에서 확인해 주세요?"])
        with wave.open(io.BytesIO(audio)) as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()), (1, 2, 22050))
            self.assertEqual(w.getnframes(), int(0.5 * 22050) * 2 + int(stt_service.TTS_GAP * 22050))
        self.assertEqual((info["sentences"], info["sampleRate"]), (2, 22050))

    def test_rejects_empty_and_long_text(self):
        for text, code in [("", "EMPTY_TEXT"), ("  ... ", "EMPTY_TEXT"), (None, "EMPTY_TEXT"), (3, "EMPTY_TEXT"),
                           ("가" * (stt_service.TTS_MAX_CHARS + 1), "TEXT_TOO_LONG")]:
            with self.assertRaises(stt_service.SttError) as caught:
                stt_service.speak(FakeVoice(), text)
            self.assertEqual(caught.exception.code, code)


class DecodeTests(unittest.TestCase):
    def test_wav_is_mono_16k_float(self):
        x = stt_service.decode(wav_bytes(1.0, 44100, 2), "audio/wav")
        self.assertEqual(x.dtype, np.float32)
        self.assertAlmostEqual(len(x) / stt_service.RATE, 1.0, places=2)
        self.assertLessEqual(float(np.abs(x).max()), 1.0)

    def test_rejects_bad_inputs(self):
        cases = [(b"not audio", "audio/wav", "INVALID_AUDIO"), (wav_bytes(), "text/plain", "UNSUPPORTED_AUDIO"),
                 (wav_bytes(width=1), "audio/wav", "UNSUPPORTED_AUDIO")]
        for data, mime, code in cases:
            with self.assertRaises(stt_service.SttError) as caught:
                stt_service.decode(data, mime)
            self.assertEqual(caught.exception.code, code)

    def test_m4a_without_decoder_says_what_to_install(self):
        with mock.patch.object(stt_service, "decoders", return_value=[]):
            with self.assertRaises(stt_service.SttError) as caught:
                stt_service.decode(b"\x00\x00\x00\x18ftypM4A ", "audio/m4a")
        self.assertEqual((caught.exception.status, caught.exception.code), (415, "DECODER_MISSING"))

    def test_run_joins_segments_and_reports_timing(self):
        fake = Fake([{"startSec": 0.0, "endSec": 1.0, "text": "첫 문장"}, {"startSec": 2.0, "endSec": 2.5, "text": "둘째"}])
        out = stt_service.run(fake, wav_bytes(3.0, 16000, 1), "audio/wav")
        self.assertEqual(out["text"], "첫 문장 둘째")
        self.assertEqual((out["durationSec"], out["speechSec"]), (3.0, 1.5))
        with self.assertRaises(stt_service.SttError) as caught:
            stt_service.run(Fake([]), wav_bytes(), "audio/wav")
        self.assertEqual(caught.exception.code, "NO_SPEECH")
        with mock.patch.object(stt_service, "MAX_SECONDS", 1):
            with self.assertRaises(stt_service.SttError) as caught:
                stt_service.run(Fake(), wav_bytes(2.0, 16000, 1), "audio/wav")
        self.assertEqual(caught.exception.code, "RECORDING_TOO_LONG")


class ServerTests(unittest.TestCase):
    token = "t" * 32

    def setUp(self):
        self.fake, self.voice = Fake(), FakeVoice()
        self.server = stt_service.make_server(self.fake, self.token, 0, synthesizer=self.voice)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown(); self.server.server_close()

    def post(self, data, token=None, mime="audio/wav"):
        req = urllib.request.Request(self.url + "/v1/stt/transcribe", data=data, method="POST",
                                     headers={"Content-Type": mime, "Authorization": "Bearer " + (token or self.token)})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as exc:
            return exc.code, json.load(exc)

    def test_transcribes_with_token_only(self):
        status, body = self.post(wav_bytes(), token="x" * 32)
        self.assertEqual((status, body["error"]["code"]), (401, "UNAUTHORIZED"))
        status, body = self.post(wav_bytes())
        self.assertEqual(status, 200)
        self.assertEqual(body["text"], "전원 커넥터를 먼저 분리합니다")
        self.assertEqual(len(self.fake.seen), stt_service.RATE)

    def test_errors_are_json_and_health_lists_decoders(self):
        status, body = self.post(b"", mime="audio/wav")
        self.assertEqual((status, body["error"]["code"]), (400, "EMPTY_RECORDING"))
        with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
            health = json.load(r)
        self.assertEqual(health["status"], "ok")
        self.assertIn("wav", health["decoders"])

    def say(self, body, token=None):
        req = urllib.request.Request(self.url + "/v1/tts/synthesize", data=body, method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + (token or self.token)})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, json.load(exc)

    def test_tts_returns_wav_with_token_only(self):
        status, _, body = self.say('{"text": "측정을 시작합니다."}'.encode(), token="x" * 32)
        self.assertEqual((status, body["error"]["code"]), (401, "UNAUTHORIZED"))
        status, headers, audio = self.say('{"text": "측정을 시작합니다."}'.encode())
        self.assertEqual((status, headers["Content-Type"]), (200, "audio/wav"))
        self.assertEqual(audio[:4] + audio[8:12], b"RIFFWAVE")
        self.assertEqual(float(headers["X-Duration-Sec"]), 0.5)
        for raw, code in [(b"not json", "INVALID_REQUEST"), (b"[1]", "INVALID_REQUEST"), (b'{"text": ""}', "EMPTY_TEXT")]:
            status, _, body = self.say(raw)
            self.assertEqual(body["error"]["code"], code)

    def test_tts_disabled_without_synthesizer(self):
        server = stt_service.make_server(self.fake, self.token, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request("http://127.0.0.1:%d/v1/tts/synthesize" % server.server_address[1],
                                         data=b'{"text": "x"}', method="POST",
                                         headers={"Authorization": "Bearer " + self.token})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(json.load(caught.exception)["error"]["code"], "TTS_DISABLED")
        finally:
            server.shutdown(); server.server_close()

    def test_server_stays_on_loopback_and_needs_long_token(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        with self.assertRaises(ValueError):
            stt_service.make_server(self.fake, "short", 0)


if __name__ == "__main__":
    unittest.main()
