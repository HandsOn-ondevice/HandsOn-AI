"""Board llama-server backend checks with a stub server. No model, no network beyond 127.0.0.1."""
from __future__ import annotations

import datetime
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

import board_llm
import service

PROMPT = Path(__file__).resolve().parent.parent / "hands_on_llama_baseline/lora_data/system_prompt.txt"


class Stub(BaseHTTPRequestHandler):
    model = "/x/releases/v4/gguf/" + board_llm.MODEL_FILE
    reply = {"content": '{"type":"command","function":"step_control","arguments":{"action":"complete"},"reason":null,"question":null}',
             "tokens_predicted": 25, "tokens_evaluated": 520, "stop_type": "eos", "timings": {"cache_n": 425}}
    last = None

    def log_message(self, *args):
        pass

    def _send(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        self._send({"status": "ok"} if self.path == "/health" else
                   {"model_path": Stub.model, "default_generation_settings": {"n_ctx": 5120}})

    def do_POST(self):
        Stub.last = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send(Stub.reply)


class BoardLlmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = "http://127.0.0.1:%d" % cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close()

    def setUp(self):
        Stub.model = "/x/releases/v4/gguf/" + board_llm.MODEL_FILE
        Stub.reply = dict(BoardLlmTest.reply_ok)

    reply_ok = dict(Stub.reply)

    def test_prompt_matches_llama32_template(self):
        text = board_llm.chat_prompt(" sys\n", "user ", datetime.date(2026, 11, 18))
        self.assertEqual(text, "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: "
                         "December 2023\nToday Date: 18 Nov 2026\n\nsys<|eot_id|><|start_header_id|>user<|end_header_id|>"
                         "\n\nuser<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")

    def test_interpret_greedy_cached_request(self):
        backend = board_llm.BoardLlama(self.url, PROMPT)
        result = backend.interpret("현재 단계 완료했어", {"session_state": "running"})
        self.assertIn('"complete"', result["raw_output"])
        self.assertFalse(result["hit_max_new_tokens"])
        sent = Stub.last
        self.assertEqual((sent["temperature"], sent["top_k"], sent["n_predict"], sent["cache_prompt"]), (0, 1, 192, True))
        self.assertIn('"utterance": "현재 단계 완료했어"', sent["prompt"])
        self.assertTrue(sent["grammar"].lstrip().startswith("#") and "root     ::=" in sent["grammar"])
        self.assertEqual(len(backend.metadata()["grammar_sha256"]), 64)
        self.assertTrue(backend.metadata()["actual_llm"])

    def test_rejects_wrong_model(self):
        Stub.model = "/x/other.gguf"
        with self.assertRaises(RuntimeError):
            board_llm.BoardLlama(self.url, PROMPT)

    def test_rejects_truncated_output(self):
        backend = board_llm.BoardLlama(self.url, PROMPT)
        Stub.reply = {**self.reply_ok, "tokens_predicted": 192, "stop_type": "limit"}
        with self.assertRaises(RuntimeError):
            backend.interpret("x", {})

    def test_rejects_remote_url_and_bad_prompt(self):
        with self.assertRaises(ValueError):
            board_llm.BoardLlama("http://192.168.1.2:8770", PROMPT)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            handle.write("other prompt")
        with self.assertRaises(ValueError):
            board_llm.BoardLlama(self.url, handle.name)
        Path(handle.name).unlink()

    def test_service_health_reports_board_mode(self):
        backend = board_llm.BoardLlama(self.url, PROMPT)
        server = service.make_server(backend, "t" * 32, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % server.server_address[1], timeout=5) as r:
                health = json.load(r)
            self.assertEqual((health["mode"], health["actual_llm"], health["executionPerformed"]), ("board_llm", True, False))
        finally:
            server.shutdown(); server.server_close()


if __name__ == "__main__":
    unittest.main()
