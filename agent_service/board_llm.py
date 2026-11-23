"""On-board LLM backend: calls the local llama-server (GGUF, CPU) for the proposal service.

Standard library only (runs on the board's Python 3.10). Same contract as hands_on_app_gateway/backend.py V2:
interpret(text, context) -> {"raw_output", "input_tokens", "generated_tokens", "hit_max_new_tokens", ...}.
- The prompt string reproduces the Llama 3.2 chat template used on the Mac (contents trimmed, today's date),
  verified token-for-token against the Mac tokenizer.
- Greedy decoding, 192 new tokens, prompt KV cache reused for the shared system prompt.
- Output constrained by command_grammar.gbnf (same rules as contract.py), so malformed JSON cannot occur.
- No silent fallback: startup fails if the server/model/prompt cannot be verified; a late, truncated or
  failed call raises and the bridge returns recovery_required.
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.request

PROMPT_SHA = "a7db1f3698c37f28351a0f0102d39edb3853567241daa48e4e3059f1ed84c46c"
MODEL_FILE = "handson-v4-all-q8_0.gguf"
MODEL_LABEL = "HandsOn v4 all-linear LoRA merged into Llama-3.2-1B-Instruct, GGUF Q8_0"
LATE_SECONDS = 20
MAX_NEW_TOKENS = 192
GRAMMAR_PATH = Path(__file__).resolve().parent / "command_grammar.gbnf"


def chat_prompt(system: str, user: str, today: datetime.date | None = None) -> str:
    date = (today or datetime.date.today()).strftime("%d %b %Y")
    return ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "Cutting Knowledge Date: December 2023\nToday Date: " + date + "\n\n" + system.strip() +
            "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" + user.strip() +
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


class BoardLlama:
    def __init__(self, url: str, prompt_path: Path | str, grammar_path: Path | str = GRAMMAR_PATH):
        self.url = url.rstrip("/")
        if not self.url.startswith("http://127.0.0.1:"):
            raise ValueError("Board LLM must be a local llama-server on 127.0.0.1")
        raw = Path(prompt_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != PROMPT_SHA:
            raise ValueError("System prompt checksum mismatch")
        self.prompt = raw.decode("utf-8")
        grammar = Path(grammar_path).read_bytes()
        if b"root" not in grammar:
            raise ValueError("Command grammar file is invalid")
        self.grammar = grammar.decode("utf-8")
        self.grammar_sha256 = hashlib.sha256(grammar).hexdigest()
        if self._get("/health").get("status") != "ok":
            raise RuntimeError("llama-server is not ready")
        props = self._get("/props")
        model_path = str(props.get("model_path", ""))
        if not model_path.endswith(MODEL_FILE):
            raise RuntimeError("Unexpected model loaded in llama-server")
        self.model_path = model_path
        self.n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        self.lock = threading.Lock()

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=5) as response:
            return json.load(response)

    def metadata(self) -> dict:
        return {"mode": "board_llm", "actual_llm": True, "device": "Orange Pi 5 Plus CPU (llama.cpp)",
                "model": MODEL_LABEL, "model_file": Path(self.model_path).name, "n_ctx": self.n_ctx,
                "prompt_sha256": PROMPT_SHA, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS,
                "prompt_cache": True, "grammar_sha256": self.grammar_sha256, "maum_ai_model": False, "training_performed": False}

    def interpret(self, text: str, context: dict) -> dict:
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("AI_BUSY")
        try:
            user = json.dumps({"context": context, "utterance": text}, ensure_ascii=False)
            body = {"prompt": chat_prompt(self.prompt, user), "n_predict": MAX_NEW_TOKENS, "temperature": 0,
                    "top_k": 1, "seed": 42, "repeat_penalty": 1.0, "presence_penalty": 0.0,
                    "frequency_penalty": 0.0, "cache_prompt": True, "grammar": self.grammar, "stream": False}
            started = time.monotonic()
            request = urllib.request.Request(self.url + "/completion", data=json.dumps(body).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=LATE_SECONDS + 5) as response:
                result = json.load(response)
            elapsed = time.monotonic() - started
            generated = int(result.get("tokens_predicted") or 0)
            truncated = generated >= MAX_NEW_TOKENS or result.get("stop_type") == "limit"
            if elapsed > LATE_SECONDS or truncated:
                raise RuntimeError("AI_LATE_OR_TRUNCATED")
            timings = result.get("timings") or {}
            return {"raw_output": str(result.get("content", "")).strip(),
                    "input_tokens": result.get("tokens_evaluated"), "generated_tokens": generated,
                    "hit_max_new_tokens": truncated, "text_inference_ms": round(elapsed * 1000, 1),
                    "cached_tokens": timings.get("cache_n")}
        finally:
            self.lock.release()
