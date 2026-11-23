"""Evaluate the board's llama-server (GGUF on Orange Pi CPU) with the exact Mac prompt and scorer.

The board only runs llama-server bound to 127.0.0.1:8770. Reach it through an SSH tunnel:
    ssh -N -L 18770:127.0.0.1:8770 orangepi@192.168.1.2
Prompt tokens are built on the Mac with the same tokenizer/chat template as the MPS evaluations, sent as
token ids, decoded with the same tokenizer, then scored by baseline.evaluate_cases. Latency is the
board-side llama-server timing (prompt + generation), not the network round trip.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import MODEL_DIR, ROOT, build_messages, digest, evaluate_cases, make_run_folder, now, read_json, write_json
from lora_data import PREPARED, read_jsonl, verify_prepared
from prepare_development import DEV


class BoardBackend:
    def __init__(self, url, max_new_tokens=192, max_input_tokens=4096, cache_prompt=False, grammar=None):
        from transformers import AutoTokenizer
        self.url, self.max_new_tokens, self.max_input_tokens = url.rstrip("/"), max_new_tokens, max_input_tokens
        self.cache_prompt = cache_prompt
        self.grammar = grammar
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
        self.props = self._get("/props")

    def _get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=30) as r: return json.load(r)

    def generate(self, messages):
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "get"): ids = ids["input_ids"]
        if len(ids) > self.max_input_tokens: raise ValueError("Input exceeds max tokens; no silent truncation")
        body = {"prompt": ids, "n_predict": self.max_new_tokens, "temperature": 0, "seed": 42, "top_k": 1,
                "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "cache_prompt": self.cache_prompt,
                "return_tokens": True, "stream": False}
        if self.grammar: body["grammar"] = self.grammar
        started = time.perf_counter()
        req = urllib.request.Request(self.url + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r: result = json.load(r)
        tokens = result.get("tokens") or []
        raw = self.tokenizer.decode(tokens, skip_special_tokens=True).strip() if tokens else result["content"].strip()
        t = result.get("timings", {})
        return {"raw_output": raw, "input_tokens": len(ids), "generated_tokens": len(tokens),
                "hit_max_new_tokens": len(tokens) >= self.max_new_tokens,
                "text_inference_ms": round(t.get("prompt_ms", 0) + t.get("predicted_ms", 0), 3),
                "round_trip_ms": round((time.perf_counter() - started) * 1000, 3),
                "board_prompt_ms": t.get("prompt_ms"), "board_predicted_ms": t.get("predicted_ms"),
                "board_prompt_tokens_evaluated": t.get("prompt_n"), "board_cached_tokens": t.get("cache_n")}

    def metadata(self):
        return {"backend": "llama-server on Orange Pi 5 Plus CPU via SSH tunnel", "url": self.url,
                "model_path": self.props.get("model_path"), "n_ctx": self.props.get("default_generation_settings", {}).get("n_ctx"),
                "build_info": self.props.get("build_info"), "do_sample": False, "seed": 42,
                "max_new_tokens": self.max_new_tokens, "cache_prompt": self.cache_prompt, "grammar": bool(self.grammar), "tokenizer": "Mac HF tokenizer + chat template (same as MPS eval)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke6", "24", "150"), default="smoke6")
    parser.add_argument("--url", default="http://127.0.0.1:18770")
    parser.add_argument("--label", default="v4_all_q8_0")
    parser.add_argument("--cache-prompt", action="store_true", help="Reuse the shared system-prompt KV cache between requests")
    parser.add_argument("--grammar", type=Path, help="GBNF file constraining output to the command contract")
    args = parser.parse_args()
    verify_prepared()
    if args.suite == "150":
        cases = [{"case_id": r["id"], "category": r["function"] + "/" + r["intent"],
                  "text": json.loads(r["messages"][1]["content"])["utterance"],
                  "context": json.loads(r["messages"][1]["content"])["context"],
                  "expected": json.loads(r["messages"][2]["content"])} for r in read_jsonl(PREPARED / "validation.jsonl")]
        case_path = PREPARED / "validation.jsonl"
    else:
        case_path = DEV / "development_24.json"
        cases = read_json(case_path)["cases"]
        if args.suite == "smoke6": cases = cases[:6]
    grammar = args.grammar.read_text(encoding="utf-8") if args.grammar else None
    backend = BoardBackend(args.url, cache_prompt=args.cache_prompt, grammar=grammar)
    if args.cache_prompt: args.label += "_cache"
    if grammar: args.label += "_grammar"
    output = make_run_folder(f"board_{args.label}_development_{args.suite}")
    metadata = {"started_at": now(), "backend": backend.metadata(), "suite": args.suite,
                "use": "development_only_not_final_test", "prompt_profile": "concise",
                "prompt_sha256": digest(PREPARED / "system_prompt.txt"), "case_file_sha256": digest(case_path),
                "fixed_evaluation_used": False}
    write_json(output / "run_config.json", metadata)
    summary = evaluate_cases(cases, (PREPARED / "system_prompt.txt").read_text(encoding="utf-8"),
                             read_json(ROOT / "data/reason_codes.json"), backend, output, metadata)
    print("Results:", output)
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
