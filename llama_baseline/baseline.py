"""Real, local Llama 3.2 1B pre-finetuning evaluation; no rule fallback or execution."""
import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

from contract import score

ROOT = Path(__file__).resolve().parent
MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
MODEL_DIR = ROOT / "models/Llama-3.2-1B-Instruct"
RESULTS = ROOT / "results"
WEIGHT_PATTERNS = ["model*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
                   "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "LICENSE.txt", "LICENSE", "USE_POLICY.md"]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_error(exc):
    return re.sub(r"hf_[A-Za-z0-9]+", "[REDACTED]", type(exc).__name__ + ": " + str(exc))[:1800]


def command_value(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def check_frozen_data():
    manifest = read_json(ROOT / "data/manifest.json")
    for filename, sha in manifest["files"].items():
        if digest(ROOT / "data" / filename) != sha:
            raise ValueError("Frozen evaluation/prompt changed: " + filename)
    return manifest


def build_messages(text, context, system_prompt):
    # expected, source_id and category are intentionally not accepted here.
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps({"context": context, "utterance": text}, ensure_ascii=False)}]


def doctor(smoke_model=False):
    from huggingface_hub import get_token
    import torch
    free = shutil.disk_usage(ROOT).free
    memory = command_value(["sysctl", "-n", "hw.memsize"])
    report = {"checked_at": now(), "time_zone_for_user": "Asia/Seoul", "os": platform.mac_ver()[0],
              "architecture": platform.machine(), "chip": command_value(["sysctl", "-n", "machdep.cpu.brand_string"]),
              "memory_gib": round(int(memory) / 2**30, 2) if memory and memory.isdigit() else None,
              "cpu_cores": os.cpu_count(), "free_disk_gib": round(free / 2**30, 2),
              "python": platform.python_version(), "python_executable": sys.executable,
              "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "huggingface_hub", "safetensors")},
              "mps_built": torch.backends.mps.is_built(), "mps_available": torch.backends.mps.is_available(),
              "hf_token_present": bool(get_token()), "official_model_downloaded": (MODEL_DIR / "download_manifest.json").exists(),
              "pretrained_model_evaluated": False, "training_performed": False, "tensor_test": None,
              "synthetic_llama_smoke_test": None}
    device = "mps" if report["mps_available"] else "cpu"
    try:
        tensor = torch.arange(6, device=device, dtype=torch.float32).sum()
        if device == "mps":
            torch.mps.synchronize()
        report["tensor_test"] = {"device": device, "sum": tensor.item(), "passed": tensor.item() == 15}
    except Exception as exc:
        report["tensor_test"] = {"device": device, "passed": False, "error": safe_error(exc)}
    if smoke_model:
        try:
            from transformers import LlamaConfig, LlamaForCausalLM
            torch.manual_seed(42)
            config = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                 num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                 bos_token_id=1, eos_token_id=2, pad_token_id=0)
            config._attn_implementation = "eager"
            model = LlamaForCausalLM(config).to(device).eval()
            with torch.inference_mode():
                output = model(torch.tensor([[1, 4, 5]], device=device)).logits
            report["synthetic_llama_smoke_test"] = {"device": device, "passed": list(output.shape) == [1, 3, 32],
                  "random_weights": True, "official_pretrained_weights_used": False,
                  "meaning": "Checks Transformers Llama execution only; not a pretrained-model evaluation"}
            del model, output
        except Exception as exc:
            report["synthetic_llama_smoke_test"] = {"passed": False, "error": safe_error(exc)}
    write_json(RESULTS / "environment_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["tensor_test"]["passed"] and (not smoke_model or report["synthetic_llama_smoke_test"]["passed"]) else 1


def check_access():
    from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_url
    token = get_token()
    report = {"checked_at": now(), "repo_id": MODEL_ID, "hf_token_present": bool(token),
              "access_granted": False, "weights_downloaded": False, "terms_accepted_by_tool": False}
    try:
        metadata = get_hf_file_metadata(hf_hub_url(MODEL_ID, "config.json"), token=token or False, timeout=15)
        report.update(access_granted=True, resolved_revision=metadata.commit_hash, status="accessible")
    except Exception as exc:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        report.update(http_status=status,
                      status="user_login_or_model_approval_required" if status in {401, 403} else "network_or_access_error",
                      error_type=type(exc).__name__)
        # Avoid printing response headers, identities, tokens or signed URLs.
        report["next_step"] = "Open the official model page, complete access approval yourself, then run: bash hands_on_llama_baseline/run.sh login"
    write_json(RESULTS / "access_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def download_model():
    from huggingface_hub import HfApi, get_token, snapshot_download
    access = check_access()
    if not access["access_granted"]:
        return 3
    if shutil.disk_usage(ROOT).free < 6 * 2**30:
        raise RuntimeError("Need at least 6 GiB of free disk space before downloading")
    token = get_token() or False
    info = HfApi().model_info(MODEL_ID, revision=access["resolved_revision"], files_metadata=True, token=token)
    print("Downloading official safetensors only; no original/*.pth duplicate. Revision:", info.sha, flush=True)
    snapshot_download(MODEL_ID, revision=info.sha, local_dir=MODEL_DIR, allow_patterns=WEIGHT_PATTERNS,
                      token=token, max_workers=2)
    files = [path for path in MODEL_DIR.iterdir() if path.is_file() and path.name != "download_manifest.json"]
    weights = list(MODEL_DIR.glob("model*.safetensors"))
    if not weights or not (MODEL_DIR / "config.json").exists() or not (MODEL_DIR / "tokenizer.json").exists():
        raise RuntimeError("Official model download is incomplete")
    manifest = {"repo_id": MODEL_ID, "revision": info.sha, "downloaded_at": now(),
                "source": "official_huggingface_repository", "fine_tuned_by_team": False,
                "files": {path.name: path.stat().st_size for path in sorted(files)}}
    write_json(MODEL_DIR / "download_manifest.json", manifest)
    print("Download complete:", MODEL_DIR)
    return 0


class LlamaBackend:
    """No network, no rules, no fallback, and no calls to any app/device."""
    def __init__(self, device="auto", max_new_tokens=192, max_input_tokens=4096):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        manifest_path = MODEL_DIR / "download_manifest.json"
        if not manifest_path.exists():
            raise RuntimeError("Official model not downloaded. Complete approval/login, then run: bash hands_on_llama_baseline/run.sh download")
        self.manifest = read_json(manifest_path)
        if self.manifest.get("repo_id") != MODEL_ID or self.manifest.get("fine_tuned_by_team") is not False:
            raise RuntimeError("Not a verified official pre-finetuning model directory")
        for name, size in self.manifest["files"].items():
            path = MODEL_DIR / name
            if not path.is_file() or path.stat().st_size != size:
                raise RuntimeError("Downloaded file is missing or changed: " + name)
        self.torch = torch
        self.device = "mps" if device == "auto" and torch.backends.mps.is_available() else ("cpu" if device == "auto" else device)
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable; explicitly choose --device cpu if required")
        self.dtype = torch.float16 if self.device == "mps" else torch.float32
        self.max_new_tokens, self.max_input_tokens = max_new_tokens, max_input_tokens
        torch.manual_seed(42)
        started = time.perf_counter()
        print("Loading real official Llama locally on " + self.device + " ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True,
                     trust_remote_code=False, use_safetensors=True, dtype=self.dtype, attn_implementation="eager")
        self.model.to(self.device).eval()
        self.load_ms = round((time.perf_counter() - started) * 1000, 3)
        self.generation_config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                use_cache=True, bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id)

    def generate(self, messages):
        self._sync()
        started = time.perf_counter()
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt")
        input_tokens = inputs["input_ids"].shape[-1]
        if input_tokens > self.max_input_tokens:
            raise ValueError(f"Input has {input_tokens} tokens; exceeds {self.max_input_tokens}. No silent truncation.")
        inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, generation_config=self.generation_config)
        self._sync()
        tokens = output[0, input_tokens:]
        raw = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        generated_tokens = len(tokens)
        return {"raw_output": raw, "input_tokens": input_tokens, "generated_tokens": generated_tokens,
                "hit_max_new_tokens": generated_tokens >= self.max_new_tokens,
                "text_inference_ms": round((time.perf_counter() - started) * 1000, 3)}

    def _sync(self):
        if self.device == "mps":
            self.torch.mps.synchronize()

    def metadata(self):
        return {"repo_id": MODEL_ID, "revision": self.manifest["revision"], "device": self.device,
                "dtype": str(self.dtype), "load_ms": self.load_ms, "trained_by_team": False,
                "quantized": False, "actual_pretrained_llama": True, "maum_ai_model": False,
                "do_sample": False, "num_beams": 1, "seed": 42, "max_new_tokens": self.max_new_tokens,
                "max_input_tokens": self.max_input_tokens, "attention_implementation": "eager"}


def make_run_folder(prefix):
    label = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS / "runs" / (prefix + "_" + label + "_" + uuid.uuid4().hex[:6])
    path.mkdir(parents=True, exist_ok=False)
    return path


def evaluate_cases(cases, system_prompt, reason_codes, backend, output, metadata):
    """Backend only receives messages built from text/context, never gold answers."""
    rows = []
    interrupted = False
    with (output / "details.jsonl").open("x", encoding="utf-8") as handle:
        for index, case in enumerate(cases, 1):
            try:
                prediction = backend.generate(build_messages(case["text"], case["context"], system_prompt))
                checks = score(prediction["raw_output"], case["expected"], reason_codes)
                row = {"case_id": case["case_id"], "category": case["category"], "text": case["text"],
                       "context": case["context"], "expected": case["expected"], **prediction, **checks, "inference_error": None}
            except KeyboardInterrupt:
                interrupted = True
                break
            except Exception as exc:
                row = {"case_id": case["case_id"], "category": case["category"], "text": case["text"],
                       "context": case["context"], "expected": case["expected"], "raw_output": None,
                       "schema_valid": False, "action_match": False, "contract_match": False,
                       "inference_error": safe_error(exc)}
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[{index}/{len(cases)}] {case['case_id']} schema={row['schema_valid']} action={row['action_match']}", flush=True)
            if row["inference_error"]:
                # Do not keep running after hardware/runtime failures or silently replace the model.
                break
    count = len(rows)
    timings = sorted(row["text_inference_ms"] for row in rows if row.get("text_inference_ms") is not None)
    summary = {**metadata, "finished_at": now(), "requested_count": len(cases), "evaluated_count": count,
               "complete": count == len(cases) and not interrupted and not any(row["inference_error"] for row in rows),
               "schema_valid_count": sum(row["schema_valid"] for row in rows),
               "action_match_count": sum(row["action_match"] for row in rows),
               "contract_match_count": sum(row["contract_match"] for row in rows),
               "action_match_rate": sum(row["action_match"] for row in rows) / count if count else None,
               "contract_match_rate": sum(row["contract_match"] for row in rows) / count if count else None,
               "text_inference_median_ms": statistics.median(timings) if timings else None,
               "text_inference_p95_ms": timings[max(0, math.ceil(len(timings) * .95) - 1)] if timings else None,
               "first_case_latency_included": True,
               "truncated_output_count": sum(bool(row.get("hit_max_new_tokens")) for row in rows),
               "stt_evaluated": False, "tts_evaluated": False, "device_actions_executed": False,
               "interpretation": "Strict JSON; action=type/function/arguments; contract additionally compares reason. Question wording requires separate human review.",
               "categories": {category: {"count": len(group), "action_matched": sum(row["action_match"] for row in group),
                                          "contract_matched": sum(row["contract_match"] for row in group)}
                              for category in sorted({row["category"] for row in rows})
                              for group in [[row for row in rows if row["category"] == category]]}}
    write_json(output / "summary.json", summary)
    with (output / "details.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        fields = ["case_id", "category", "text", "expected", "actual", "raw_output", "schema_valid", "action_match", "contract_match", "text_inference_ms", "parse_error", "inference_error"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            values = {**row, "expected": json.dumps(row["expected"], ensure_ascii=False),
                      "actual": json.dumps(row.get("actual"), ensure_ascii=False)}
            # Preserve exact raw output in JSONL; prevent CSV cells being executed as formulas.
            values = {key: ("'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")) else value)
                      for key, value in values.items()}
            writer.writerow(values)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Results:", output)
    return summary


def run_model(args):
    check_frozen_data()
    system = (ROOT / "data/system_prompt.txt").read_text(encoding="utf-8")
    reasons = read_json(ROOT / "data/reason_codes.json")
    backend = LlamaBackend(args.device, args.max_new_tokens)
    if args.command == "try":
        context = read_json(args.context) if args.context else read_json(ROOT / "data/demo_context.json")
        result = backend.generate(build_messages(args.text, context, system))
        output = make_run_folder("manual_not_scored")
        write_json(output / "response.json", {"text": args.text, "context": context, **backend.metadata(), **result,
                   "scored": False, "device_actions_executed": False})
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print("Manual unscored response:", output)
        return 0
    source = ROOT / f"data/evaluation_{args.suite}.json"
    cases = read_json(source)["cases"]
    if args.limit:
        cases = cases[:args.limit]
    output = make_run_folder("llama_before_training_" + str(args.suite))
    metadata = {"started_at": now(), "backend": backend.metadata(), "suite": args.suite,
                "evaluation_file_sha256": digest(source), "prompt_sha256": digest(ROOT / "data/system_prompt.txt"),
                "prompt_version": read_json(ROOT / "data/manifest.json")["prompt_version"],
                "few_shot_examples": 0, "training_performed": False,
                "suite_subset_only": bool(args.limit and args.limit < args.suite),
                "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "huggingface_hub")}}
    (output / "system_prompt.txt").write_text(system, encoding="utf-8")
    write_json(output / "run_config.json", metadata)
    summary = evaluate_cases(cases, system, reasons, backend, output, metadata)
    return 0 if summary["complete"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    check = subs.add_parser("doctor", help="Inspect PC and MPS; never download a model")
    check.add_argument("--smoke-model", action="store_true", help="Test a tiny randomly initialized Llama architecture, not pretrained weights")
    subs.add_parser("check-access", help="Check official model access without downloading weights")
    subs.add_parser("download", help="Download official model only after your own access approval")
    for name in ("try", "evaluate"):
        part = subs.add_parser(name)
        part.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
        part.add_argument("--max-new-tokens", type=int, default=192)
        if name == "try":
            part.add_argument("--text", required=True)
            part.add_argument("--context", type=Path)
        else:
            part.add_argument("--suite", type=int, choices=(67, 160), default=67)
            part.add_argument("--limit", type=int)
    args = parser.parse_args()
    if hasattr(args, "max_new_tokens") and not 1 <= args.max_new_tokens <= 1024:
        parser.error("max-new-tokens must be 1~1024")
    if getattr(args, "limit", None) is not None and args.limit < 1:
        parser.error("limit must be positive")
    try:
        if args.command == "doctor":
            return doctor(args.smoke_model)
        if args.command == "check-access":
            return 0 if check_access()["access_granted"] else 3
        if args.command == "download":
            return download_model()
        return run_model(args)
    except KeyboardInterrupt:
        print("Interrupted. Existing model files and completed results are preserved.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(safe_error(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
