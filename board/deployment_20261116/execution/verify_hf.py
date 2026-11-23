"""Direct v2 deployment smoke: no rules, training, evaluation tuning, or execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "hands_on_llama_baseline/models/Llama-3.2-1B-Instruct"
ADAPTER = ROOT / "hands_on_llama_baseline/v2/imports/import_20261028T042551Z_6594c1"
MERGED = ROOT / "output/orangepi/releases/v2-hf-20261116-r1/model"
PROMPT = ROOT / "hands_on_llama_baseline/lora_data/system_prompt.txt"
UTTERANCES = ["현재 회차를 마쳤습니다", "현재 단계 완료했어", "현재 안내를 한 번 더 들려주세요.",
              "작업을 잠깐 멈춰 두고 싶어요.", "아직 이 회차는 끝내지 못한 상태예요.",
              "그 부분은 알아서 처리해 주세요."]
CONTEXT = {
    "selected_procedure": {"id": "mock-led-output", "title": "LED 특성 측정", "version": "1.2", "status": "approved"},
    "session_state": "running",
    "current_step": {"cursorId": "cursor-50-2", "stepId": "measure:output-50", "conditionId": "output-50", "trialIndex": 2, "title": "50% 조건 2회차"},
    "last_completed_step": None, "last_assistant_prompt": None, "configured_sensors": ["voltage"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("adapter", "merged"))
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
    sys.path.insert(0, str(ROOT / "hands_on_llama_baseline"))
    from contract import parse_prediction
    reasons = json.loads((ROOT / "hands_on_llama_baseline/data/reason_codes.json").read_text())
    if not torch.backends.mps.is_available():
        raise RuntimeError("Reference requires the original Mac MPS device; no automatic CPU fallback")
    torch.manual_seed(42)
    source = BASE if args.backend == "adapter" else MERGED
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    inputs = []
    for index, text in enumerate(UTTERANCES, 1):
        messages = [{"role": "system", "content": PROMPT.read_text()},
                    {"role": "user", "content": json.dumps({"context": CONTEXT, "utterance": text}, ensure_ascii=False)}]
        rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, date_string="16 Nov 2026")
        tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, date_string="16 Nov 2026")
        if len(tokens) > 4096:
            raise RuntimeError("Input exceeds the original token limit")
        inputs.append({"id": "DEPLOY%02d" % index, "utterance": text, "context": CONTEXT,
                       "rendered_prompt": rendered, "prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                       "input_ids": tokens, "input_tokens": len(tokens)})
    input_path = HERE / "smoke_inputs.json"
    if args.backend == "adapter":
        if input_path.exists():
            raise RuntimeError("Input fixture already exists; preserve the previous run")
        input_path.write_text(json.dumps({"date_string": "16 Nov 2026", "cases": inputs}, ensure_ascii=False, indent=2) + "\n")
    elif json.loads(input_path.read_text())["cases"] != inputs:
        raise RuntimeError("Merged tokenizer/template input differs from reference")
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, dtype=torch.float16, attn_implementation="eager")
    model.to("mps")
    if args.backend == "adapter":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=False, local_files_only=True)
    model.eval()
    torch.mps.synchronize()
    load_seconds = time.perf_counter() - started
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=192, use_cache=True,
                              bos_token_id=128000, eos_token_id=[128001, 128008, 128009], pad_token_id=128009)
    results = []
    for case in inputs:
        tensors = torch.tensor([case["input_ids"]], device="mps")
        torch.mps.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(input_ids=tensors, attention_mask=torch.ones_like(tensors), generation_config=config)
        torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        output_ids = generated[0, len(case["input_ids"]):].tolist()
        raw = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        result = {"id": case["id"], "utterance": case["utterance"], "prompt_sha256": case["prompt_sha256"],
                  "input_tokens": len(case["input_ids"]), "output_token_ids": output_ids,
                  "generated_tokens": len(output_ids), "raw_output": raw, "seconds": round(elapsed, 4),
                  "hit_max_new_tokens": len(output_ids) >= 192, "actual_llm": True, "rules_used": False}
        try:
            result["prediction"] = parse_prediction(raw, reasons)
            result["schema_valid"] = True
        except (ValueError, TypeError) as exc:
            result["schema_valid"] = False
            result["schema_error"] = str(exc)
        results.append(result)
        (HERE / (args.backend + "_hf_results.json")).write_text(json.dumps({
            "backend": args.backend, "device": "mps", "dtype": "float16", "load_seconds": round(load_seconds, 4),
            "date_string": "16 Nov 2026", "results": results}, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"backend": args.backend, "id": result["id"], "schema_valid": result["schema_valid"],
                          "tokens": result["generated_tokens"], "seconds": result["seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
