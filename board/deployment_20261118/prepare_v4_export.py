"""Inspect the pinned v4 (all-linear) artifacts; optionally merge a NEW offline HF release.

Default execution performs inspection only. --execute requires a new --output.
It never modifies the base, adapter, prompt, existing services, or board.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "hands_on_llama_baseline/models/Llama-3.2-1B-Instruct"
ADAPTER = ROOT / "hands_on_llama_baseline/v4/imports/import_20261118T071933Z_223252"
PROMPT = ROOT / "hands_on_llama_baseline/lora_data/system_prompt.txt"
REVISION = "9213176726f574b556790deb65791e0c5aa438b6"
EXPECTED = {
    "base_weight": "1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f",
    "adapter_weight": "f23ffba7578994a199fe2d0259d256db08f75cc15f672ccf6b1b485be54451c1",
    "prompt": "a7db1f3698c37f28351a0f0102d39edb3853567241daa48e4e3059f1ed84c46c",
}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def inspect():
    download = json.loads((BASE / "download_manifest.json").read_text())
    config = json.loads((ADAPTER / "adapter_config.json").read_text())
    imported = json.loads((ADAPTER / "import_record.json").read_text())
    exported = json.loads((ADAPTER / "export_manifest.json").read_text())
    if download.get("revision") != REVISION or config.get("revision") != REVISION:
        raise ValueError("Base or adapter revision changed")
    if config.get("base_model_name_or_path") != "meta-llama/Llama-3.2-1B-Instruct":
        raise ValueError("Unexpected adapter base model")
    if exported["training_status"]["status"] != "complete":
        raise ValueError("Adapter training is not complete")
    if exported["training_config"]["base_revision"] != REVISION:
        raise ValueError("Training base revision changed")
    for name, key in (("adapter_config.json", "adapter_config_sha256"),
                      ("export_manifest.json", "export_manifest_sha256")):
        if digest(ADAPTER / name) != imported[key]:
            raise ValueError("Adapter metadata changed: " + name)
    paths = {"base_weight": BASE / "model.safetensors",
             "adapter_weight": ADAPTER / "adapter_model.safetensors", "prompt": PROMPT}
    hashes = {name: digest(path) for name, path in paths.items()}
    if hashes != EXPECTED:
        raise ValueError("Pinned artifact SHA256 mismatch")
    if exported["training_config"]["prompt_sha256"] != hashes["prompt"]:
        raise ValueError("Training prompt mismatch")
    for name, expected_size in download["files"].items():
        path = BASE / name
        if not path.is_file() or path.stat().st_size != expected_size:
            raise ValueError("Base file missing or changed: " + name)
    tokenizer_config = json.loads((BASE / "tokenizer_config.json").read_text())
    return {
        "model_id": "meta-llama/Llama-3.2-1B-Instruct",
        "base_revision": REVISION, "source_sha256": hashes,
        "hash_provenance": "Base hash observed in local audit, not an independent vendor golden hash; adapter and prompt match pinned project records.",
        "source_bytes": {name: path.stat().st_size for name, path in paths.items()},
        "tokenizer_config_sha256": digest(BASE / "tokenizer_config.json"),
        "source_metadata_sha256": {
            "base/" + name: digest(BASE / name)
            for name in ("config.json", "generation_config.json", "tokenizer.json",
                         "tokenizer_config.json", "special_tokens_map.json", "download_manifest.json")
        } | {
            "adapter/" + name: digest(ADAPTER / name)
            for name in ("adapter_config.json", "export_manifest.json", "import_record.json")
        },
        "chat_template_sha256": hashlib.sha256(tokenizer_config["chat_template"].encode()).hexdigest(),
        "chat_template_has_dynamic_date": "strftime_now" in tokenizer_config["chat_template"],
        "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": 192,
                       "max_input_tokens": 4096, "eos_token_ids": [128001, 128008, 128009]},
        "merge_executed": False, "board_inference_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Load on Mac CPU and write a new merged release")
    parser.add_argument("--output", type=Path, help="New release directory; must not already exist")
    args = parser.parse_args()
    metadata = inspect()
    metadata["packages"] = {}
    for name in ("torch", "transformers", "peft", "safetensors"):
        try:
            metadata["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            metadata["packages"][name] = None
    if not args.execute:
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return
    if args.output is None:
        parser.error("--execute requires --output")
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error("Output already exists; choose a new release directory")
    for source in (BASE.resolve(), ADAPTER.resolve()):
        if output.is_relative_to(source) or source.is_relative_to(output):
            parser.error("Output must be separate from source model directories")
    if any(value is None for value in metadata["packages"].values()):
        parser.error("Use the existing Mac model Python environment")
    # These flags prevent an accidental Hugging Face download or telemetry request.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from peft import PeftModel

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True, trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="eager")
    adapted = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False, local_files_only=True)
    merged = adapted.merge_and_unload(safe_merge=True).to(dtype=torch.float16).eval()
    merged.generation_config = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=192, use_cache=True,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=[128001, 128008, 128009],
        pad_token_id=tokenizer.eos_token_id)
    # Reserve a fresh directory after model loading; incomplete writes have no READY marker.
    output.mkdir(parents=True, exist_ok=False)
    model_output = output / "model"
    merged.save_pretrained(model_output, safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(model_output)
    shutil.copy2(PROMPT, output / "system_prompt.txt")
    shutil.copy2(ROOT / "hands_on_llama_baseline/data/reason_codes.json", output / "reason_codes.json")
    for name in ("LICENSE.txt", "USE_POLICY.md"):
        if (BASE / name).is_file():
            shutil.copy2(BASE / name, output / name)
    after = inspect()
    for key in ("source_sha256", "source_metadata_sha256"):
        if after[key] != metadata[key]:
            raise RuntimeError("Source changed during merge; release is not READY")
    metadata.update(merge_executed=True, merge_accumulation_dtype="float32",
                    export_dtype="float16", created_at=datetime.now(timezone.utc).isoformat(),
                    numerical_equivalence_verified=False)
    metadata["files_sha256"] = {str(path.relative_to(output)): digest(path)
                                for path in sorted(output.rglob("*")) if path.is_file()}
    (output / "RELEASE_MANIFEST.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "READY").write_text("Export completed; regression and board inference still required.\n")
    print(json.dumps({"output": str(output), "merge_executed": True,
                      "numerical_equivalence_verified": False, "board_inference_verified": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
