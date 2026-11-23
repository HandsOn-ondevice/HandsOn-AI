"""Prepare small deployment files and provenance; GGUF is transferred separately."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "output/orangepi/releases/v2-hf-20261116-r1"
PAYLOAD = ROOT / "output/orangepi/releases/v2-20261116-r1"
COPY = {
    "board_runner.py": HERE / "board_runner.py", "smoke_inputs.json": HERE / "smoke_inputs.json",
    "system_prompt.txt": SOURCE / "system_prompt.txt", "reason_codes.json": SOURCE / "reason_codes.json",
    "contract.py": ROOT / "hands_on_llama_baseline/contract.py",
    "chat_template.jinja": SOURCE / "model/chat_template.jinja",
    "SOURCE_HF_MANIFEST.json": SOURCE / "RELEASE_MANIFEST.json",
    "LICENSE.txt": SOURCE / "LICENSE.txt", "USE_POLICY.md": SOURCE / "USE_POLICY.md",
}


def info(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return {"sha256": value.hexdigest(), "bytes": path.stat().st_size}


def main():
    PAYLOAD.mkdir(exist_ok=True)
    if (PAYLOAD / "DEPLOYMENT_MANIFEST.json").exists():
        raise RuntimeError("Preserve the completed manifest; create a new release to rebuild")
    for name, path in COPY.items():
        shutil.copy2(path, PAYLOAD / name)
    files = {name: info(PAYLOAD / name) for name in COPY}
    files["gguf/handson-v2-f16.gguf"] = info(SOURCE / "handson-v2-f16.gguf")
    original = json.loads((HERE / "adapter_hf_results.json").read_text())
    merged = json.loads((HERE / "merged_hf_results.json").read_text())
    assert len(original["results"]) == len(merged["results"]) == 6
    assert all(a["raw_output"] == b["raw_output"] for a, b in zip(original["results"], merged["results"]))
    vendor = ROOT / "output/orangepi/toolchains/converter_vendor"
    manifest = {
        "release_id": "v2-20261116-r1", "model": "HandsOn v2 LoRA + Llama-3.2-1B-Instruct",
        "llama_cpp_commit": "9fba51d2c9a1b5cb5f0c47986c031334e2d7663a",
        "inference_device": "cpu", "actual_llm": True,
        "hf_merge_smoke": {"cases": 6, "raw_output_equal": 6, "schema_valid": 6},
        "generation": {"temperature": 0, "seed": 42, "max_new_tokens": 192,
                       "max_input_tokens": 4096, "runtime_context": 5120},
        "converter_environment": {
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "isolated_vendor_packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions(path=[str(vendor)])},
            "torch_matches_upstream_requirements_pin": False, "conversion_result": "success",
        },
        "files": files,
    }
    (PAYLOAD / "DEPLOYMENT_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"payload": str(PAYLOAD), "f16": files["gguf/handson-v2-f16.gguf"],
                      "hf_smoke_equal": 6}, ensure_ascii=False))


if __name__ == "__main__":
    main()
