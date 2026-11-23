"""Import only a completed Colab adapter; evaluate locally without changing old runs."""
import argparse
import datetime as dt
import hashlib
import json
import sys
import uuid
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from v4.prepare_v4 import DATA, verify_v4
LORA_TARGETS = {"qv": ({"q_proj", "v_proj"}, 851968, 64),
                "all": ({"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}, 5636096, 224)}
from baseline import ROOT, digest, evaluate_cases, make_run_folder, now, read_json, safe_error, write_json
from lora import AdapterBackend
from lora_data import PREPARED, read_jsonl, verify_prepared
from prepare_development import DEV

IMPORTS = ROOT / "v4/imports"
MEMBERS = {"handson_adapter/" + name for name in
           ("adapter_config.json", "adapter_model.safetensors", "export_manifest.json")}


def read_export(path):
    """No extraction of arbitrary paths, symlinks, optimizer pickle or model source."""
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) != 3 or {entry.filename for entry in entries} != MEMBERS:
            raise ValueError("Expected only the three whitelisted adapter export files")
        if sum(entry.file_size for entry in entries) > 32 * 2**20:
            raise ValueError("Adapter export unexpectedly exceeds 32 MiB")
        if any(entry.is_dir() or (entry.external_attr >> 16) & 0o170000 == 0o120000 for entry in entries):
            raise ValueError("Directories/symlinks are not allowed")
        payload = {Path(entry.filename).name: archive.read(entry) for entry in entries}
    manifest = json.loads(payload["export_manifest.json"])
    if manifest.get("format") != "hands-on-colab-export-v4":
        raise ValueError("Unknown Colab export version")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if hashlib.sha256(payload[name]).hexdigest() != manifest["files"].get(name):
            raise ValueError("Export checksum mismatch: " + name)
    return payload, manifest


def import_adapter(path):
    from safetensors.torch import load
    import torch
    source = verify_prepared()
    verify_v4()
    payload, manifest = read_export(path)
    config, status = manifest["training_config"], manifest["training_status"]
    if config.get("v4_data_manifest_sha256") != digest(DATA / "manifest.json") or config.get("unique_training_count") != 3830:
        raise ValueError("Adapter does not match the frozen v4 3830-row dataset")
    if config["local_data_manifest_sha256"] != digest(PREPARED / "manifest.json"):
        raise ValueError("This adapter was not trained on the frozen original v1 split (v4 parent provenance)")
    if (config["base_repo"], config["base_revision"], config["prompt_sha256"]) != (
            source["base_repo"], source["base_revision"], source["files"]["system_prompt.txt"]):
        raise ValueError("Base model/revision/prompt mismatch")
    if (status.get("status") != "complete" or status["state"].get("examples_seen") != 6020 or
            status["state"].get("global_step") != 753 or config.get("epochs") != 1 or
            config.get("fixed_evaluation_used") is not False or manifest["preflight"].get("tested_updates_this_invocation", 0) < 30):
        raise ValueError("Need completed v4 balanced-schedule training and a 30-update preflight, not a partial/smoke model")
    adapter = json.loads(payload["adapter_config.json"])
    if (adapter.get("peft_type") != "LORA" or adapter.get("task_type") != "CAUSAL_LM" or
            adapter.get("r") != 8 or set(adapter.get("target_modules", [])) != LORA_TARGETS[config.get("lora_target", "qv")][0] or
            adapter.get("modules_to_save") or adapter.get("bias") != "none" or
            adapter.get("base_model_name_or_path") != source["base_repo"]):
        raise ValueError("Unexpected adapter configuration")
    tensors = load(payload["adapter_model.safetensors"])
    expected_modules, expected_params, expected_tensors = LORA_TARGETS[config.get("lora_target", "qv")]
    if (len(tensors) != expected_tensors or sum(tensor.numel() for tensor in tensors.values()) != expected_params or
            any("lora_" not in name or not bool(torch.isfinite(tensor).all()) for name, tensor in tensors.items())):
        raise ValueError("Adapter tensors failed LoRA-only/count/finite checks")
    IMPORTS.mkdir(parents=True, exist_ok=True)
    name = "import_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    output = IMPORTS / name
    output.mkdir(exist_ok=False)
    for member, value in payload.items():
        (output / member).write_bytes(value)
    write_json(output / "import_record.json", {"imported_at": now(), "source_zip_sha256": digest(path),
               "local_data_manifest_sha256": digest(PREPARED / "manifest.json"),
               "v4_data_manifest_sha256": digest(DATA / "manifest.json"),
               "export_manifest_sha256": digest(output / "export_manifest.json"),
               "adapter_sha256": digest(output / "adapter_model.safetensors"),
               "adapter_config_sha256": digest(output / "adapter_config.json")})
    write_json(IMPORTS / "latest_completed.json", {"path": output.name})
    verify_prepared()
    print("Imported completed Colab adapter:", output)
    print("Next: bash hands_on_llama_baseline/v4/run.sh evaluate --suite 24")
    return output


def evaluate(args):
    verify_prepared()
    verify_v4()
    name = args.run or read_json(IMPORTS / "latest_completed.json")["path"]
    if Path(name).name != name:
        raise ValueError("--run must be an imported folder name, not a path")
    folder = IMPORTS / name
    record = read_json(folder / "import_record.json")
    if record["v4_data_manifest_sha256"] != digest(DATA / "manifest.json"):
        raise ValueError("Imported v4 dataset manifest changed")
    for file, key in (("adapter_model.safetensors", "adapter_sha256"), ("adapter_config.json", "adapter_config_sha256"),
                      ("export_manifest.json", "export_manifest_sha256")):
        if digest(folder / file) != record[key]:
            raise ValueError("Imported adapter artifact changed: " + file)
    if record["local_data_manifest_sha256"] != digest(PREPARED / "manifest.json"):
        raise ValueError("Frozen local dataset changed")
    if args.suite == "24":
        cases = read_json(DEV / "development_24.json")["cases"]
        case_path = DEV / "development_24.json"
    else:
        cases = [{"case_id": item["id"], "category": item["function"] + "/" + item["intent"],
                  "text": json.loads(item["messages"][1]["content"])["utterance"],
                  "context": json.loads(item["messages"][1]["content"])["context"],
                  "expected": json.loads(item["messages"][2]["content"])} for item in read_jsonl(PREPARED / "validation.jsonl")]
        case_path = PREPARED / "validation.jsonl"
    backend = AdapterBackend(folder, max_new_tokens=192)
    output = make_run_folder("colab_v4_" + read_json(folder / "export_manifest.json")["training_config"].get("lora_target", "qv") + "_development_" + args.suite)
    metadata = {"started_at": now(), "backend": backend.metadata(), "training_performed": True,
                "training_location": "Colab CUDA v4", "evaluation_location": "local Mac MPS",
                "suite": args.suite, "use": "development_only_not_final_test", "few_shot_examples": 0,
                "prompt_profile": "concise", "prompt_sha256": digest(PREPARED / "system_prompt.txt"),
                "case_file_sha256": digest(case_path), "adapter_import": record,
                "fixed_67_re_evaluated": False, "fixed_evaluation_used": False}
    write_json(output / "run_config.json", metadata)
    summary = evaluate_cases(cases, (PREPARED / "system_prompt.txt").read_text(encoding="utf-8"),
                             read_json(ROOT / "data/reason_codes.json"), backend, output, metadata)
    verify_prepared()
    return 0 if summary["complete"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parts = parser.add_subparsers(dest="command", required=True)
    part = parts.add_parser("import")
    part.add_argument("--zip", type=Path, required=True)
    part = parts.add_parser("evaluate")
    part.add_argument("--suite", choices=("24", "150"), default="24")
    part.add_argument("--run")
    args = parser.parse_args()
    try:
        if args.command == "import":
            import_adapter(args.zip)
            return 0
        return evaluate(args)
    except KeyboardInterrupt:
        print("Interrupted; completed result rows are preserved", file=sys.stderr)
        return 130
    except Exception as exc:
        print(safe_error(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
