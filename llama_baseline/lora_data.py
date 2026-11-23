"""Freeze response-only SFT data from the existing 2450/150 split, never the tests."""
import collections
import csv
import json
from pathlib import Path

from baseline import ROOT, MODEL_DIR, MODEL_ID, build_messages, digest, now, read_json, write_json
from contract import parse_prediction
from prepare_development import DATASET, DEV, verify_development

PREPARED = ROOT / "lora_data"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalized(text):
    return "".join(text.split())


def audit_split(train, validation, fixed):
    for name, rows in (("train", train), ("validation", validation), ("fixed", fixed)):
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Duplicate IDs in " + name)
    if {row["template_group"] for row in train} & {row["template_group"] for row in validation}:
        raise ValueError("Train/development template leakage")
    for name, left, right in (("train/dev", train, validation), ("train/test", train, fixed), ("dev/test", validation, fixed)):
        if {row["id"] for row in left} & {row["id"] for row in right}:
            raise ValueError("ID leakage: " + name)
        if {normalized(row["utterance"]) for row in left} & {normalized(row["utterance"]) for row in right}:
            raise ValueError("Exact normalized utterance leakage: " + name)


def record_from_row(row, system):
    messages = build_messages(row["utterance"], json.loads(row["context"]), system)
    messages.append({"role": "assistant", "content": json.dumps(json.loads(row["target"]), ensure_ascii=False, separators=(",", ":"))})
    return {"id": row["id"], "function": row["function"], "intent": row["intent"],
            "template_group": row["template_group"], "messages": messages}


def encode_record(record, tokenizer, max_length):
    messages = record["messages"]
    if [message["role"] for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("Exactly one system/user/assistant pair is required")
    prefix = tokenizer.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix:
        raise ValueError("Chat-template response boundary mismatch: " + record["id"])
    if len(full) > max_length:
        raise ValueError(f"{record['id']}: {len(full)} > {max_length} tokens. No truncation or row dropping allowed.")
    if len(full) <= len(prefix):
        raise ValueError("No assistant response tokens: " + record["id"])
    return {"id": record["id"], "input_ids": full, "attention_mask": [1] * len(full),
            "labels": [-100] * len(prefix) + full[len(prefix):], "response_tokens": len(full) - len(prefix)}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verify_prepared(check_base=True):
    verify_development()
    manifest = read_json(PREPARED / "manifest.json")
    for relative, expected in manifest["sources"].items():
        if digest(ROOT.parent / relative) != expected:
            raise ValueError("Frozen training source changed: " + relative)
    for relative, expected in manifest["files"].items():
        if digest(PREPARED / relative) != expected:
            raise ValueError("Prepared LoRA file changed: " + relative)
    if check_base:
        for relative, expected in manifest["base_files"].items():
            if digest(MODEL_DIR / relative) != expected:
                raise ValueError("Original base model changed: " + relative)
    return manifest


def prepare(max_length=1024):
    if (PREPARED / "manifest.json").exists():
        manifest = verify_prepared()
        if manifest["max_length"] != max_length:
            raise ValueError("Prepared maximum length is frozen; do not overwrite this dataset")
        print("Frozen LoRA data verified; no files rewritten.", flush=True)
        return manifest
    from transformers import AutoTokenizer
    verify_development()
    train_path = DEV / "train_commands_remaining.csv"
    validation_path = DEV / "development_reserved_150.csv"
    train, validation = read_csv(train_path), read_csv(validation_path)
    # Read test IDs/text ONLY for leakage auditing; never convert test targets to training records.
    fixed_paths = [DATASET / "eval_commands.csv", DATASET / "eval_procedures.csv"]
    fixed = [row for path in fixed_paths for row in read_csv(path)]
    if len(train) != 2450 or len(validation) != 150 or len(fixed) != 180:
        raise ValueError("Expected the existing 2450 train / 150 development / 180 fixed evaluation split")
    audit_split(train, validation, fixed)
    if {row["split"] for row in train + validation} != {"train"}:
        raise ValueError("Development must originate from the original training split")
    reasons = read_json(ROOT / "data/reason_codes.json")
    for row in train + validation:
        parse_prediction(row["target"], reasons)
    downloaded = read_json(MODEL_DIR / "download_manifest.json")
    if downloaded["repo_id"] != MODEL_ID or downloaded["fine_tuned_by_team"] is not False:
        raise ValueError("Expected the official unmodified base model")
    system = (DEV / "concise_system_prompt.txt").read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    records = {"train": [record_from_row(row, system) for row in train],
               "validation": [record_from_row(row, system) for row in validation]}
    stats = {}
    for split, values in records.items():
        encoded = [encode_record(record, tokenizer, max_length) for record in values]
        lengths = [len(record["input_ids"]) for record in encoded]
        stats[split] = {"count": len(values), "min_tokens": min(lengths), "max_tokens": max(lengths),
                        "assistant_tokens": sum(record["response_tokens"] for record in encoded),
                        "labels": dict(sorted(collections.Counter(record["function"] + "/" + record["intent"] for record in values).items()))}
    # All checks precede any artifact writes. Refuse partial/colliding preparation folders.
    PREPARED.mkdir(exist_ok=False)
    for split, values in records.items():
        with (PREPARED / (split + ".jsonl")).open("x", encoding="utf-8") as handle:
            for record in values:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (PREPARED / "system_prompt.txt").write_text(system, encoding="utf-8")
    sources = [train_path, validation_path, DEV / "manifest.json", *fixed_paths]
    manifest = {"created_at": now(), "version": "hands-on-command-lora-v1", "train_count": 2450,
                "validation_count": 150, "fixed_evaluation_count_excluded": 180, "procedure_training_count_excluded": 400,
                "validation_usage": "validation only; never backpropagation", "prompt_profile": "concise, zero-shot",
                "loss": "assistant response including end-of-turn only; system/user masked -100",
                "max_length": max_length, "truncation": False, "statistics": stats,
                "base_repo": MODEL_ID, "base_revision": downloaded["revision"],
                "base_files": {name: digest(MODEL_DIR / name) for name in sorted(downloaded["files"])},
                "sources": {str(path.relative_to(ROOT.parent)): digest(path) for path in sources},
                "files": {path.name: digest(path) for path in PREPARED.iterdir() if path.is_file()},
                "warning": "Synthetic template data; team content review pending. Not a production safety qualification."}
    write_json(PREPARED / "manifest.json", manifest)
    verify_prepared()
    print(json.dumps({"status": "prepared", "path": str(PREPARED), "statistics": stats}, ensure_ascii=False, indent=2), flush=True)
    return manifest
