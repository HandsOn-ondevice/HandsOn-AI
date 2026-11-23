"""Portable v2 training-data and explicit oversampling schedule integrity checks."""
import collections
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify(root):
    from contract import parse_prediction
    root = Path(root)
    bundle = read(root / "bundle_manifest.json")
    if bundle["format"] != "hands-on-colab-upload-v2":
        raise ValueError("Expected a v2 bundle, not the v1 upload")
    for name, expected in bundle["files"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts or sha(root / name) != expected:
            raise ValueError("v2 bundle member changed: " + name)
    manifest = read(root / "data/manifest.json")
    if sha(root / "data/manifest.json") != bundle["v2_data_manifest_sha256"]:
        raise ValueError("v2 data manifest mismatch")
    for name, expected in manifest["files"].items():
        if sha(root / "data" / name) != expected:
            raise ValueError("v2 data artifact changed: " + name)
    review = read(root / "data/review_report.json")
    if (manifest.get("revision") != "v2-reviewed-r1" or review.get("revision") != manifest["revision"]
            or review.get("status") != "reviewed" or review.get("changed_utterances") != 60):
        raise ValueError("Expected the semantically reviewed v2 r1 dataset")
    source = read(root / "data/original_lora_manifest.json")
    if sha(root / "data/original_lora_manifest.json") != bundle["local_data_manifest_sha256"]:
        raise ValueError("Original v1 manifest mismatch")
    train_text = (root / "data/train.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    train = [json.loads(line) for line in train_text]
    validation = [json.loads(line) for line in (root / "data/validation.jsonl").read_text(encoding="utf-8").splitlines()]
    if (len(train), len(validation)) != (3350, 150):
        raise ValueError("Expected 3350 unique training rows and 150 validation-only rows")
    original_prefix_sha = hashlib.sha256("".join(train_text[:2450]).encode()).hexdigest()
    if original_prefix_sha != source["files"]["train.jsonl"]:
        raise ValueError("The first 2450 rows must exactly preserve original v1 training data")
    if sha(root / "data/validation.jsonl") != source["files"]["validation.jsonl"]:
        raise ValueError("Original validation 150 changed")
    if sha(root / "data/system_prompt.txt") != source["files"]["system_prompt.txt"]:
        raise ValueError("Original concise prompt changed")
    for key in ("id", "template_group"):
        if {row[key] for row in train} & {row[key] for row in validation}:
            raise ValueError("v2 train/development overlap: " + key)
    if len({row["id"] for row in train}) != 3350:
        raise ValueError("Duplicate training IDs")
    def texts(values):
        return {"".join(json.loads(row["messages"][1]["content"])["utterance"].split()) for row in values}
    if texts(train) & texts(validation):
        raise ValueError("v2 train/development exact utterance overlap")
    reasons = read(root / "data/reason_codes.json")
    prompt = (root / "data/system_prompt.txt").read_text(encoding="utf-8")
    for row in train + validation:
        if [item["role"] for item in row["messages"]] != ["system", "user", "assistant"] or row["messages"][0]["content"] != prompt:
            raise ValueError("Role or prompt mismatch")
        if set(json.loads(row["messages"][1]["content"])) != {"context", "utterance"}:
            raise ValueError("Gold labels in user inputs")
        parse_prediction(row["messages"][2]["content"], reasons)
    verify_plan(read(root / "data/training_plan.json"), train)
    return bundle, source, train, validation


def verify_plan(plan, train):
    indices = plan["indices"]
    if len(indices) != 5160 or any(type(index) is not int or not 0 <= index < 3350 for index in indices):
        raise ValueError("Invalid v2 schedule length/index")
    if set(indices) != set(range(3350)):
        raise ValueError("Every original/supplementary unique training row must be retained")
    counts = collections.Counter(json.loads(train[index]["messages"][2]["content"])["type"] for index in indices)
    if dict(counts) != {"command": 2580, "no_op": 1290, "clarification": 1290}:
        raise ValueError("v2 schedule must have 50/25/25 type exposure balance")
    return indices
