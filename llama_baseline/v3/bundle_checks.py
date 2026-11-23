"""Portable v3 integrity checks; no models or remote calls."""
import collections
import hashlib
import json
from pathlib import Path


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def member(root, name):
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Unsafe bundle member")
    return root / name


def verify_plan(plan, train):
    indices = plan["indices"]
    if len(train) != 3590 or len(indices) != 5512 or any(type(i) is not int or not 0 <= i < 3590 for i in indices):
        raise ValueError("Invalid v3 schedule length/index")
    if set(indices) != set(range(3590)): raise ValueError("Missing unique training record")
    counts = collections.Counter(json.loads(train[i]["messages"][2]["content"])["type"] for i in indices)
    if dict(counts) != {"command": 2756, "no_op": 1378, "clarification": 1378}:
        raise ValueError("Wrong 50/25/25 exposure balance")
    return indices


def verify(root):
    from contract import parse_prediction
    root = Path(root)
    bundle = read(root / "bundle_manifest.json")
    if bundle["format"] != "hands-on-colab-upload-v3": raise ValueError("Expected v3 upload")
    for name, expected in bundle["files"].items():
        if sha(member(root, name)) != expected: raise ValueError("Bundle member changed: " + name)
    manifest = read(root / "data/manifest.json")
    if sha(root / "data/manifest.json") != bundle["v3_data_manifest_sha256"]: raise ValueError("Manifest mismatch")
    for name, expected in manifest["files"].items():
        if sha(member(root / "data", name)) != expected: raise ValueError("Data changed: " + name)
    review = read(root / "data/review_report.json")
    if (manifest["revision"], review["revision"], review["status"], review["row_count"]) != (
            "v3-reviewed-r1", "v3-reviewed-r1", "reviewed", 240): raise ValueError("Unreviewed v3 data")
    source = read(root / "data/original_lora_manifest.json")
    if sha(root / "data/original_lora_manifest.json") != bundle["local_data_manifest_sha256"]:
        raise ValueError("Original manifest mismatch")
    parent = read(root / "data/parent_v2_manifest.json")
    if sha(root / "data/parent_v2_manifest.json") != manifest["parent_manifest_sha256"]:
        raise ValueError("Parent v2 manifest mismatch")
    lines = (root / "data/train.jsonl").read_bytes().splitlines(keepends=True)
    train = [json.loads(line) for line in lines]
    validation = [json.loads(line) for line in (root / "data/validation.jsonl").read_text().splitlines()]
    if (len(train), len(validation), len({r["id"] for r in train})) != (3590, 150, 3590):
        raise ValueError("Unexpected training/validation count or duplicate ID")
    if hashlib.sha256(b"".join(lines[:3350])).hexdigest() != parent["files"]["train.jsonl"]:
        raise ValueError("Original v2 prefix changed")
    if hashlib.sha256(b"".join(lines[:2450])).hexdigest() != source["files"]["train.jsonl"]:
        raise ValueError("Original v1 prefix changed")
    for name in ("validation.jsonl", "system_prompt.txt"):
        if sha(root / "data" / name) != source["files"][name]: raise ValueError("Frozen file changed: " + name)
    for key in ("id", "template_group"):
        if {r[key] for r in train} & {r[key] for r in validation}: raise ValueError("Train/dev overlap: " + key)
    texts = lambda rows: {"".join(json.loads(r["messages"][1]["content"])["utterance"].split()) for r in rows}
    if texts(train) & texts(validation): raise ValueError("Train/dev text overlap")
    reasons = read(root / "data/reason_codes.json")
    prompt = (root / "data/system_prompt.txt").read_text(encoding="utf-8")
    for r in train + validation:
        if [m["role"] for m in r["messages"]] != ["system", "user", "assistant"] or r["messages"][0]["content"] != prompt:
            raise ValueError("Prompt/roles changed")
        if set(json.loads(r["messages"][1]["content"])) != {"context", "utterance"}: raise ValueError("Gold labels in input")
        parse_prediction(r["messages"][2]["content"], reasons)
    verify_plan(read(root / "data/training_plan.json"), train)
    return bundle, source, train, validation
