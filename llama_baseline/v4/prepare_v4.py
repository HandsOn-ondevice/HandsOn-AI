"""Prepare v4 data: frozen v2 3350 rows + 480 intent-robust supplement rows. Never edits v2/v3 artifacts."""
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, MODEL_DIR, digest, now, read_json, write_json
from contract import parse_prediction
from lora_data import PREPARED, read_jsonl, encode_record
from v2.prepare_v2 import DATA as PARENT_DATA, verify_v2, training_plan
from v3.prepare_v3 import audit_extra, verify_v3
from v4.examples import COUNTS as SUPPLEMENT_COUNTS, RATIONALE, supplemental

V4 = ROOT / "v4"
DATA = V4 / "data_reviewed_r1"
REVISION = "v4-reviewed-r1"
SUPPLEMENT = sum(SUPPLEMENT_COUNTS.values())


def review(extra):
    if len(extra) != SUPPLEMENT: raise ValueError("Unexpected supplement size")
    for r in extra:
        u = json.loads(r["messages"][1]["content"]); a = json.loads(r["messages"][2]["content"])
        text = u["utterance"]
        if re.search(r"[一-鿿A-Za-z]", text): raise ValueError("Unexpected non-Hangul text: " + text)
        if re.search(r"\{|\}", text): raise ValueError("Unfilled slot: " + text)
        if a["function"] == "record_observation" and a["arguments"]["text"] not in text:
            raise ValueError("Observation not copied: " + r["id"])
        if a["arguments"].get("action") == "start" and u["context"]["session_state"] != "ready":
            raise ValueError("Start must be from ready state: " + r["id"])
        if a["arguments"].get("action") in ("undo_complete", "previous") and not u["context"]["last_completed_step"]:
            raise ValueError("History target missing: " + r["id"])
        # Background clause must not itself contain an explicit request verb.
        if re.search(r"(해 ?줘|해줘|시작|멈춰|일시정지|취소|완료|다시|기록해|판정|검사)", r["background"]):
            raise ValueError("Background clause looks like a request: " + r["background"])
    return {"revision": REVISION, "status": "reviewed", "reviewer": "Claude assistant",
            "scope": f"{SUPPLEMENT} new utterance/context/target triples: neutral distractor background + one core request",
            "row_count": len(extra), "intent_counts": dict(collections.Counter(r["intent"] for r in extra)), "rules": RATIONALE,
            "motivation": "v2 development-150 errors followed incidental words; v2 labels skewed toward validate/record_observation",
            "parent_rows": "3350 original v2 rows preserved byte-for-byte",
            "limitations": "Assistant-authored synthetic text plus programmatic checks. Not independent human annotation or recorded speech."}


def verify_v4():
    manifest = read_json(DATA / "manifest.json")
    for name, sha in manifest["files"].items():
        if digest(DATA / name) != sha: raise ValueError("Frozen v4 data changed: " + name)
    return manifest


def main():
    verify_v2(); verify_v3()
    if DATA.exists():
        verify_v4(); print("Existing v4 data verified, not regenerated."); return
    from transformers import AutoTokenizer
    parent = read_jsonl(PARENT_DATA / "train.jsonl")
    validation = read_jsonl(PREPARED / "validation.jsonl")
    prompt = (PREPARED / "system_prompt.txt").read_text(encoding="utf-8")
    extra = supplemental(prompt)
    leakage = audit_extra(parent, extra, validation)
    reviewed = review(extra)
    all_train = parent + extra
    plan = training_plan(all_train)
    plan["policy"] = f"All {len(all_train)} unique rows retained; same v2 50/25/25 type-balancing policy"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    reasons = read_json(ROOT / "data/reason_codes.json")
    lengths = []
    for row in all_train + validation:
        parse_prediction(row["messages"][2]["content"], reasons)
        lengths.append(len(encode_record(row, tokenizer, 1024)["input_ids"]))
    name = f"supplement_{SUPPLEMENT}.jsonl"
    payload = {
        "train.jsonl": (PARENT_DATA / "train.jsonl").read_bytes() + b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in extra),
        name: b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in extra),
        "validation.jsonl": (PREPARED / "validation.jsonl").read_bytes(),
        "system_prompt.txt": (PREPARED / "system_prompt.txt").read_bytes(),
        "parent_v2_manifest.json": (PARENT_DATA / "manifest.json").read_bytes(),
    }
    for fname, value in (("training_plan.json", plan), ("review_report.json", reviewed), ("leakage_audit.json", leakage)):
        payload[fname] = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    manifest = {"version": "hands-on-command-v4", "revision": REVISION, "created_at": now(),
        "parent_training_count": len(parent), "supplement_count": SUPPLEMENT, "unique_training_count": len(all_train),
        "training_exposures": plan["exposure_count"], "optimizer_updates": math.ceil(plan["exposure_count"] / 8),
        "type_exposures": plan["type_exposures"], "validation_count": len(validation),
        "parent_manifest_sha256": digest(PARENT_DATA / "manifest.json"), "prompt_sha256": digest(PREPARED / "system_prompt.txt"),
        "max_tokens": max(lengths), "padding_length": math.ceil(max(lengths) / 64) * 64,
        "fixed_evaluation_used_for_training": False, "start_from": "official base, fresh LoRA; no adapter continuation",
        "raw_type_counts": dict(collections.Counter(json.loads(r["messages"][2]["content"])["type"] for r in all_train)),
        "files": {n: hashlib.sha256(b).hexdigest() for n, b in payload.items()}}
    DATA.mkdir(exist_ok=False)
    for fname, value in payload.items(): (DATA / fname).write_bytes(value)
    write_json(DATA / "manifest.json", manifest)
    verify_v4(); verify_v2(); verify_v3()
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
