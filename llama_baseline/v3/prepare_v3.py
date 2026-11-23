"""Prepare only new v3 artifacts; preserve the complete v2 dataset prefix and all tests."""
import collections
import difflib
import hashlib
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, MODEL_DIR, digest, now, read_json, write_json
from contract import parse_prediction
from lora_data import PREPARED, read_jsonl, read_csv, encode_record
from prepare_development import DATASET
from v2.prepare_v2 import DATA as PARENT_DATA, verify_v2, audit, training_plan
from v2.diagnose_v2_trainfit import preservation_snapshot
from v3.examples import PAIRS, SCENARIOS, RATIONALE, supplemental

V3 = ROOT / "v3"
DATA = V3 / "data_reviewed_r1"
REVISION = "v3-reviewed-r1"
COUNTS = {"parent": 3350, "supplement": 240, "train": 3590, "exposures": 5512, "updates": 689}


def preserve():
    path = V3 / "preservation_before.json"
    if path.exists(): return verify_preserved()
    files = preservation_snapshot()
    for parent in (ROOT / "v2", ROOT.parent / "HandsOn_Colab_v2_reviewed", ROOT.parent / "HandsOn_Colab_v2"):
        if parent.exists():
            files.update({str(p.relative_to(ROOT.parent)): digest(p) for p in parent.rglob("*")
                          if p.is_file() and "__pycache__" not in p.parts})
    files[str((ROOT / "run.sh").relative_to(ROOT.parent))] = digest(ROOT / "run.sh")
    write_json(path, {"created_at": now(), "files": files})
    return files


def verify_preserved():
    files = read_json(V3 / "preservation_before.json")["files"]
    for p, sha in files.items():
        if not (ROOT.parent / p).is_file() or digest(ROOT.parent / p) != sha:
            raise ValueError("Existing artifact changed: " + p)
    verify_v2()
    return files


def normalized(s):
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", s)).casefold()


def audit_extra(parent, extra, validation):
    report = audit(parent, extra, validation)
    fixed = read_csv(DATASET / "eval_commands.csv") + read_csv(DATASET / "eval_procedures.csv")
    all_rows = parent + extra
    if {r["template_group"] for r in all_rows} & {r["template_group"] for r in fixed}:
        raise ValueError("Fixed evaluation template overlap")
    protected = [(r["id"], normalized(r["utterance"])) for r in fixed]
    protected += [(r["id"], normalized(json.loads(r["messages"][1]["content"])["utterance"])) for r in validation]
    suite_counts = {}
    for p in sorted((ROOT / "data").glob("evaluation_*.json")):
        cases = read_json(p)["cases"]
        suite_counts[p.name] = len(cases)
        protected.extend((c["case_id"], normalized(c["text"])) for c in cases)
    protected_ids = {i for i, _ in protected}
    protected_texts = {t for _, t in protected}
    for row in all_rows:
        t = normalized(json.loads(row["messages"][1]["content"])["utterance"])
        if row["id"] in protected_ids or t in protected_texts:
            raise ValueError("Protected normalized ID/text overlap: " + row["id"])
    neighbors = []
    for row in extra:
        t = normalized(json.loads(row["messages"][1]["content"])["utterance"])
        best = max((difflib.SequenceMatcher(None, t, p).ratio(), i) for i, p in protected)
        neighbors.append({"training_id": row["id"], "nearest_protected_id": best[1], "similarity": round(best[0], 4)})
    flagged = [r for r in neighbors if r["similarity"] >= .9]
    if flagged: raise ValueError("Near duplicate needs review: " + repr(flagged))
    report.update({"extra_fixed_suites_checked": suite_counts, "punctuation_case_unicode_normalization": True,
                   "fixed_template_group_overlap": 0, "near_duplicate_threshold": .9,
                   "near_duplicate_flags": flagged, "nearest_examples": sorted(neighbors, key=lambda r: -r["similarity"])[:10],
                   "warning": "Lexical/ID/group/normalized/nearest-text checks do not prove semantic independence. No fixed evaluation text is exported."})
    return report


def review(extra):
    if sum(map(len, PAIRS.values())) != 60 or len(extra) != 240: raise ValueError("Expected 60 pairs x 2 scenarios x 2 sides")
    pairs = collections.defaultdict(list)
    for r in extra:
        pairs[r["contrast_pair"]].append(r)
        u = json.loads(r["messages"][1]["content"])
        a = json.loads(r["messages"][2]["content"])
        if re.search(r"[\u4e00-\u9fff]", u["utterance"] + (a["question"] or "")):
            raise ValueError("Unexpected non-Korean ideograph in authored text")
        if re.search(r"점검(?:는|를|가|야)|확인를", u["utterance"]):
            raise ValueError("Incorrect particle after consonant-ending slot")
        if a["reason"] == "missing_procedure" and u["context"]["selected_procedure"] is not None:
            raise ValueError("Missing-procedure context mismatch")
        if a["reason"] == "ambiguous_action" and u["context"]["selected_procedure"] is None:
            raise ValueError("Ambiguous-action contrast must have selected procedure")
        if a["function"] == "record_observation" and a["arguments"]["text"] not in u["utterance"]:
            raise ValueError("Observation not copied from utterance")
        if a["arguments"].get("action") in {"undo_complete", "previous"}:
            if u["context"]["last_completed_step"]["title"] not in u["utterance"]:
                raise ValueError("History target mismatch")
    for pair in pairs.values():
        if len(pair) != 2 or pair[0]["messages"][2] == pair[1]["messages"][2]: raise ValueError("Invalid contrast pair")
    return {"revision": REVISION, "status": "reviewed", "reviewer": "Codex assistant",
            "scope": "240 new utterance/context/target triples; 120 unique side frames in 60 contrast groups, two synthetic scenarios",
            "row_count": len(extra), "contrast_pairs": len(pairs), "frame_groups": 60,
            "family_counts": dict(collections.Counter(r["contrast_family"] for r in extra)), "rules": RATIONALE,
            "parent_rows": "3350 original v2 rows preserved byte-for-byte; prior review retained, no new independent relabeling of all parent rows",
            "limitations": "Assistant semantic review plus programmatic checks. Not independent human annotation or recorded speech validation."}


def verify_v3():
    verify_preserved()
    manifest = read_json(DATA / "manifest.json")
    for name, sha in manifest["files"].items():
        if digest(DATA / name) != sha: raise ValueError("Frozen v3 data changed: " + name)
    return manifest


def main():
    preserve()
    if DATA.exists():
        verify_v3()
        print("Existing v3 data verified, not regenerated.")
        return
    from transformers import AutoTokenizer
    parent = read_jsonl(PARENT_DATA / "train.jsonl")
    validation = read_jsonl(PREPARED / "validation.jsonl")
    prompt = (PREPARED / "system_prompt.txt").read_text(encoding="utf-8")
    extra = supplemental(prompt)
    leakage = audit_extra(parent, extra, validation)
    reviewed = review(extra)
    all_train = parent + extra
    plan = training_plan(all_train)
    plan["policy"] = "All unique rows retained; same v2 50/25/25 type-balancing policy; 5512 exposures are not 5512 unique rows"
    if (len(all_train), plan["exposure_count"]) != (3590, 5512): raise ValueError("Unexpected schedule")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    reasons = read_json(ROOT / "data/reason_codes.json")
    lengths = []
    for row in all_train + validation:
        parse_prediction(row["messages"][2]["content"], reasons)
        lengths.append(len(encode_record(row, tokenizer, 1024)["input_ids"]))
    payload = {
        "train.jsonl": (PARENT_DATA / "train.jsonl").read_bytes() + b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in extra),
        "supplement_240.jsonl": b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in extra),
        "validation.jsonl": (PREPARED / "validation.jsonl").read_bytes(),
        "system_prompt.txt": (PREPARED / "system_prompt.txt").read_bytes(),
        "parent_v2_manifest.json": (PARENT_DATA / "manifest.json").read_bytes(),
    }
    for name, value in (("training_plan.json", plan), ("review_report.json", reviewed), ("leakage_audit.json", leakage)):
        payload[name] = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    manifest = {"version": "hands-on-command-v3", "revision": REVISION, "created_at": now(),
        "parent_training_count": 3350, "supplement_count": 240, "unique_training_count": 3590,
        "training_exposures": 5512, "optimizer_updates": 689, "type_exposures": plan["type_exposures"],
        "validation_count": 150, "parent_manifest_sha256": digest(PARENT_DATA / "manifest.json"),
        "prompt_sha256": digest(PREPARED / "system_prompt.txt"), "max_tokens": max(lengths),
        "padding_length": math.ceil(max(lengths) / 64) * 64, "fixed_evaluation_used_for_training": False,
        "start_from": "official base, fresh LoRA; no v1/v2 adapter continuation", "epochs": "one balanced schedule pass",
        "raw_type_counts": dict(collections.Counter(json.loads(r["messages"][2]["content"])["type"] for r in all_train)),
        "files": {n: hashlib.sha256(b).hexdigest() for n, b in payload.items()}}
    DATA.mkdir(exist_ok=False)
    for name, value in payload.items(): (DATA / name).write_bytes(value)
    write_json(DATA / "manifest.json", manifest)
    verify_v3()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
