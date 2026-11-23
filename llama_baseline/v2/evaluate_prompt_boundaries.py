"""One frozen prompt-only experiment; actual v2, same dev24/dev150, new outputs only."""
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
from baseline import ROOT, build_messages, digest, evaluate_cases, make_run_folder, now, read_json, write_json
from contract import score
from lora import AdapterBackend
from lora_data import PREPARED, read_jsonl
from prepare_development import DEV
from v2.diagnose_v2_trainfit import V2_NAME, preservation_snapshot
from v2.prepare_v2 import DATA, verify_v2

PROMPT = ROOT / "v2/prompt_experiments/reason_boundaries_v1.txt"
OLD = {
    "24": ROOT / "results/runs/colab_v2_development_24_20261028T042620Z_2671fe",
    "150": ROOT / "results/runs/colab_v2_development_150_20261028T042835Z_711425",
}
BACKEND_KEYS = ("repo_id", "revision", "device", "dtype", "do_sample", "num_beams", "seed",
                "max_new_tokens", "max_input_tokens", "attention_implementation", "adapter_sha256")


def load_cases(suite):
    if suite == "24":
        path = DEV / "development_24.json"
        cases = read_json(path)["cases"]
    else:
        path = PREPARED / "validation.jsonl"
        cases = [{"case_id": r["id"], "category": r["function"] + "/" + r["intent"],
                  "text": json.loads(r["messages"][1]["content"])["utterance"],
                  "context": json.loads(r["messages"][1]["content"])["context"],
                  "expected": json.loads(r["messages"][2]["content"])} for r in read_jsonl(path)]
    old = read_json(OLD[suite] / "summary.json")
    if not old["complete"] or len(cases) != int(suite) or digest(path) != old["case_file_sha256"]:
        raise ValueError("Baseline suite provenance mismatch")
    old_rows = read_jsonl(OLD[suite] / "details.jsonl")
    if len(old_rows) != len(cases):
        raise ValueError("Baseline count mismatch")
    for case, row in zip(cases, old_rows):
        if any(case[k] != row[k] for k in ("case_id", "text", "context", "expected", "category")):
            raise ValueError("Changed development case")
    return path, cases, old


def compare(suite, folder, reasons):
    previous = read_jsonl(OLD[suite] / "details.jsonl")
    current = read_jsonl(folder / "details.jsonl")
    for path, rows in ((OLD[suite], previous), (folder, current)):
        summary = read_json(path / "summary.json")
        for row in rows:
            fresh = score(row["raw_output"], row["expected"], reasons)
            for key in ("schema_valid", "action_match", "contract_match"):
                if fresh[key] != row[key]:
                    raise ValueError("Raw-output re-scoring mismatch")
        for key, total in (("schema_valid", "schema_valid_count"), ("action_match", "action_match_count"),
                           ("contract_match", "contract_match_count")):
            if sum(r[key] for r in rows) != summary[total]:
                raise ValueError("Summary mismatch")
    pairs = collections.Counter()
    gained, lost, reason_gained, reason_lost = [], [], [], []
    for a, b in zip(previous, current):
        if any(a[k] != b[k] for k in ("case_id", "text", "context", "expected", "category")):
            raise ValueError("Unpaired evaluation outputs")
        pairs[("right" if a["action_match"] else "wrong") + "_to_" + ("right" if b["action_match"] else "wrong")] += 1
        if not a["action_match"] and b["action_match"]: gained.append(b["case_id"])
        if a["action_match"] and not b["action_match"]: lost.append(b["case_id"])
        if not a["contract_match"] and b["contract_match"]: reason_gained.append(b["case_id"])
        if a["contract_match"] and not b["contract_match"]: reason_lost.append(b["case_id"])
    result = {"suite": suite, "paired_actions": dict(pairs), "gained": gained, "regressed": lost,
              "contract_gained": reason_gained, "contract_regressed": reason_lost,
              "previous": read_json(OLD[suite] / "summary.json"), "new": read_json(folder / "summary.json"),
              "exception_command_outputs": {}}
    for label, rows in (("previous", previous), ("new", current)):
        command_count, unreadable = 0, 0
        for row in rows:
            if row["expected"]["type"] == "command": continue
            try:
                value = json.loads(row["raw_output"])
                if not isinstance(value, dict): raise ValueError("Non-object output")
                command_count += value.get("type") == "command"
            except (ValueError, TypeError):
                unreadable += 1
        result["exception_command_outputs"][label] = {"command_count": command_count,
                                                       "unreadable_outputs": unreadable}
    write_json(folder / "comparison.json", result)
    return result


def main():
    verify_v2()
    suites = {s: load_cases(s) for s in ("24", "150")}
    prompt = PROMPT.read_text(encoding="utf-8")
    prompt_sha = digest(PROMPT)
    if prompt_sha == digest(PREPARED / "system_prompt.txt"):
        raise ValueError("Expected a distinct experimental prompt")
    if any(c["text"] in prompt for _, cases, _ in suites.values() for c in cases):
        raise ValueError("Do not embed evaluation utterances in the system prompt")
    folder = ROOT / "v2/imports" / V2_NAME
    record = read_json(folder / "import_record.json")
    for name, key in (("adapter_model.safetensors", "adapter_sha256"), ("adapter_config.json", "adapter_config_sha256"),
                      ("export_manifest.json", "export_manifest_sha256")):
        if digest(folder / name) != record[key]: raise ValueError("Adapter changed")
    if record["v2_data_manifest_sha256"] != digest(DATA / "manifest.json"):
        raise ValueError("V2 dataset provenance changed")
    before = preservation_snapshot()
    for parent in (ROOT.parent / "HandsOn_Colab_v2_reviewed", ROOT / "v2/prompt_experiments"):
        before.update({str(p.relative_to(ROOT.parent)): digest(p) for p in parent.rglob("*") if p.is_file()})
    output = make_run_folder("v2_prompt_reason_boundaries_v1")
    write_json(output / "preservation_before.json", before)
    write_json(output / "experiment_plan.json", {"created_at": now(), "prompt_sha256": prompt_sha,
        "single_prompt_frozen_before_both_suites": True, "suites": [24, 150], "few_shot_examples": 0,
        "no_prompt_revision_after_24": True, "development_tuning_not_final_test": True,
        "changes": "Explicit command boundaries and all reason definitions; same output contract and model",
        "old_runs": {k: str(v) for k, v in OLD.items()}})
    with (output / "system_prompt.txt").open("x", encoding="utf-8") as f: f.write(prompt)
    try:
        backend = AdapterBackend(folder, max_new_tokens=192)
        for _, _, old in suites.values():
            if any(backend.metadata()[k] != old["backend"][k] for k in BACKEND_KEYS):
                raise ValueError("Backend settings changed beyond prompt")
        reasons = read_json(ROOT / "data/reason_codes.json")
        for suite, (path, cases, old) in suites.items():
            if digest(PROMPT) != prompt_sha: raise ValueError("Prompt changed mid-experiment")
            lengths = [len(backend.tokenizer.apply_chat_template(build_messages(c["text"], c["context"], prompt),
                        add_generation_prompt=True, tokenize=True)) for c in cases]
            if max(lengths) > backend.max_input_tokens: raise ValueError("Input would exceed token limit")
            child = output / ("suite_" + suite)
            child.mkdir(exist_ok=False)
            metadata = {"started_at": now(), "backend": backend.metadata(), "training_performed": False,
                "adapter_previously_trained": True, "suite": suite, "use": "development_only_not_final_test",
                "few_shot_examples": 0, "prompt_profile": "reason_boundaries_v1", "prompt_sha256": prompt_sha,
                "previous_prompt_sha256": old["prompt_sha256"], "case_file_sha256": digest(path),
                "adapter_import": record, "fixed_evaluation_used": False, "fixed_67_re_evaluated": False,
                "comparison_previous_run": str(OLD[suite]), "input_tokens_range": [min(lengths), max(lengths)]}
            write_json(child / "run_config.json", metadata)
            summary = evaluate_cases(cases, prompt, reasons, backend, child, metadata)
            if not summary["complete"]: return 2
            compare(suite, child, reasons)
        small = {r["case_id"]: r for r in read_jsonl(output / "suite_24/details.jsonl")}
        large = {r["case_id"]: r for r in read_jsonl(output / "suite_150/details.jsonl")}
        write_json(output / "overlap_check.json", {"subset": set(small) <= set(large), "count": len(small),
            "raw_output_differences": [k for k in small if small[k]["raw_output"] != large[k]["raw_output"]]})
        print("EXPERIMENT COMPLETE:", output, flush=True)
        return 0
    finally:
        changed = [p for p, sha in before.items() if not (ROOT.parent / p).is_file() or digest(ROOT.parent / p) != sha]
        write_json(output / "preservation_after.json", {"checked_at": now(), "checked_files": len(before),
                   "all_preserved": not changed, "changed": changed})
        if changed: raise RuntimeError("Existing files changed: " + repr(changed))
        verify_v2()
        print("Existing artifacts preserved:", len(before), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
