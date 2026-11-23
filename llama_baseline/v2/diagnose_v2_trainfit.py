"""Read-only v2 inference on the exact v1 training-fit 90; save a new run only."""
import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")

from baseline import ROOT, MODEL_DIR, digest, evaluate_cases, make_run_folder, now, read_json, write_json
from lora import AdapterBackend
from lora_data import PREPARED, read_jsonl
from v2.diagnose_trainfit import snapshot
from v2.prepare_v2 import DATA, verify_v2

V1_RUN = ROOT / "results/runs/v1_training_fit_90_20261026T034156Z_115992"
V2_NAME = "import_20261028T042551Z_6594c1"


def check_inputs():
    verify_v2()
    source = ROOT / "v2/trainfit_90.json"
    cases = read_json(source)["cases"]
    previous = read_json(V1_RUN / "summary.json")
    assert previous["complete"] and len(cases) == 90
    assert digest(source) == previous["sample_file_sha256"]
    assert digest(PREPARED / "system_prompt.txt") == previous["prompt_sha256"]
    training = read_jsonl(DATA / "train.jsonl")
    rows = {r["id"]: r for r in training}
    original = {r["id"]: r for r in read_jsonl(PREPARED / "train.jsonl")}
    exposed = {training[i]["id"]
               for i in set(read_json(DATA / "training_plan.json")["indices"])}
    prior_details = {r["case_id"]: r for r in read_jsonl(V1_RUN / "details.jsonl")}
    for case in cases:
        row = rows[case["case_id"]]
        assert row == original[case["case_id"]]
        assert case["case_id"] in exposed
        user = json.loads(row["messages"][1]["content"])
        assert (case["text"], case["context"], case["expected"]) == (
            user["utterance"], user["context"], json.loads(row["messages"][2]["content"]))
        for key in ("text", "context", "expected", "category"):
            assert case[key] == prior_details[case["case_id"]][key]
    folder = ROOT / "v2/imports" / V2_NAME
    record = read_json(folder / "import_record.json")
    assert record["v2_data_manifest_sha256"] == digest(DATA / "manifest.json")
    for filename, key in (("adapter_model.safetensors", "adapter_sha256"),
                          ("adapter_config.json", "adapter_config_sha256"),
                          ("export_manifest.json", "export_manifest_sha256")):
        assert digest(folder / filename) == record[key]
    return cases, previous, folder, record


def preservation_snapshot():
    files = snapshot()
    for parent in (MODEL_DIR, ROOT / "v2/imports", ROOT / "v2/data",
                   DATA, ROOT / "lora_runs"):
        for path in parent.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files[str(path.relative_to(ROOT.parent))] = digest(path)
    files[str((ROOT / "v2/trainfit_90.json").relative_to(ROOT.parent))] = digest(ROOT / "v2/trainfit_90.json")
    return files


def main():
    cases, previous, folder, record = check_inputs()
    before = preservation_snapshot()
    output = make_run_folder("v2_training_fit_90")
    write_json(output / "preservation_before.json", before)
    try:
        backend = AdapterBackend(folder, max_new_tokens=192)
        for key in ("repo_id", "revision", "device", "dtype", "do_sample", "num_beams",
                    "seed", "max_new_tokens", "max_input_tokens", "attention_implementation"):
            assert backend.metadata()[key] == previous["backend"][key], key
        metadata = {"started_at": now(), "backend": backend.metadata(),
                    "training_performed": False, "adapter_previously_trained": True,
                    "use": "training_fit_only_not_generalization", "few_shot_examples": 0,
                    "sample_file_sha256": digest(ROOT / "v2/trainfit_90.json"),
                    "source_training_sha256": digest(PREPARED / "train.jsonl"),
                    "v2_training_sha256": digest(DATA / "train.jsonl"),
                    "prompt_sha256": digest(PREPARED / "system_prompt.txt"),
                    "all_90_confirmed_in_actual_v2_schedule": True,
                    "adapter_import": record, "fixed_evaluation_used": False,
                    "development_evaluation_used": False, "comparison_v1_run": str(V1_RUN)}
        write_json(output / "run_config.json", metadata)
        summary = evaluate_cases(cases, (PREPARED / "system_prompt.txt").read_text(encoding="utf-8"),
                                 read_json(ROOT / "data/reason_codes.json"), backend, output, metadata)
        return 0 if summary["complete"] else 2
    finally:
        changed = [p for p, sha in before.items()
                   if not (ROOT.parent / p).is_file() or digest(ROOT.parent / p) != sha]
        write_json(output / "preservation_after.json", {"checked_at": now(),
                   "checked_files": len(before), "all_preserved": not changed, "changed": changed})
        if changed:
            raise RuntimeError("Existing artifacts changed: " + repr(changed))
        verify_v2()
        print("Existing models, data and results preserved:", len(before), "files", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
