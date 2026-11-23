"""V3 inference on original training90 and new training240. Never a test score."""
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
from baseline import ROOT, digest, evaluate_cases, make_run_folder, now, read_json, write_json
from contract import score
from lora import AdapterBackend
from lora_data import PREPARED, read_jsonl
from v2.diagnose_v2_trainfit import preservation_snapshot
from v3.prepare_v3 import DATA, verify_v3

V2_RUN = ROOT / "results/runs/v2_training_fit_90_20261028T044609Z_4f73fe"
V3_IMPORT = ROOT / "v3/imports/import_20261028T063926Z_2b45b1"
SETTINGS = ("repo_id", "revision", "device", "dtype", "do_sample", "num_beams",
            "seed", "max_new_tokens", "max_input_tokens", "attention_implementation")


def inputs():
    verify_v3()
    training = read_jsonl(DATA / "train.jsonl")
    indexed = {r["id"]: r for r in training}
    exposed = {training[i]["id"] for i in read_json(DATA / "training_plan.json")["indices"]}
    dev_ids = {r["id"] for r in read_jsonl(DATA / "validation.jsonl")}
    original = read_json(ROOT / "v2/trainfit_90.json")["cases"]
    previous = read_json(V2_RUN / "summary.json")
    assert previous["complete"] and previous["evaluated_count"] == 90
    assert digest(ROOT / "v2/trainfit_90.json") == previous["sample_file_sha256"]
    assert digest(DATA / "system_prompt.txt") == previous["prompt_sha256"]
    supplement = []
    for r in read_jsonl(DATA / "supplement_240.jsonl"):
        u = json.loads(r["messages"][1]["content"])
        supplement.append({"case_id": r["id"], "category": r["contrast_family"],
            "text": u["utterance"], "context": u["context"],
            "expected": json.loads(r["messages"][2]["content"]),
            "template_group": r["template_group"], "contrast_pair": r["contrast_pair"]})
    assert len(original) == 90 and len(supplement) == 240
    assert len({c["case_id"] for c in original + supplement}) == 330
    for c in original + supplement:
        assert c["case_id"] in exposed and c["case_id"] not in dev_ids
        r = indexed[c["case_id"]]
        u = json.loads(r["messages"][1]["content"])
        assert (c["text"], c["context"], c["expected"]) == (u["utterance"], u["context"], json.loads(r["messages"][2]["content"]))
    old = read_jsonl(V2_RUN / "details.jsonl")
    for c, r in zip(original, old):
        for k in ("case_id", "text", "context", "expected", "category"): assert c[k] == r[k]
    record = read_json(V3_IMPORT / "import_record.json")
    assert record["v3_data_manifest_sha256"] == digest(DATA / "manifest.json")
    for filename, key in (("adapter_model.safetensors", "adapter_sha256"),
                          ("adapter_config.json", "adapter_config_sha256"), ("export_manifest.json", "export_manifest_sha256")):
        assert digest(V3_IMPORT / filename) == record[key]
    exported = read_json(V3_IMPORT / "export_manifest.json")
    assert exported["training_status"]["status"] == "complete"
    assert exported["training_status"]["state"]["examples_seen"] == 5512
    return original, supplement, previous, record


def snapshot():
    files = preservation_snapshot()
    for parent in (ROOT / "v2", ROOT / "v3", ROOT.parent / "HandsOn_Colab_v2_reviewed", ROOT.parent / "HandsOn_Colab_v3_reviewed"):
        for p in parent.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                files[str(p.relative_to(ROOT.parent))] = digest(p)
    return files


def recheck(folder):
    rows = read_jsonl(folder / "details.jsonl")
    reasons = read_json(ROOT / "data/reason_codes.json")
    for r in rows:
        assert not r["inference_error"]
        for k, v in score(r["raw_output"], r["expected"], reasons).items(): assert r[k] == v
    summary = read_json(folder / "summary.json")
    assert summary["complete"]
    for k in ("schema_valid", "action_match", "contract_match"):
        assert sum(r[k] for r in rows) == summary[k + "_count"]
    return rows


def main():
    original, supplement, previous, record = inputs()
    import torch
    if not torch.backends.mps.is_available(): raise RuntimeError("MPS required for matched comparison; no CPU fallback")
    before = snapshot()
    output = make_run_folder("v3_training_fit_90_240")
    write_json(output / "preservation_before.json", before)
    print("Diagnostic root:", output, flush=True)
    try:
        backend = AdapterBackend(V3_IMPORT, max_new_tokens=192)
        for k in SETTINGS: assert backend.metadata()[k] == previous["backend"][k], k
        rows_by_suite = {}
        for suite, cases, source in (("original_90", original, ROOT / "v2/trainfit_90.json"),
                                     ("supplement_240", supplement, DATA / "supplement_240.jsonl")):
            folder = output / suite
            folder.mkdir(exist_ok=False)
            metadata = {"started_at": now(), "backend": backend.metadata(), "suite": suite,
                "training_performed": False, "adapter_previously_trained": True,
                "use": "training_fit_only_not_generalization", "few_shot_examples": 0,
                "prompt_profile": "concise", "prompt_sha256": digest(DATA / "system_prompt.txt"),
                "sample_file_sha256": digest(source), "v3_training_sha256": digest(DATA / "train.jsonl"),
                "all_cases_confirmed_in_actual_v3_schedule": True, "adapter_import": record,
                "fixed_evaluation_used": False, "development_evaluation_used": False,
                "comparison_v2_run": str(V2_RUN) if suite == "original_90" else None}
            write_json(folder / "run_config.json", metadata)
            write_json(folder / "cases.json", {"cases": cases, "use": "training_fit_only"})
            summary = evaluate_cases(cases, (DATA / "system_prompt.txt").read_text(),
                read_json(ROOT / "data/reason_codes.json"), backend, folder, metadata)
            if not summary["complete"]: return 2
            rows_by_suite[suite] = recheck(folder)
        old = recheck(V2_RUN)
        new = rows_by_suite["original_90"]
        comparison = {"v2_run": str(V2_RUN), "v3_run": str(output / "original_90"),
                      "same_inputs_settings_prompt": True, "training_fit_not_test": True}
        for k in ("action_match", "contract_match", "schema_valid"):
            comparison[k] = {"v2": sum(r[k] for r in old), "v3": sum(r[k] for r in new),
                "gained": [b["case_id"] for a,b in zip(old,new) if not a[k] and b[k]],
                "regressed": [b["case_id"] for a,b in zip(old,new) if a[k] and not b[k]]}
        write_json(output / "comparison_v2_v3_90.json", comparison)
        errors = {suite: [r for r in rows if not r["contract_match"]] for suite, rows in rows_by_suite.items()}
        write_json(output / "errors.json", errors)
        print("COMPARISON", json.dumps(comparison, ensure_ascii=False), flush=True)
    finally:
        changed = [p for p, expected in before.items() if not (ROOT.parent / p).is_file() or digest(ROOT.parent / p) != expected]
        write_json(output / "preservation_after.json", {"checked_at": now(), "checked_files": len(before), "all_preserved": not changed, "changed": changed})
        if changed: raise RuntimeError("Existing files changed: " + repr(changed))
        print("Preserved", len(before), "existing files. Results:", output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
