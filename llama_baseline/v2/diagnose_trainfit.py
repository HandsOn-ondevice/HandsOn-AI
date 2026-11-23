"""Evaluate v1 on a fixed stratified sample of its own training rows. NOT a held-out score."""
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, digest, evaluate_cases, make_run_folder, now, read_json, write_json
from lora import AdapterBackend
from lora_data import PREPARED, read_jsonl, verify_prepared

V2 = ROOT / "v2"
SEED = 20261026


def snapshot():
    paths = []
    for parent in (ROOT / "data", ROOT / "development", ROOT / "lora_data", ROOT / "colab_imports",
                   ROOT / "results/runs", ROOT / "colab", ROOT.parent / "HandsOn_Colab"):
        paths.extend(path for path in parent.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    paths += [ROOT / "build_colab_bundle.py", ROOT / "colab_local.py", ROOT / "lora.py"]
    return {str(path.relative_to(ROOT.parent)): digest(path) for path in sorted(set(paths))}


def verify_preserved():
    manifest = read_json(V2 / "v1_preservation.json")
    for relative, expected in manifest["files"].items():
        if digest(ROOT.parent / relative) != expected:
            raise ValueError("Pre-existing v1 artifact changed: " + relative)
    verify_prepared()
    return manifest


def sample_groupwise(candidates, amount, rng):
    grouped = collections.defaultdict(list)
    for row in candidates:
        grouped[row["template_group"]].append(row)
    queues = [rng.sample(grouped[key], len(grouped[key])) for key in sorted(grouped)]
    selected = []
    while len(selected) < amount:
        for queue in queues:
            if queue and len(selected) < amount:
                selected.append(queue.pop())
    return selected


def prepare():
    verify_prepared()
    V2.mkdir(exist_ok=True)
    if not (V2 / "v1_preservation.json").exists():
        write_json(V2 / "v1_preservation.json", {"created_at": now(), "files": snapshot()})
    verify_preserved()
    if (V2 / "trainfit_90.json").exists():
        return read_json(V2 / "trainfit_90.json")["cases"]
    data = read_jsonl(PREPARED / "train.jsonl")
    rng = random.Random(SEED)
    selections = []
    for function, intent, n in [("session_control", "start", 8), ("session_control", "pause", 8),
          ("session_control", "resume", 8), ("step_control", "complete", 8),
          ("step_control", "repeat", 8), ("step_control", "undo_complete", 8),
          ("no_op", "not_done", 10), ("no_op", "negated", 10),
          ("clarification", "ambiguous_action", 10), ("read_sensor", None, 3),
          ("validate_current_step", None, 3), ("set_actuator", None, 3), ("record_observation", None, 3)]:
        candidates = [row for row in data if row["function"] == function and (intent is None or row["intent"] == intent)]
        selections.extend(sample_groupwise(candidates, n, rng))
    rng.shuffle(selections)
    cases = []
    for row in selections:
        user = json.loads(row["messages"][1]["content"])
        cases.append({"case_id": row["id"], "category": row["function"] + "/" + row["intent"],
                      "text": user["utterance"], "context": user["context"],
                      "expected": json.loads(row["messages"][2]["content"]), "template_group": row["template_group"],
                      "usage": "training-fit diagnosis; NOT validation or final test"})
    if len(cases) != 90 or len({case["case_id"] for case in cases}) != 90:
        raise ValueError("Expected 90 distinct original training examples")
    write_json(V2 / "trainfit_90.json", {"created_at": now(), "seed": SEED, "count": 90,
               "source_sha256": digest(PREPARED / "train.jsonl"), "cases": cases,
               "warning": "These inputs were used in v1 training; results are training-fit diagnostics, not generalization accuracy."})
    return cases


def main():
    cases = prepare()
    selected = read_json(ROOT / "colab_imports/latest_completed.json")["path"]
    folder = ROOT / "colab_imports" / selected
    record = read_json(folder / "import_record.json")
    if digest(folder / "adapter_model.safetensors") != record["adapter_sha256"]:
        raise ValueError("v1 adapter hash mismatch")
    backend = AdapterBackend(folder)
    output = make_run_folder("v1_training_fit_90")
    metadata = {"started_at": now(), "backend": backend.metadata(), "training_performed": False,
                "adapter_previously_trained": True, "use": "training_fit_only_not_generalization",
                "sample_file_sha256": digest(V2 / "trainfit_90.json"), "few_shot_examples": 0,
                "source_training_sha256": digest(PREPARED / "train.jsonl"),
                "prompt_sha256": digest(PREPARED / "system_prompt.txt"), "fixed_evaluation_used": False}
    write_json(output / "run_config.json", metadata)
    summary = evaluate_cases(cases, (PREPARED / "system_prompt.txt").read_text(encoding="utf-8"),
                             read_json(ROOT / "data/reason_codes.json"), backend, output, metadata)
    verify_preserved()
    write_json(V2 / "diagnostic_result.json", {"path": str(output.relative_to(ROOT)),
               "summary_sha256": digest(output / "summary.json"), "complete": summary["complete"],
               "v1_preserved": True, "generalization_score": False})
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
