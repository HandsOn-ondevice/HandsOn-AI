"""One-time held-out fixed-160 evaluation of a chosen adapter (v2 baseline or a v4 candidate).

Rule: run only after the candidate is chosen on development data, once per model. Never tune on these results.
Same concise prompt, greedy decoding and MPS FP16 backend as the development evaluations.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, digest, evaluate_cases, make_run_folder, now, read_json, write_json
from lora import AdapterBackend
from lora_data import PREPARED, verify_prepared

FIXED = ROOT / "data/evaluation_160.json"
ADAPTERS = {"v2": ROOT / "v2/imports/import_20261028T042551Z_6594c1",
            "v4_all": ROOT / "v4/imports/import_20261118T071933Z_223252"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(ADAPTERS), required=True)
    args = parser.parse_args()
    previous = sorted((ROOT / "results/runs").glob(f"fixed160_{args.model}_*"))
    if previous:
        raise SystemExit("Fixed-160 already evaluated for this model: " + previous[-1].name + " (run once only)")
    verify_prepared()
    folder = ADAPTERS[args.model]
    cases = read_json(FIXED)["cases"]
    if len(cases) != 160: raise ValueError("Fixed suite must have 160 cases")
    backend = AdapterBackend(folder, max_new_tokens=192)
    output = make_run_folder(f"fixed160_{args.model}")
    metadata = {"started_at": now(), "backend": backend.metadata(), "suite": "fixed_160",
                "use": "held-out final comparison; candidate chosen on development-150 before this run",
                "model": args.model, "adapter_folder": folder.name,
                "prompt_profile": "concise", "prompt_sha256": digest(PREPARED / "system_prompt.txt"),
                "case_file_sha256": digest(FIXED), "few_shot_examples": 0, "fixed_evaluation_used": True}
    write_json(output / "run_config.json", metadata)
    summary = evaluate_cases(cases, (PREPARED / "system_prompt.txt").read_text(encoding="utf-8"),
                             read_json(ROOT / "data/reason_codes.json"), backend, output, metadata)
    verify_prepared()
    print("Results:", output)
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
