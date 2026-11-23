"""Re-score saved outputs, compare paired training rows, never run a model."""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, read_json
from contract import score
from lora_data import read_jsonl
from v2.diagnose_v2_trainfit import V1_RUN


def load_run(path):
    summary = read_json(path / "summary.json")
    rows = read_jsonl(path / "details.jsonl")
    assert summary["complete"] and len(rows) == summary["evaluated_count"]
    reasons = read_json(ROOT / "data/reason_codes.json")
    for row in rows:
        fresh = score(row["raw_output"], row["expected"], reasons)
        for key in ("schema_valid", "action_match", "contract_match"):
            assert fresh[key] == row[key]
    for field, total in (("schema_valid", "schema_valid_count"),
                         ("action_match", "action_match_count"),
                         ("contract_match", "contract_match_count")):
        assert sum(r[field] for r in rows) == summary[total]
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="New v2 training-fit run folder name")
    args = parser.parse_args()
    assert Path(args.run).name == args.run and args.run.startswith("v2_training_fit_90_")
    path = ROOT / "results/runs" / args.run
    old_summary, old_rows = load_run(V1_RUN)
    new_summary, new_rows = load_run(path)
    assert len(old_rows) == len(new_rows) == 90
    assert new_summary["sample_file_sha256"] == old_summary["sample_file_sha256"]
    assert new_summary["prompt_sha256"] == old_summary["prompt_sha256"]
    for old, new in zip(old_rows, new_rows):
        for key in ("case_id", "category", "text", "context", "expected"):
            assert old[key] == new[key]
    paired = collections.Counter(
        ("correct" if a["action_match"] else "wrong") + "_to_" +
        ("correct" if b["action_match"] else "wrong") for a, b in zip(old_rows, new_rows))
    groups = {}
    for label, select in (
        ("core_six", lambda r: r["category"].startswith(("session_control/", "step_control/"))),
        ("exceptions", lambda r: r["expected"]["type"] != "command"),
        ("auxiliary", lambda r: r["expected"]["type"] == "command" and not r["category"].startswith(("session_control/", "step_control/")))):
        groups[label] = {}
        for version, rows in (("v1", old_rows), ("v2", new_rows)):
            subset = [r for r in rows if select(r)]
            groups[label][version] = {"count": len(subset),
                "action_correct": sum(r["action_match"] for r in subset),
                "contract_correct": sum(r["contract_match"] for r in subset)}
    output = {"not_generalization_score": True, "v1_run": str(V1_RUN), "v2_run": str(path),
        "v1_summary": old_summary, "v2_summary": new_summary, "paired_actions": dict(paired),
        "groups": groups, "exception_command_outputs": {},
        "v2_errors": [r for r in new_rows if not r["contract_match"]],
        "v2_regressions": [b for a, b in zip(old_rows, new_rows) if a["action_match"] and not b["action_match"]]}
    for version, rows in (("v1", old_rows), ("v2", new_rows)):
        output["exception_command_outputs"][version] = sum(
            r["expected"]["type"] != "command" and json.loads(r["raw_output"]).get("type") == "command" for r in rows)
    with (path / "comparison_v1_v2.json").open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in output.items() if k not in ("v1_summary", "v2_summary", "v2_errors", "v2_regressions")}, ensure_ascii=False, indent=2))
    print("v2 errors:", json.dumps(output["v2_errors"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
