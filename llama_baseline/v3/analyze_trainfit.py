"""Analyze a completed v3 training-fit run; no model calls or old-result edits."""
import collections
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, read_json
from lora_data import read_jsonl
from v3.diagnose_trainfit import recheck


def label(value):
    if value is None: return "invalid_output"
    if value["type"] != "command": return value["type"] + "/" + value["reason"]
    args = value["arguments"]
    action = args.get("action", args.get("sensor", args.get("state", "")))
    return value["function"] + ("/" + action if action else "")


def main():
    folder = Path(sys.argv[1]).resolve()
    if folder.parent != (ROOT / "results/runs").resolve() or not folder.name.startswith("v3_training_fit_90_240_"):
        raise ValueError("Expected a new v3 diagnostic run")
    result = {"training_fit_not_generalization": True, "suites": {}}
    for suite in ("original_90", "supplement_240"):
        rows = recheck(folder / suite)
        summary = read_json(folder / suite / "summary.json")
        groups = collections.defaultdict(list)
        for r in rows: groups[label(r["expected"])].append(r)
        confusion = collections.Counter((label(r["expected"]), label(r["actual"])) for r in rows if not r["contract_match"])
        result["suites"][suite] = {
            "summary": summary,
            "by_target": {k: {"count":len(v), "action":sum(r["action_match"] for r in v), "contract":sum(r["contract_match"] for r in v)} for k,v in groups.items()},
            "confusions": [{"expected":a,"actual":b,"count":n} for (a,b),n in confusion.items()],
            "noncommand_inputs": sum(r["expected"]["type"] != "command" for r in rows),
            "unwanted_commands_on_noncommand_inputs": sum(r["expected"]["type"] != "command" and r["actual"] is not None and r["actual"]["type"] == "command" for r in rows),
            "errors": [r for r in rows if not r["contract_match"]]}
    cases = {c["case_id"]: c for c in read_json(folder / "supplement_240/cases.json")["cases"]}
    side_groups = collections.defaultdict(list)
    for r in read_jsonl(folder / "supplement_240/details.jsonl"):
        side = r["case_id"].rsplit("_",1)[1]
        side_groups[(cases[r["case_id"]]["template_group"], side)].append(r)
    result["scenario_consistency"] = {"paired_frame_sides":len(side_groups),
        "different_correctness_between_two_scenarios": [
            {"frame":key[0],"side":key[1],"ids":[r["case_id"] for r in rs]}
            for key,rs in side_groups.items() if len({r["contract_match"] for r in rs}) > 1]}
    result["comparison_90"] = read_json(folder / "comparison_v2_v3_90.json")
    result["preservation"] = read_json(folder / "preservation_after.json")
    target = folder / "analysis.json"
    with target.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(target)
    for suite, data in result["suites"].items():
        print(suite, json.dumps({k:data[k] for k in ("by_target","confusions","noncommand_inputs","unwanted_commands_on_noncommand_inputs")},ensure_ascii=False))
    print('SCENARIO_CONSISTENCY',json.dumps(result["scenario_consistency"],ensure_ascii=False))


if __name__ == "__main__": main()
