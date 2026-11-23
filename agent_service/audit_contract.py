#!/usr/bin/env python3
"""기존 학습 계약·분할·결과를 읽어 새 감사 보고서 한 개만 생성한다.

표준 라이브러리만 사용한다. 모델 로드, 추론, 학습, 네트워크 요청은 하지
않는다. 보고서에는 예문·문맥·정답 원문이나 모델의 개별 출력을 넣지 않는다.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import types
import unicodedata


BASELINE = Path("hands_on_llama_baseline")
DATA = BASELINE / "v2/data_reviewed_r1"
SUMMARY_PATHS = {
    "v1": BASELINE / "results/runs/colab_lora_development_150_20261026T032750Z_849681/summary.json",
    "v2": BASELINE / "results/runs/colab_v2_development_150_20261028T042835Z_711425/summary.json",
    "v3": BASELINE / "results/runs/colab_v3_development_150_20261028T064253Z_eed201/summary.json",
}
ADAPTER_DIRS = {
    "v1": BASELINE / "colab_imports/import_20261026T031817Z_692504",
    "v2": BASELINE / "v2/imports/import_20261028T042551Z_6594c1",
    "v3": BASELINE / "v3/imports/import_20261028T063926Z_2b45b1",
}


class AuditError(Exception):
    """원문을 노출하지 않고 감사 중단 사유만 전달한다."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AuditError(f"JSON 파일을 읽을 수 없습니다: {path.name} ({type(exc).__name__})") from None


def provenance(root: Path, relative: Path) -> dict:
    path = root / relative
    return {"path": relative.as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}


def load_contract(path: Path):
    """json만 import하는 기존 순수 계약 모듈을 로드한다. 앱·모델은 로드하지 않는다."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name != "json" for alias in node.names):
            raise AuditError("기존 계약의 import 범위가 변경되었습니다. 감사 코드를 검토하세요.")
        if isinstance(node, ast.ImportFrom):
            raise AuditError("기존 계약에 새로운 import가 있습니다. 감사 코드를 검토하세요.")
    module = types.ModuleType("handson_existing_contract_audit")
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


def normalized(text: str) -> str:
    """원문을 출력하지 않고 NFC·공백 정규화 후 정확 중복을 확인한다."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalized(text).encode("utf-8")).hexdigest()


def read_records(path: Path, contract, reasons: dict) -> list[dict]:
    records = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    raise AuditError(f"{path.name} {line_number}행이 비어 있습니다.")
                try:
                    row = json.loads(line)
                    messages = row["messages"]
                    user_messages = [m for m in messages if m.get("role") == "user"]
                    answers = [m for m in messages if m.get("role") == "assistant"]
                    if len(user_messages) != 1 or len(answers) != 1:
                        raise ValueError("message cardinality")
                    user = json.loads(user_messages[0]["content"])
                    utterance = user["utterance"]
                    if not isinstance(utterance, str) or not utterance.strip():
                        raise ValueError("utterance type")
                    if not isinstance(row["id"], str) or not isinstance(row["template_group"], str):
                        raise ValueError("identifier type")
                    target = contract.parse_prediction(answers[0]["content"], reasons)
                    records.append({
                        "id": row["id"], "template_group": row["template_group"],
                        "text_hash": text_hash(utterance), "target": target,
                    })
                except (ValueError, TypeError, KeyError, AttributeError):
                    raise AuditError(f"{path.name} {line_number}행의 구조 또는 기존 출력 계약이 유효하지 않습니다.") from None
    except OSError as exc:
        raise AuditError(f"자료를 읽을 수 없습니다: {path.name} ({type(exc).__name__})") from None
    return records


def sorted_counter(counter: Counter) -> dict:
    return dict(sorted(counter.items()))


def distribution(records: list[dict]) -> dict:
    types_count = Counter()
    functions = Counter()
    actions = defaultdict(Counter)
    topics = Counter()
    sensors = Counter()
    actuator_states = Counter()
    reasons = defaultdict(Counter)
    unsupported = Counter()
    for row in records:
        target = row["target"]
        kind, function, args = target["type"], target["function"], target["arguments"]
        types_count[kind] += 1
        if kind != "command":
            reasons[kind][target["reason"]] += 1
            continue
        functions[function] += 1
        if "action" in args:
            actions[function][args["action"]] += 1
        if function == "step_control" and args.get("action") == "help":
            topics[args["topic"]] += 1
        if function == "read_sensor":
            sensors[args["sensor"]] += 1
        if function == "set_actuator":
            actuator_states[args["state"]] += 1
        # 현재 legacy 데모의 실행 범위다. 새 서비스의 목표 지원 목록이 아니다.
        if function in {"set_actuator", "record_observation"}:
            unsupported[function] += 1
        elif function == "read_sensor" and args["sensor"] not in {"temperature", "voltage", "all"}:
            unsupported["read_sensor/" + args["sensor"]] += 1
    unsupported_count = sum(unsupported.values())
    return {
        "rows": len(records), "types": sorted_counter(types_count),
        "functions": sorted_counter(functions),
        "actions": {key: sorted_counter(value) for key, value in sorted(actions.items())},
        "help_topics": sorted_counter(topics), "sensor_arguments": sorted_counter(sensors),
        "actuator_states": sorted_counter(actuator_states),
        "reasons": {key: sorted_counter(value) for key, value in sorted(reasons.items())},
        "legacy_demo_unsupported": {
            "scope": "hands_on_app_gateway/engine.py의 현재 데모 실행 지원 범위",
            "target_version": "legacy-demo-gateway-v1",
            "criteria": {"blocked_functions": ["record_observation", "set_actuator"],
                         "supported_read_sensors": ["all", "temperature", "voltage"]},
            "by_target": sorted_counter(unsupported), "rows": unsupported_count,
            "all_training_rows": len(records), "command_rows": types_count["command"],
            "fraction_of_all_rows": unsupported_count / len(records),
            "fraction_of_command_rows": unsupported_count / types_count["command"],
            "note": "학습 라벨 오류 판정이 아니라 넓은 학습 계약과 제한된 데모 실행 범위의 대조다.",
        },
    }


def overlap(training: list[dict], development: list[dict]) -> dict:
    intersections = {}
    for key in ("id", "text_hash", "template_group"):
        train_values = {row[key] for row in training}
        dev_values = {row[key] for row in development}
        intersections[key] = len(train_values & dev_values)
    return {
        "training_rows": len(training), "development_rows": len(development),
        "overlap_counts": intersections,
        "exact_overlap_detected": any(intersections.values()),
        "text_comparison": "NFC 및 공백 정규화한 발화의 SHA-256 정확 일치",
        "warning": "정확 중복 검사이며 의미적 독립성·현장 발화 대표성을 증명하지 않는다.",
    }


def historical_result(root: Path, version: str) -> dict:
    summary_relative = SUMMARY_PATHS[version]
    summary = read_json(root / summary_relative)
    backend = summary.get("backend", {})
    adapter_relative = ADAPTER_DIRS[version]
    adapter_path = root / adapter_relative
    record = read_json(adapter_path / "import_record.json")
    config = read_json(adapter_path / "adapter_config.json")
    export = read_json(adapter_path / "export_manifest.json")
    actual_hash = sha256(adapter_path / "adapter_model.safetensors")
    config_hash = sha256(adapter_path / "adapter_config.json")
    export_hash = sha256(adapter_path / "export_manifest.json")
    safe_training_keys = ("base_repo", "base_revision", "epochs", "train_count", "unique_training_count",
                          "validation_count", "rank", "alpha", "dropout", "learning_rate", "micro_batch",
                          "accumulation", "optimizer_steps", "quantized", "fixed_evaluation_used",
                          "procedure_generation_trained", "prompt_sha256")
    training = export.get("training_config", {})
    metrics_keys = ("use", "requested_count", "evaluated_count", "schema_valid_count", "action_match_count",
                    "contract_match_count", "action_match_rate", "contract_match_rate", "complete",
                    "text_inference_median_ms", "text_inference_p95_ms", "fixed_evaluation_used",
                    "prompt_profile", "prompt_sha256", "case_file_sha256")
    return {
        "summary_source": provenance(root, summary_relative),
        "metrics": {key: summary.get(key) for key in metrics_keys},
        "backend": {key: backend.get(key) for key in ("repo_id", "revision", "device", "dtype", "quantized")},
        "adapter_directory": adapter_relative.as_posix(),
        "adapter_sha256": actual_hash,
        "adapter_config_source": provenance(root, adapter_relative / "adapter_config.json"),
        "import_record_source": provenance(root, adapter_relative / "import_record.json"),
        "export_manifest_source": provenance(root, adapter_relative / "export_manifest.json"),
        "hash_checks": {
            "summary_adapter_matches": actual_hash == backend.get("adapter_sha256"),
            "import_adapter_matches": actual_hash == record.get("adapter_sha256"),
            "import_config_matches": config_hash == record.get("adapter_config_sha256"),
            "import_export_matches": export_hash == record.get("export_manifest_sha256"),
        },
        "lora_config": {key: config.get(key) for key in ("peft_type", "r", "lora_alpha", "lora_dropout", "target_modules", "bias")},
        "training_config": {key: training[key] for key in safe_training_keys if key in training},
        "note": "기존 결과 참조이며 이번 감사에서 추론·학습·평가를 실행하지 않았다.",
    }


def build_report(root: Path) -> dict:
    required = [BASELINE / "contract.py", BASELINE / "data/reason_codes.json", DATA / "train.jsonl",
                DATA / "validation.jsonl", DATA / "manifest.json", DATA / "leakage_audit.json",
                DATA / "system_prompt.txt", Path("hands_on_app_gateway/engine.py")]
    for relative in required:
        if not (root / relative).is_file():
            raise AuditError(f"필수 근거 파일이 없습니다: {relative.as_posix()}")
    contract = load_contract(root / BASELINE / "contract.py")
    reasons = read_json(root / BASELINE / "data/reason_codes.json")
    manifest = read_json(root / DATA / "manifest.json")
    training = read_records(root / DATA / "train.jsonl", contract, reasons)
    development = read_records(root / DATA / "validation.jsonl", contract, reasons)
    counts = distribution(training)
    if len(training) != manifest.get("unique_training_count") or len(development) != manifest.get("validation_count"):
        raise AuditError("입력 건수가 보존된 v2 manifest와 다릅니다.")
    relevant_hashes = {
        name: sha256(root / DATA / name) == manifest.get("files", {}).get(name)
        for name in ("train.jsonl", "validation.jsonl", "system_prompt.txt")
    }
    historical = {version: historical_result(root, version) for version in SUMMARY_PATHS}
    split = overlap(training, development)
    checks = {
        "expected_reviewed_v2_3350_rows": len(training) == 3350,
        "expected_development_150_rows": len(development) == 150,
        "manifest_files_match": all(relevant_hashes.values()),
        "no_development_exact_overlap": not split["exact_overlap_detected"],
        "historical_adapter_hashes_match": all(all(row["hash_checks"].values()) for row in historical.values()),
    }
    return {
        "format": "handson-command-contract-audit-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "기존 계약·데이터·결과 읽기 전용 감사; 새 성능 평가 아님",
        "privacy": {"raw_utterances_exported": False, "contexts_exported": False,
                    "individual_predictions_exported": False, "network_used": False},
        "sources": [provenance(root, relative) for relative in required],
        "contract": {
            "fields": sorted(contract.FIELDS), "session_actions": sorted(contract.SESSIONS),
            "step_actions": sorted(contract.STEPS), "help_topics": sorted(contract.TOPICS),
            "sensor_arguments": sorted(contract.SENSORS), "reason_codes": reasons,
            "additional_functions": {"validate_current_step": {},
                                     "set_actuator": {"device": ["led"], "state": ["off", "on"]},
                                     "record_observation": {"text": "비어 있지 않은 원본 관찰 문장"}},
            "intent_and_execution_separated": True,
        },
        "distribution": counts, "development_split": split,
        "manifest_hash_checks": relevant_hashes,
        "preserved_manifest": {key: manifest.get(key) for key in (
            "version", "revision", "unique_training_count", "training_exposures", "optimizer_updates",
            "validation_count", "fixed_evaluation_used_for_training", "start_from")},
        "prior_fixed_evaluation_audit": read_json(root / DATA / "leakage_audit.json"),
        "historical_model_results": historical, "checks": checks,
        "passed": all(checks.values()),
        "limitations": [
            "고정 평가 원문을 새로 실행하거나 재채점하지 않음; 기존 exclusion 감사 기록을 참조함.",
            "모델·GPU·음성·실물 장치 미사용; 앱 실행 성공률·현장 안전성을 측정하지 않음.",
            "960개 실행 미지원 집계는 보존된 legacy gateway의 범위와 학습 대상의 대조임.",
            "학습 계약을 데모 범위에 맞추려고 예문·정답·기존 결과를 삭제하거나 수정하지 않음.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="기존 hands_on_llama_baseline과 gateway가 있는 프로젝트 폴더")
    parser.add_argument("--output", type=Path, required=True,
                        help="존재하지 않는 새 결과 폴더. 그 안에 report.json 한 개만 생성")
    args = parser.parse_args(argv)
    root = args.source_root.expanduser().resolve()
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        print("감사 중단: 출력 폴더가 이미 존재합니다. 새 경로를 지정하세요.", file=sys.stderr)
        return 2
    try:
        report = build_report(root)
        output.mkdir(parents=True, exist_ok=False)
        with (output / "report.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except (AuditError, OSError, ValueError, AttributeError) as exc:
        # 개별 예문·문맥·모델 출력은 예외 메시지로도 내보내지 않는다.
        message = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
        print("감사 중단: " + message, file=sys.stderr)
        return 2
    print(json.dumps({"report": str(output / "report.json"), "passed": report["passed"],
                      "training_rows": report["distribution"]["rows"],
                      "legacy_unsupported_rows": report["distribution"]["legacy_demo_unsupported"]["rows"],
                      "development_overlap": report["development_split"]["overlap_counts"]}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
