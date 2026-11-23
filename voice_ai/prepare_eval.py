"""Select only already-held-out rows. No training rows become evaluation data."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "outputs/01a0f613-aa16-7462-8e47-4c093273a793/hands_on_dataset_20261015/eval_commands.csv"
LABELS = {
    ("session_control", "start"): "시작",
    ("step_control", "complete"): "완료",
    ("step_control", "repeat"): "반복",
    ("step_control", "undo_complete"): "직전 완료 취소",
    ("session_control", "pause"): "일시정지",
    ("session_control", "resume"): "재개",
}

def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    cases = []
    for row in rows:
        key = (row["function"], row["intent"])
        if key not in LABELS and row["function"] not in ("clarification", "no_op"):
            continue
        target = json.loads(row["target"])
        cases.append({
            "case_id": row["id"], "category": LABELS.get(key, "모호한 발화" if row["function"] == "clarification" else "부정·미완료·무관"),
            "text": row["utterance"], "context": json.loads(row["context"]),
            "expected": target, "source_id": row["id"], "source_split": "eval",
            "template_group": row["template_group"], "source_type": "synthetic_text",
        })
    assert len(cases) == 67
    assert len({case["case_id"] for case in cases}) == 67
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    (folder / "evaluation_cases.json").write_text(json.dumps({
        "name": "HandsOn voice AI preparation fixed evaluation", "version": "1.0",
        "count": 67, "use": "held_out_evaluation_only", "audio_collected": False, "cases": cases,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    with (folder / "recording_sheet.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "category", "reference_text", "audio_file", "speaker_alias", "noise_condition", "actual_stt_text", "stt_latency_ms", "notes"])
        for case in cases:
            writer.writerow([case["case_id"], case["category"], case["text"], "", "", "", "", "", "실제 녹음 및 STT 시험 전"])
    lines = ["# 고정 평가 문장 67건", "", "기존 제출 데이터의 평가 분할에서만 선정했다. 모두 합성 텍스트이며 실제 녹음 전이다. 학습·프롬프트 튜닝에 사용하지 않는다.", "", "문장만 보지 말고 각 사례의 상태 맥락을 함께 입력한다. 전체 맥락과 정답 JSON은 evaluation_cases.json에 있다.", ""]
    for category in dict.fromkeys(case["category"] for case in cases):
        lines += ["## " + category, "", "| ID | 입력 문장 | 세션 맥락 | 기대 결과 |", "|---|---|---|---|"]
        for case in cases:
            if case["category"] != category:
                continue
            expected = case["expected"]
            label = (expected["function"] + " " + json.dumps(expected["arguments"], ensure_ascii=False)) if expected["type"] == "command" else expected["type"] + " / " + str(expected["reason"])
            context = case["context"]
            context_label = str(context.get("session_state")) + "; 현재 단계=" + str(context.get("current_step"))
            lines.append("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in [case["case_id"], case["text"], context_label, label]) + " |")
        lines.append("")
    (folder / "EVALUATION_CASEBOOK.md").write_text("\n".join(lines), encoding="utf-8")
    print("Prepared 67 fixed evaluation cases and an unfilled audio recording sheet")

if __name__ == "__main__":
    main()
