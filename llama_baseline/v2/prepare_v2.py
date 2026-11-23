"""Versioned synthetic augmentation. Never modify v1 or train on reserved/test rows."""
import collections
import copy
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, MODEL_DIR, digest, now, read_json, write_json
from contract import parse_prediction
from lora_data import PREPARED, read_jsonl, read_csv
from prepare_development import DATASET
from v2.diagnose_trainfit import V2, verify_preserved

DRAFT = V2 / "data"
DATA = V2 / "data_reviewed_r1"
REVIEW_REVISION = "v2-reviewed-r1"
REVIEW_STATUS = "assistant semantic review complete; structural checks passed; synthetic text data"
SEED = 20261026

# Each reviewed intent frame is expanded into five explicit synthetic situations.
# These are new training frames, not noun-replacements of the reserved templates.
NOT_DONE = [
    "{s}을 끝낸 건 아니고 아직 진행 중이야", "{s}의 남은 부분을 손보고 있는 중이야",
    "{s}이 마무리되려면 시간이 더 필요해", "{s}은 반쯤 했고 나머지는 손도 못 댔어",
    "{s}의 결과가 아직 나오지 않았어", "{s}이 완료됐다고 보고할 상태는 아니야",
    "{s}을 다 끝냈다는 내 보고는 아직 없었어", "{s}은 마지막 확인을 남겨 두고 있어",
    "{s} 중 빠진 항목이 남아 있어서 끝났다고 할 수 없어", "{s} 완료 표시는 보류해 줘 아직 만드는 중이거든",
    "지금 {s}에 쓰는 부품을 조립하고 있어 끝난 게 아니야", "{s}은 시작만 했지 완성한 건 아니야",
    "{s}에서 아직 처리하지 못한 항목이 남아 있어", "{s}이 끝나기 전이라 완료 보고를 할 수 없어",
    "{s}의 마지막 작업을 아직 수행하지 못했어", "{s}이 완성됐다는 뜻으로 받아들이면 안 돼 작업 중이야",
    "{s}은 아직 진행 중이고 완료 보고는 하지 않았어", "{s} 결과를 기다리고 있어서 마쳤다고 말할 수 없어",
    "완료라는 말은 아직 이르고 {s}을 고치는 중이야", "{s}에서 해야 할 일이 남아 있음을 알려 둘게",
    "{s} 작업 중이야 {ongoing_work} 아직 끝나지 않았어", "{s}을 끝내려다가 문제를 발견해서 마무리를 못 했어",
    "현재 {s}의 완성 여부는 미완료야", "{s}을 완료했다고 체크할 단계까지 도달하지 못했어",
    "{s}을 끝냈다는 확인을 아직 줄 수 없어", "작업 진척만 말할게 {s}은 계속 진행 중인 상태야",
    "{s}은 완성까지 한참 남았어", "{s}에 필요한 조립이 아직 끝나지 않은 상황이야",
    "{s}을 마쳤다고 할 수 없는 이유는 아직 남은 작업 때문이야", "완료됐다는 보고 대신 {s}이 미완성이라고 알려 줄게",
    "{s}을 다 한 줄 알았는데 보니 빠진 부품이 있어", "{s}을 완성하지 못해서 여기서 기다리는 중이야",
    "아직 {s}을 끝내지 못한 상태로 작업하고 있어", "{s}을 끝내려면 남은 확인 항목을 더 살펴봐야 해",
    "완료 보고는 아니야 {s}이 끝나지 않았다는 말이야", "{s}에 손댄 건 맞지만 작업을 끝낸 건 아니야",
    "{s}이 완료라고 말한 적은 없어 아직 조립 중이야", "{s} 마감까지 할 일이 남았다는 상황을 설명하는 거야",
    "나중에 완료됐다고 알려 줄게 지금 {s}은 작업 중이야", "{s}은 끝까지 수행하지 못한 채 준비하고 있어",
]

NEGATED = [
    ("ready", "{p}을 가동하라는 요청은 아니야"),
    ("ready", "{p}의 시작 처리는 하지 않았으면 해"),
    ("ready", "시작 버튼을 누르는 것처럼 {p}을 실행시키지는 마"),
    ("ready", "{p}을 시작하라는 내 요청은 철회할게"),
    ("ready", "{p}에 대한 실행 요청을 지금 내리는 게 아니야"),
    ("ready", "내가 {p}을 시작하라고 지시한 건 아니거든"),
    ("running", "{p}의 안내를 정지시키라는 말은 아니야"),
    ("running", "{p}에서 잠시 쉬자는 요청을 한 것은 아니야"),
    ("running", "일시정지 버튼을 누르듯 {p}을 멈추게 하지는 마"),
    ("running", "내 발언을 {p}의 중단 요청으로 해석하면 안 돼"),
    ("running", "{p}의 진행을 보관하고 멈추는 동작은 원하지 않아"),
    ("running", "{p}을 잠시 세우라는 요청은 취소할게"),
    ("paused", "{p}을 이어서 가동하는 처리는 원치 않아"),
    ("paused", "지금 {p}을 재개하라는 지시가 아니야"),
    ("paused", "멈춰 둔 {p}을 다시 돌려 주지는 마"),
    ("paused", "{p} 재개 버튼을 대신 누르지 않았으면 해"),
    ("paused", "{p}을 이어 달라는 요청은 거둬들일게"),
    ("running", "{s} 안내를 반복해 달라는 뜻은 아니야"),
    ("running", "{s}을 한 번 더 읽는 동작은 하지 않았으면 해"),
    ("running", "{s} 설명을 재생해 달라는 요청은 아니거든"),
    ("running", "내 말을 {s} 안내 반복 요청으로 받아들이지는 마"),
    ("running", "{s} 설명을 또 해 달라는 말은 거둘게"),
    ("running", "{s}을 재안내하라는 동작을 원한 게 아니야"),
    ("running", "{p}에서 직전 {last}의 완료 표시를 취소하라는 지시는 아니야"),
    ("running", "{p}에서 바로 앞 {last}의 완료 기록을 되돌리지는 마"),
    ("running", "{p}에서 {last}의 완료 체크를 없애 달라는 요청은 거둘게"),
    ("running", "{p}에서 {last}을 완료 취소 상태로 바꾸는 건 원하지 않아"),
    ("running", "{p}에서 내 말을 {last} 완료 기록 철회로 해석하지 않았으면 해"),
    ("running", "{p}에서 {last}의 직전 완료를 무효로 하라고 한 게 아니야"),
    ("running", "{s}을 완료 항목에 올리는 건 원치 않아"),
    ("running", "{s}의 완료 체크를 추가하라는 요청은 아니야"),
    ("running", "내 발언만으로 {s} 완료 처리를 실행하지는 마"),
    ("running", "{s} 완료 버튼을 대신 누르라는 말은 아니거든"),
    ("running", "{s}을 마친 것으로 확정해 달라는 지시는 거둘게"),
    ("running", "{s}을 완료로 등록하라는 요청은 하지 않을게"),
    ("running", "{p} 세션을 종료하는 동작은 바라지 않아"),
    ("running", "{p} 전체를 끝내 달라는 요청은 거둘게"),
    ("running", "{p}의 작업 종료 버튼을 누르지는 마"),
    ("running", "{p}의 현재 세션을 닫으라는 지시는 아니야"),
    ("running", "내 발언을 {p} 전체 종료 요청으로 받아들이면 안 돼"),
]

AMBIGUOUS = [
    "{p}에서 내가 생각한 처리를 해 줄래", "{s} 쪽을 그 방식으로 해 줘",
    "{p}은 적당한 걸로 처리해 줘", "{s}에 대해서 알맞게 해 봐",
    "{p} 쪽은 알아서 해 줄 수 있지", "{s} 관련해서 내가 원하는 걸 해 줘",
    "{p}에서 그쪽 방식으로 좀 부탁해", "{s}은 그런 느낌으로 처리해 줘",
    "{p}에 뭔가 조치를 해 줘", "{s} 쪽에 손 좀 써 줘",
    "{p}은 말 안 해도 알지 원하는 대로 해 줘", "{s}은 그 방향으로 바꿔 줘",
    "{p}에 필요한 처리를 하나 해 줘", "{s}에 대해서 적절한 동작을 부탁해",
    "{p}은 방금 내가 생각한 방식으로 해 줘", "{s} 쪽은 눈치껏 처리해 봐",
    "{p}에서 다른 걸로 해 줘", "{s}은 내가 원하던 쪽으로 해 줘",
    "{p}에 맞는 행동을 골라 줘", "{s}에 대해 뭔가 해 줬으면 해",
    "{p}은 그런 식으로 부탁할게", "{s} 쪽은 저렇게 해 줄래",
    "{p}에서 말로 설명 못 한 처리를 해 줘", "{s}은 그걸로 처리하면 돼",
    "{p}에 원하는 조치를 취해 줘", "{s}에 대해서 적당히 바꿔 줘",
    "{p} 쪽은 상황에 맞춰 처리해 줘", "{s}은 네가 알아서 동작해 줘",
    "{p}에서 내 의도대로 실행해 줘", "{s}에 대해 내가 떠올린 걸 해 줘",
    "{p}에 있던 걸 다르게 처리해 줘", "{s}은 알맞은 쪽으로 해 주면 돼",
    "{p}에서 어느 동작이든 골라서 해 줘", "{s}에 내가 바라던 반응을 해 줘",
    "{p}은 무엇을 할지 말 안 해도 처리해 줘", "{s}은 그쪽으로 알아서 부탁해",
    "{p}에서 내가 원하는 조작을 대신 해 줘", "{s}은 마음에 들게 처리해 줘",
    "{p} 쪽은 내가 생각한 대로 바꿔 줘", "{s}에 적절한 행동을 해 주면 좋겠어",
]

POSITIVE = {
    "start": ["{p}의 첫 안내부터 들을게 작업을 개시해 줘", "{p}을 맨 처음 순서로 열어 줘",
        "이제 {p}의 실습 세션을 새로 시작할게", "{p} 체크리스트를 처음부터 가동해 줘",
        "시작을 미루라는 게 아니라 지금 {p}을 실행하자는 말이야", "{p}의 새로운 작업 세션을 열어 줘",
        "이전 작업을 잇는 게 아니라 {p}을 새로 개시해 줘", "다른 동작은 필요 없고 {p} 시작을 부탁해",
        "{p} 작업을 개시하는 안내를 시작해 줘", "{p}을 처음 단계부터 진행할 수 있게 시작해 줘"],
    "pause": ["{p}을 여기까지 남겨 두고 잠시 쉬게 해 줘", "{p}의 현재 위치를 보존한 상태로 정지해 줘",
        "지금까지의 {p} 진척을 저장해 두고 잠깐 쉬자", "{p}을 끝내는 건 아니고 잠시 멈출게",
        "다시 시작할 수 있도록 {p}을 잠깐 세워 줘", "{p}의 진행 상황을 남기고 잠시 쉬도록 해 줘",
        "작업 종료가 아니라 {p} 일시정지를 요청하는 거야", "{p}을 이어 할 수 있게 저장한 다음 잠시 정지해 줘",
        "{p}의 안내를 여기서 잠깐 쉬었다 듣게 해 줘", "{p} 세션을 닫지 말고 잠시 정지 상태로 두자"],
    "resume": ["{p}을 멈춰 둔 위치에서 이어 줘", "{p}을 쉬기 전의 순서에서 계속하자",
        "새로 열지 말고 보관한 {p}을 이어서 진행해 줘", "일시정지된 {p} 안내를 다시 가동해 줘",
        "지금 돌아왔으니 {p}의 남은 안내를 이어 줘", "처음부터가 아니라 {p}이 멈춘 곳으로 돌아가자",
        "{p}을 정지 상태에서 진행 상태로 바꿔 줘", "{p}을 마저 할 테니 일시정지부터 풀어 줘",
        "{p}이 멈추기 전의 진행을 재개해 줘", "새 세션은 만들지 말고 {p} 안내를 이어 가자"],
    "complete": ["{s}은 모두 수행했으니 완료로 등록해 줘", "{s} 작업을 마무리했고 완료로 보고할게",
        "아직 하는 중이라는 게 아니라 {s}을 다 마친 거야 완료해 줘", "{s}의 할 일을 전부 마쳤어 완료를 체크해 줘",
        "반복해 달라는 뜻은 아니고 {s}을 마친 것으로 처리해 줘", "{s}을 끝까지 수행했으니 완료 사실을 반영해 줘",
        "{s}의 작업은 마무리됐고 지금 완료라고 보고하는 거야", "{s} 완료 보고를 받아 줘 작업은 다 했어",
        "{s} 작업을 다 마쳤어 이 단계의 완료로 접수해 줘", "{s}을 모두 마쳤다는 사실을 완료로 제출할게"],
    "repeat": ["{s} 안내를 처음부터 다시 읽어 줘", "{s}의 같은 설명을 재생해 줘",
        "완료시킬 필요는 없고 {s} 안내를 다시 말해 줘", "{s}의 방금 안내한 문장을 재방송해 줘",
        "다른 단계 말고 {s}의 설명만 반복해 줘", "{s} 안내를 다시 한번 똑같이 들려 줘",
        "{s}의 안내 음성을 재생 부탁해", "완료 취소는 하지 말고 {s} 설명을 다시 읽어 줘",
        "{s}에 관해 이미 들려준 안내를 그대로 반복해 줘", "{s}의 현재 안내 문장을 다시 말해 줄래"],
    "undo_complete": ["직전에 체크한 완료 하나만 무효로 해 줘", "전체를 초기화하지 말고 마지막 완료 기록만 취소해 줘",
        "방금 등록한 완료 체크 한 개를 없애 줘", "직전 단계의 완료 보고를 철회할게",
        "이전 안내를 읽는 게 아니라 마지막 완료를 취소해 줘", "마지막으로 완료했다고 한 항목만 미완료로 돌려 줘",
        "방금 추가된 완료 표시 하나를 제거해 줘", "전체 작업 종료가 아니라 직전 완료의 취소를 부탁해",
        "가장 최근 완료 한 건만 되돌리는 처리를 해 줘", "다시 설명하는 건 필요 없고 직전 완료 체크를 해제해 줘"],
}

SCENARIOS = [
    ("저전압 조명 보드 조립", "전원 커넥터 결합"), ("환경 계측 모듈 준비", "센서 고정 나사 체결"),
    ("소형 신호 처리 보드 검수", "신호 케이블 정리"), ("조도 기록 장치 조립", "표시등 연결"),
    ("실험용 제어 모듈 점검", "보드 장착 상태 확인"),
]
ONGOING_WORK = [
    "커넥터를 끝까지 끼우고 있어서", "센서 고정 나사를 조이고 있어서",
    "신호 케이블을 정리하고 있어서", "표시등 연결선을 연결하고 있어서",
    "보드가 제대로 고정됐는지 살펴보고 있어서",
]


def context(index, state="running"):
    p, s = SCENARIOS[index]
    return {"selected_procedure": {"id": f"v2_synthetic_{index}", "title": p, "status": "approved"},
            "session_state": state, "current_step": None if state == "ready" else {"order": 3, "title": s},
            "last_completed_step": None if state == "ready" else {"order": 2, "title": "부품 방향 확인"},
            "last_assistant_prompt": "시작 요청 대기" if state == "ready" else "요청 동작을 특정하는 이전 대화 없음",
            "configured_sensors": ["temperature", "voltage", "current", "illuminance"]}


def supplemental(prompt):
    records = []
    def add(family, n, i, text, target, state):
        p, s = SCENARIOS[i]
        if family == "positive_undo_complete":
            text = "{p}에서 " + text
        situation = context(i, state)
        last = (situation["last_completed_step"] or {}).get("title", "")
        utterance = text.format(p=p, s=s, last=last, ongoing_work=ONGOING_WORK[i])
        for noun in (p, s, last):
            if not noun:
                continue
            has_final = (ord(noun[-1]) - 0xAC00) % 28 != 0
            for left, right in (("을", "를"), ("은", "는"), ("이", "가")):
                wanted = left if has_final else right
                utterance = utterance.replace(noun + left, noun + wanted).replace(noun + right, noun + wanted)
        user = {"context": situation, "utterance": utterance}
        function = target["function"] if target["type"] == "command" else target["type"]
        intent = target["arguments"]["action"] if target["type"] == "command" else target["reason"]
        records.append({"id": f"HV2_{family}_{n:02d}_{i}", "function": function, "intent": intent,
              "template_group": f"HV2_FRAME_{family}_{n:02d}", "source": "new_synthetic_intent_frame_v2",
              "review_status": REVIEW_STATUS,
              "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
                           {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))}]})
    for reason, templates in (("not_done", NOT_DONE), ("negated", NEGATED), ("ambiguous_action", AMBIGUOUS)):
        if len(templates) != 40:
            raise ValueError("Exactly 40 new frames required per priority exception")
        for n, value in enumerate(templates):
            state, text = value if isinstance(value, tuple) else ("running", value)
            target = {"type": "clarification" if reason == "ambiguous_action" else "no_op", "function": None,
                      "arguments": {}, "reason": reason,
                      "question": "원하시는 동작이 무엇인지 구체적으로 말씀해 주시겠어요?" if reason == "ambiguous_action" else None}
            for i in range(5):
                add(reason, n, i, text, target, state)
    for action, templates in POSITIVE.items():
        if len(templates) != 10:
            raise ValueError("Exactly 10 contrast command frames required per action")
        target = {"type": "command", "function": "session_control" if action in {"start", "pause", "resume"} else "step_control",
                  "arguments": {"action": action}, "reason": None, "question": None}
        state = "ready" if action == "start" else "paused" if action == "resume" else "running"
        for n, text in enumerate(templates):
            for i in range(5):
                add("positive_" + action, n, i, text, target, state)
    return records


def training_plan(records):
    grouped = collections.defaultdict(list)
    for index, record in enumerate(records):
        grouped[json.loads(record["messages"][2]["content"])["type"]].append(index)
    n = len(grouped["command"])
    targets = {"command": n, "no_op": math.ceil(n / 2), "clarification": math.ceil(n / 2)}
    rng = random.Random(SEED)
    schedule = []
    for kind in ("command", "no_op", "clarification"):
        remaining = targets[kind]
        while remaining:
            chunk = rng.sample(grouped[kind], len(grouped[kind]))
            schedule.extend(chunk[:remaining])
            remaining -= min(len(chunk), remaining)
    rng.shuffle(schedule)
    if set(schedule) != set(range(len(records))):
        raise ValueError("Every unique training example must appear in the schedule")
    return {"seed": SEED, "indices": schedule, "exposure_count": len(schedule), "unique_count": len(records),
            "type_exposures": targets, "policy": "all unique rows included; minority cyclic oversampling to 50/25/25; not 5160 unique rows"}


def normalized(text):
    return "".join(text.split())


def audit(train, extra, validation):
    fixed_rows = read_csv(DATASET / "eval_commands.csv") + read_csv(DATASET / "eval_procedures.csv")
    fixed_ids = {row["id"] for row in fixed_rows}
    fixed_text = {normalized(row["utterance"]) for row in fixed_rows}
    users = lambda values: [json.loads(row["messages"][1]["content"])["utterance"] for row in values]
    validation_text = {normalized(text) for text in users(validation)}
    original_text = {normalized(text) for text in users(train)}
    new_text = [normalized(text) for text in users(extra)]
    if len(new_text) != len(set(new_text)) or set(new_text) & (original_text | validation_text | fixed_text):
        raise ValueError("Supplement duplicate or held-out exact utterance leakage")
    all_train = train + extra
    if len({row["id"] for row in all_train}) != len(all_train):
        raise ValueError("Duplicate training IDs")
    if {row["id"] for row in all_train} & ({row["id"] for row in validation} | fixed_ids):
        raise ValueError("Held-out ID leakage")
    if {row["template_group"] for row in all_train} & {row["template_group"] for row in validation}:
        raise ValueError("Reserved template-group leakage")
    # Reject reuse of reserved development frame endings, not only full exact text.
    grouped = collections.defaultdict(list)
    for row in validation:
        grouped[row["template_group"]].append(normalized(json.loads(row["messages"][1]["content"])["utterance"]))
    checked = 0
    for values in grouped.values():
        ending = os.path.commonprefix([text[::-1] for text in values])[::-1]
        if len(ending) >= 8:
            checked += 1
            if any(ending in text for text in new_text):
                raise ValueError("New frame reuses a reserved development ending: " + ending)
    return {"fixed_evaluation_rows_excluded": len(fixed_rows), "development_rows_excluded": len(validation),
            "new_unique_frames": len({row["template_group"] for row in extra}), "new_unique_utterances": len(new_text),
            "reserved_frame_endings_checked": checked, "exact_id_text_group_overlap": 0,
            "warning": "Lexical and frame-ending audit, not proof of semantic independence. Assistant semantic review completed; synthetic text, not field audio."}


def review_report(extra):
    """Record the authorized semantic corrections against the preserved draft."""
    draft_manifest = read_json(DRAFT / "manifest.json")
    for name, expected in draft_manifest["files"].items():
        if digest(DRAFT / name) != expected:
            raise ValueError("Frozen draft file changed before review: " + name)
    original = {row["id"]: row for row in read_jsonl(DRAFT / "supplement_900.jsonl")}
    changes = []
    categories = collections.Counter()
    for row in extra:
        before = original[row["id"]]
        old_user = json.loads(before["messages"][1]["content"])
        new_user = json.loads(row["messages"][1]["content"])
        if before["messages"][2] != row["messages"][2] or old_user["context"] != new_user["context"]:
            raise ValueError("Review must preserve targets and contexts; clarify the utterance instead")
        if old_user["utterance"] == new_user["utterance"]:
            continue
        if row["id"].startswith("HV2_negated_"):
            reason = "완료 취소 부정의 대상을 실제 직전 완료 단계와 일치"
        elif row["id"].startswith("HV2_not_done_16_"):
            reason = "완료 보고 철회로 읽히는 표현을 단순 미완료 진술로 명확화"
        elif row["id"].startswith("HV2_positive_complete_08_"):
            reason = "별도 검증 요청과 구분되는 명확한 완료 접수 요청"
        else:
            reason = "작업 이름과 맞지 않는 연결·배선·측정 표현 수정"
        categories[reason] += 1
        changes.append({"id": row["id"], "before": old_user["utterance"],
                        "after": new_user["utterance"], "target": json.loads(row["messages"][2]["content"]),
                        "reason": reason})
    if len(changes) != 60:
        raise ValueError("Expected 60 reviewed utterance corrections")
    return {"revision": REVIEW_REVISION, "status": "reviewed", "reviewer": "Codex assistant",
            "scope": "900 supplemental records; 180 intent frames across five contexts",
            "changed_utterances": len(changes), "unchanged_utterances": 840, "changed_targets": 0,
            "categories": dict(categories), "changes": changes,
            "limitations": "Assistant text/context/label review, not independent human annotation or real audio validation.",
            "draft_files": {str(path.relative_to(V2)): digest(path) for path in DRAFT.iterdir() if path.is_file()}}


def verify_v2():
    verify_preserved()
    manifest = read_json(DATA / "manifest.json")
    for name, expected in manifest["files"].items():
        if digest(DATA / name) != expected:
            raise ValueError("Frozen v2 file changed: " + name)
    report = read_json(DATA / "review_report.json")
    for relative, expected in report["draft_files"].items():
        if digest(V2 / relative) != expected:
            raise ValueError("Preserved v2 draft changed: " + relative)
    return manifest


def main():
    from transformers import AutoTokenizer
    from lora_data import encode_record
    verify_preserved()
    diagnosis = read_json(V2 / "diagnostic_result.json")
    if not diagnosis["complete"]:
        raise ValueError("Finish actual v1 training-fit diagnosis first")
    if DATA.exists():
        verify_v2()
        print("Existing frozen v2 data verified; no regeneration.")
        return
    original = read_jsonl(PREPARED / "train.jsonl")
    validation = read_jsonl(PREPARED / "validation.jsonl")
    prompt = (PREPARED / "system_prompt.txt").read_text(encoding="utf-8")
    extra = supplemental(prompt)
    report = audit(original, extra, validation)
    reviewed = review_report(extra)
    all_train = original + extra
    reasons = read_json(ROOT / "data/reason_codes.json")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    lengths = []
    for record in all_train:
        parse_prediction(record["messages"][2]["content"], reasons)
        lengths.append(len(encode_record(record, tokenizer, 1024)["input_ids"]))
    plan = training_plan(all_train)
    if (len(original), len(extra), len(all_train), plan["exposure_count"]) != (2450, 900, 3350, 5160):
        raise ValueError("Unexpected v2 counts")
    DATA.mkdir(exist_ok=False)
    for name, values in (("train.jsonl", all_train), ("supplement_900.jsonl", extra)):
        with (DATA / name).open("x", encoding="utf-8") as handle:
            for record in values:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (DATA / "validation.jsonl").write_bytes((PREPARED / "validation.jsonl").read_bytes())
    (DATA / "system_prompt.txt").write_bytes((PREPARED / "system_prompt.txt").read_bytes())
    write_json(DATA / "training_plan.json", plan)
    write_json(DATA / "leakage_audit.json", report)
    write_json(DATA / "review_report.json", reviewed)
    with (DATA / "supplement_review.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "function", "intent", "template_group", "utterance", "target", "context", "review_status"])
        writer.writeheader()
        for record in extra:
            user = json.loads(record["messages"][1]["content"])
            writer.writerow({**{key: record[key] for key in ("id", "function", "intent", "template_group", "review_status")},
                    "utterance": user["utterance"], "target": record["messages"][2]["content"], "context": json.dumps(user["context"], ensure_ascii=False)})
    manifest = {"version": "hands-on-command-v2", "revision": REVIEW_REVISION, "created_at": now(), "original_training_count": 2450,
                "supplement_count": 900, "unique_training_count": 3350, "training_exposures": 5160,
                "optimizer_updates": 645, "type_exposures": plan["type_exposures"], "validation_count": 150,
                "diagnostic_result": diagnosis, "v1_data_manifest_sha256": digest(PREPARED / "manifest.json"),
                "v1_training_sha256": digest(PREPARED / "train.jsonl"), "v1_validation_sha256": digest(PREPARED / "validation.jsonl"),
                "max_tokens": max(lengths), "padding_length": math.ceil(max(lengths) / 64) * 64,
                "prompt_sha256": digest(DATA / "system_prompt.txt"), "fixed_evaluation_used_for_training": False,
                "augmentation": dict(collections.Counter(record["function"] + "/" + record["intent"] for record in extra)),
                "raw_type_counts": dict(collections.Counter(json.loads(record["messages"][2]["content"])["type"] for record in all_train)),
                "start_from": "official base, fresh LoRA; do NOT continue v1 adapter", "epochs": "one pass through the 5160-exposure balanced schedule",
                "review_status": REVIEW_STATUS,
                "files": {path.name: digest(path) for path in DATA.iterdir() if path.is_file()}}
    write_json(DATA / "manifest.json", manifest)
    verify_v2()
    print(json.dumps({key: value for key, value in manifest.items() if key not in {"files", "diagnostic_result"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
