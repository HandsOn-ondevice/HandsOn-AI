"""Reviewed contrast frames. Synthetic training material, never evaluation quotations."""
import json

# Each pair has distinct meanings, not two labels for the same ambiguous request.
# Step/history slots both end in a consonant; procedure slots end in a vowel.
PAIRS = {
    "complete_validate": [
        ("{s}, 손으로 해야 할 부분은 전부 마쳤으니 이 항목의 완료를 접수해.", "{s}, 완료 접수는 하지 말고 센서 판정만 다시 요청할게."),
        ("방금 {s} 작업을 마무리했어. 이 단계는 내가 완료했다고 보고할게.", "방금 {s} 측정 화면을 열었어. 지금 수치가 이 단계 기준에 맞는지 판정해."),
        ("{s} 항목은 다 처리했어. 체크리스트의 이 칸을 완료로 신청할게.", "{s} 항목에 필요한 측정값을 가져와서 기준과 비교해 줘."),
        ("{s}, 작업자 확인까지 끝났어. 현재 항목의 완료 처리 부탁해.", "{s}, 작업자 완료 보고는 아직 아니야. 기기 값으로 통과 여부만 검사해."),
        ("내가 하던 {s} 작업은 끝났어. 이 단계 완료 요청을 받아 줘.", "내가 보고 있는 {s} 화면에서 현재 단계의 센서 조건을 재검사해."),
        ("{s}에 적힌 일을 모두 했으니까 현재 단계 완료를 등록해.", "{s}에 설정된 조건대로 센서값을 한 번 더 대조해."),
        ("{s}, 이번 단계의 작업은 마친 상태야. 완료 접수를 원해.", "{s}, 이번에는 완료 접수가 아니라 센서 검증 결과만 필요해."),
        ("현재 {s} 항목을 수행했어. 내가 끝냈다는 완료 보고를 처리해.", "현재 {s} 항목의 실제 센서 판정을 새로 실행해."),
        ("{s}는 작업을 다 했다는 보고야. 완료 요청으로 처리해 줘.", "{s}는 작업 완료 보고가 아니야. 측정 기준 검증을 요청하는 거야."),
        ("{s}, 수동 확인 항목도 끝냈고 이제 이 단계 완료를 신청해.", "{s}, 수동 완료 확인과는 별도로 센서 기준을 검사해 줘."),
        ("방금 끝낸 항목은 {s}야. 이 항목을 완료했다고 접수해 줘.", "방금 확인하려던 항목은 {s}야. 센서 기준 충족 여부를 다시 계산해."),
        ("{s}, 남은 작업 없이 마쳤어. 현재 단계 완료 요청을 보낼게.", "{s}, 완료 여부는 말하지 않았어. 지금 할 일은 센서 조건 재검증이야."),
    ],
    "pause_record": [
        ("{p} 진행 위치는 남겨 두고 잠깐 쉬는 상태로 바꿔 줘.", "{obs} 이 관찰 내용을 기록에 추가해 줘."),
        ("{p}, 나중에 같은 위치에서 계속할 수 있게 잠시 중단해.", "{obs} 방금 말한 현상을 작업 메모로 저장해."),
        ("{p} 작업은 여기까지 하고 잠깐 멈출게. 재개 위치만 유지해.", "{obs} 이것은 진행 중단이 아니라 관찰 내용 저장 요청이야."),
        ("{p}, 현재 위치를 보관한 채 잠시 멈춤 상태로 전환해.", "{obs} 진행 상태가 아니라 이 문장을 관찰 기록에 넣어."),
        ("{p}는 종료하지 않을 거야. 진행 지점을 기억하고 일단 멈춰.", "{obs} 이 내용 그대로 관찰 이력에 남겨 줘."),
        ("{p}, 이어 할 지점은 그대로 두고 쉬었다가 할 수 있게 정지해.", "{obs} 이 상황을 한 줄 관찰 메모로 등록해."),
        ("{p} 하던 순서는 유지해야 해. 지금은 일시정지로 바꿔.", "{obs} 방금 설명한 관찰 사실을 보관해 줘."),
        ("{p}, 작업 위치를 잃지 않도록 해 두고 잠시 중단할게.", "{obs} 이 말을 관찰 항목으로 추가해."),
        ("{p}는 이따 계속할 거니까 현재 단계에서 일시정지해.", "{obs} 이 현상만 따로 관찰 로그에 적어 줘."),
        ("{p}, 지금 하던 지점 그대로 잠깐 멈추고 싶어.", "{obs} 이것을 오늘 작업의 관찰 내용으로 저장해 줘."),
    ],
    "repeat_help": [
        ("{s} 설명을 놓쳤어. 새 설명 말고 방금 안내를 똑같이 들려줘.", "{s}는 어떤 방식으로 하는 작업인지 추가로 풀이해 줘."),
        ("{s} 하라는 음성 안내를 한 번 더 재생해 줘.", "{s} 수행 방법을 처음 듣는 사람에게 설명하듯 풀어서 알려 줘."),
        ("아까 {s} 안내의 뒷부분이 안 들렸어. 같은 안내 전체를 다시 틀어 줘.", "{s}를 수행하는 방법이 이해되지 않아. 방법 도움말을 알려 줘."),
        ("{s}를 어떻게 하라고 안내했는지 그 안내 그대로 재생해.", "{s}를 하는 방법을 좀 더 자세하게 설명해."),
        ("새로운 팁 말고 현재 {s} 안내문을 다시 음성으로 읽어.", "현재 {s} 작업 방법에 관한 추가 도움말을 부탁해."),
        ("{s} 안내가 중간에 안 들렸으니 같은 문구를 다시 들려줘.", "{s} 방법 설명을 더 쉬운 말로 보충해 줘."),
        ("현재 {s} 설명을 기억하려고 해. 방금 읽은 문장 그대로 한 번 더.", "현재 {s}를 수행하는 요령을 추가 설명해 줘."),
        ("{s} 안내를 다른 말로 바꾸지 말고 같은 내용으로 재생해.", "{s} 방법에 대해 별도의 설명이 필요해."),
        ("{s}에 대한 기존 음성 안내를 처음부터 다시 듣고 싶어.", "{s}가 익숙하지 않아. 수행 방법을 도와줘."),
        ("{s}, 지금 단계에서 방금 했던 안내를 다시 읽는 요청이야.", "{s}, 지금 단계의 작업 방법을 보충해서 알려 달라는 요청이야."),
    ],
    "start_validate": [
        ("선택해 둔 {p}, 첫 안내부터 작업 세션을 열어 줘.", "진행 중인 {s}, 현재 측정값으로 기준 만족 여부를 검사해."),
        ("새로 수행할 절차는 {p}야. 선택된 절차의 실행을 시작해.", "지금 수행 중인 {s}에서 센서 검증만 한 번 더 돌려 줘."),
        ("{p} 절차를 골랐어. 이번 작업 회차를 시작하고 싶어.", "{s} 항목에서 측정 기준을 통과하는지 다시 판정해."),
        ("선택된 {p}로 새 작업을 열고 첫 단계를 안내해.", "현재 {s}에 지정된 센서 기준 판정을 요청할게."),
        ("{p}를 처음부터 수행할게. 이 절차의 작업 시작을 접수해.", "{s}의 센서 수치가 정상 조건인지 판정만 실행해."),
        ("이번에 할 절차는 {p}야. 이 절차로 작업 세션을 시작하자.", "이번에 확인할 항목은 {s}야. 측정 기준으로 검증해."),
    ],
    "undo_previous": [
        ("{last}, 직전에 붙인 완료 표시를 없애 줘. 안내 조회가 아니라 완료 취소야.", "{last}, 이전 단계의 안내만 보여 줘. 완료 기록은 그대로 놔둬."),
        ("마지막으로 끝났다고 등록한 {last} 항목의 완료를 철회해.", "마지막으로 끝낸 {last} 단계가 어떤 안내였는지만 조회해."),
        ("{last}를 완료했다고 한 내 직전 보고를 무효로 해 줘.", "{last}의 이전 안내 내용을 확인하고 싶어. 상태는 바꾸지 마."),
        ("가장 최근에 완료한 {last} 한 건의 체크를 취소해.", "가장 최근에 완료한 {last} 단계의 설명을 조회해."),
        ("방금 추가한 {last} 완료 기록을 되돌려. 현재 작업 종료는 아니야.", "앞서 지나온 {last} 단계의 안내를 보여 줘. 취소 요청은 아니야."),
        ("{last}의 직전 완료 처리를 철회하고 싶어. 마지막 한 건만이야.", "{last}로 표시된 이전 단계 내용을 읽고 싶어. 완료는 유지해."),
    ],
    "not_done_negated": [
        ("{s}, 끝내야 할 부분이 남아 있으니 완료 요청으로 받으면 안 돼.", "{s}, 완료 요청은 지금 접수하지 않도록 해 줘."),
        ("{s}, 절반만 처리한 상태야. 다 끝났다는 기록은 하지 마.", "{s}, 이번에는 완료 등록을 실행하지 마."),
        ("{s}, 지금 진행 중이어서 완료라고 보고할 수 없어. 완료 표시도 하지 마.", "{s}, 완료 표시를 넣으라는 요청은 취소할게. 아직 등록된 건 없어."),
        ("{s}는 마지막 부분을 작업 중이야. 끝난 항목으로 접수하지 마.", "{s}, 완료 접수 동작을 하지 말라는 요청이야."),
        ("{s}에 미처 못 한 부분이 있어. 완료 처리 요청으로 이해하지 마.", "{s}, 현재 단계 완료 명령은 실행하지 않길 원해."),
        ("{s}는 다 끝난 상태가 아니야. 지금 완료됐다고 적지 마.", "{s}, 완료 처리를 하라는 뜻이 아니야. 그 동작은 하지 마."),
        ("{s}, 아직 수행 중인 부분이 있으니까 완료 체크는 넣지 마.", "{s}, 현재 항목의 완료 접수는 금지할게."),
        ("{s}는 조금 더 작업해야 해. 완료 보고로 받아들이지 마.", "{s}, 완료 신청을 보내지 않겠어. 완료 명령도 실행하지 마."),
    ],
    "ambiguous_procedure": [
        ("{p}는 선택해 뒀어. 뭘 할지는 말 안 했는데 알아서 처리해 줘.", "절차를 아직 고르지 않았는데 새 작업을 시작하고 싶어."),
        ("{p} 화면에서 뭔가 진행해 줬으면 해. 어떤 동작인지는 아직 정하지 않았어.", "새 작업을 열어 줘. 어떤 절차로 할지는 선택하지 않았어."),
        ("{p}는 골랐는데 요청할 동작은 정하지 않았어. 일단 뭔가 해 줘.", "작업 시작은 하고 싶은데 실행할 절차 선택이 비어 있어."),
        ("{p} 화면의 현재 상태에서 적절한 동작을 하나 해 줘. 구체적인 요청은 없어.", "절차 목록에서 아무것도 고르지 않은 상태야. 새 작업을 시작하려고 해."),
    ],
    "ambiguous_history": [
        ("{p} 화면에서 무슨 동작이든 해 줘. 어떤 동작인지는 특정하지 않을게.", "{p}에서 지난번 통화 때 부탁한 동작으로 처리해 줘. 그 통화 내용은 여기 없어."),
        ("{p}는 선택했어. 원하는 행동을 정하지 않았지만 뭔가 처리해 줘.", "{p}에서 어제 다른 기기에 말했던 요청을 실행해. 그 대화는 이 기기에 없지."),
    ],
    "ambiguous_multiple": [
        ("{p}에서 적당한 기능을 실행해 줘. 기능 이름은 지정하지 않을게.", "{s}를 완료 접수하고 테스트 LED도 켜 줘. 두 동작을 부탁해."),
        ("{p} 화면이야. 내가 원하는 조작은 아직 말하지 않았는데 뭔가 해 줘.", "현재 {s} 안내를 반복하고 별도로 LED를 꺼 줘."),
    ],
}

SCENARIOS = [
    {"p": "저전압 계측 보드 준비", "s": "커넥터 체결 점검", "last": "전원 분리 확인", "obs": "커넥터 잠금쇠에 작은 흠집이 보여"},
    {"p": "실험용 표시 모듈 검수", "s": "표시등 연결 점검", "last": "부품 방향 점검", "obs": "표시등 고정 덮개에 먼지가 쌓였어"},
]

RATIONALE = {
    "complete_validate": "작업자의 명시적 완료 보고와 센서 기준 검증만 요청하는 경우를 구분한다. 완료 확정은 실행 계층이 담당한다.",
    "pause_record": "진행 위치 유지 후 중단은 pause, 명시된 관찰 문장을 저장하는 요청은 record_observation이다.",
    "repeat_help": "기존 안내의 그대로 재생은 repeat, 새로운 방법 설명은 help/method이다.",
    "start_validate": "선택한 절차로 새 세션을 시작하는 요청과 진행 중 단계의 센서 재검증을 구분한다.",
    "undo_previous": "직전 완료 한 건의 철회는 undo_complete, 상태를 유지한 이전 안내 조회는 previous이다.",
    "not_done_negated": "미완료 사실이 명시되면 not_done을 우선한다. 미완료 사실 없이 완료 동작만 금지하면 negated이다. 과거 완료 기록 철회와 구분한다.",
    "ambiguous_procedure": "절차는 있으나 원하는 동작이 없는 경우 ambiguous_action, 시작 의도는 있으나 절차가 없는 경우 missing_procedure이다.",
    "ambiguous_history": "단순히 동작이 모호한 경우와 제공되지 않은 이전 발화를 명시적으로 참조하는 경우를 구분한다.",
    "ambiguous_multiple": "원하는 동작 자체가 불명확한 경우와 독립된 두 명령이 명확히 요청된 경우를 구분한다.",
}


def command(function, **arguments):
    return {"type": "command", "function": function, "arguments": arguments, "reason": None, "question": None}


def noncommand(reason):
    questions = {"ambiguous_action": "어떤 동작을 원하시는지 구체적으로 말씀해 주세요.",
                 "missing_procedure": "어떤 승인 절차로 작업을 시작할까요?",
                 "missing_history": "이전에 요청한 내용을 확인할 수 없어요. 원하는 동작을 다시 말씀해 주세요.",
                 "multiple_commands": "한 번에 한 동작을 처리할 수 있어요. 어떤 요청부터 할까요?"}
    return {"type": "clarification" if reason in questions else "no_op", "function": None,
            "arguments": {}, "reason": reason, "question": questions.get(reason)}


def make_context(scenario, state="running", missing=False):
    return {"selected_procedure": None if missing else {"id": "v3_synthetic_" + str(SCENARIOS.index(scenario)), "title": scenario["p"], "status": "approved"},
            "session_state": state, "current_step": None if state == "ready" else {"order": 3, "title": scenario["s"]},
            "last_completed_step": None if state == "ready" else {"order": 2, "title": scenario["last"]},
            "last_assistant_prompt": "절차 선택 대기" if missing else "요청 동작을 특정하는 이전 발화 없음",
            "configured_sensors": ["temperature", "voltage", "current", "illuminance"]}


def targets(family, s):
    mapping = {
        "complete_validate": (command("step_control", action="complete"), command("validate_current_step")),
        "pause_record": (command("session_control", action="pause"), command("record_observation", text=s["obs"])),
        "repeat_help": (command("step_control", action="repeat"), command("step_control", action="help", topic="method")),
        "start_validate": (command("session_control", action="start"), command("validate_current_step")),
        "undo_previous": (command("step_control", action="undo_complete"), command("step_control", action="previous")),
        "not_done_negated": (noncommand("not_done"), noncommand("negated")),
        "ambiguous_procedure": (noncommand("ambiguous_action"), noncommand("missing_procedure")),
        "ambiguous_history": (noncommand("ambiguous_action"), noncommand("missing_history")),
        "ambiguous_multiple": (noncommand("ambiguous_action"), noncommand("multiple_commands")),
    }
    return mapping[family]


def supplemental(prompt):
    rows = []
    for family, pairs in PAIRS.items():
        for n, pair in enumerate(pairs, 1):
            for i, scenario in enumerate(SCENARIOS):
                for side, text in enumerate(pair):
                    target = targets(family, scenario)[side]
                    missing = family == "ambiguous_procedure" and side == 1
                    state = "ready" if missing or (family == "start_validate" and side == 0) else "running"
                    context = make_context(scenario, state, missing)
                    if family == "repeat_help": context["last_assistant_prompt"] = "현재 단계 안내를 이미 읽어 줌"
                    # Match Korean particles to the fixed, reviewed slot endings.
                    for old, new in (("{s}는", "{s}은"), ("{s}를", "{s}을"),
                                     ("{s}가", "{s}이"), ("{s}야", "{s}이야"),
                                     ("{last}를", "{last}을")):
                        text = text.replace(old, new)
                    utterance = text.format(**scenario)
                    # Missing-procedure variants carry no scenario name; add distinct neutral background.
                    if missing: utterance = ("작업대 앞에 왔어. " if i == 0 else "준비물을 옆에 놓았어. ") + utterance
                    function = target["function"] if target["type"] == "command" else target["type"]
                    intent = target["arguments"].get("action", "record" if function == "record_observation" else "retry") if target["type"] == "command" else target["reason"]
                    rows.append({"id": f"HV3_{family}_{n:02d}_{i}_{side}", "function": function, "intent": intent,
                        "template_group": f"HV3_PAIR_{family}_{n:02d}", "contrast_family": family,
                        "contrast_pair": f"HV3_{family}_{n:02d}_{i}", "contrast_side": side,
                        "source": "assistant_synthetic_v3", "review_rationale": RATIONALE[family],
                        "messages": [{"role": "system", "content": prompt},
                                     {"role": "user", "content": json.dumps({"context": context, "utterance": utterance}, ensure_ascii=False)},
                                     {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))}]})
    return rows
