"""v4 supplement: intent-robust frames with distractor background clauses.

Motivation (v2 development-150 error analysis, 2026-11-18):
- v2 followed incidental words instead of the main request: "준비됐으니 ... 실행해줘" -> validate,
  "... 저장하고 일시정지해" -> save/record_observation, "... 마쳤어 ... 확인해" -> previous.
- v2 training labels are skewed: validate/record_observation 400 each, start/pause 130, complete/undo 110.

Design:
- Every row = optional neutral background clause + one core request. The background may contain
  distractor words (확인, 저장, 기록, 사진, 측정, 설명, 이전, 센서 이름) but never states a request.
  The label is decided only by the core request.
- Core frames are written from intent semantics, not copied from development or fixed evaluation rows.
  prepare_v4.py rejects normalized duplicates and near-duplicates (>=0.9) of every protected set.
- Synthetic text authored by the assistant. Not independent human annotation or recorded speech.
"""
import json
import random

SEED = 20261118

PROCEDURES = ["센서 실험 장치 사전 점검", "엘이디 조도 측정 준비", "온도 센서 교체 점검", "전압 전류 측정 준비",
              "센서 케이블 연결 점검", "실험 보드 전원 점검", "아이투씨 센서 주소 점검", "엘이디 모듈 동작 점검",
              "반복 측정 장치 배치", "실험 종료 전 정리", "저전압 조명 보드 조립", "환경 계측 모듈 준비",
              "소형 신호 처리 보드 검수", "조도 기록 장치 조립", "실험용 제어 모듈 점검"]
STEPS = ["준비물 확인", "전원 차단 확인", "센서 케이블 연결", "센서 위치 고정", "입력 전압 측정", "소비전류 확인",
         "온도 갱신 확인", "엘이디 점등 확인", "측정값 기록", "배선 상태 확인", "전원 커넥터 결합",
         "센서 고정 나사 체결", "신호 케이블 정리", "표시등 연결", "보드 장착 상태 확인"]
OBSERVATIONS = ["커넥터 핀 하나가 살짝 휘어 있어", "케이블 피복 끝이 조금 벗겨졌어", "보드 모서리에 납땜 찌꺼기가 남아 있어",
                "표시등이 켜질 때 한 번 깜빡여", "센서 표면에 지문 자국이 보여", "나사 하나가 덜 조여진 것 같아",
                "전원선 색이 설명서 그림과 달라", "고정 테이프 한쪽이 들떠 있어"]

# Neutral background clauses. They mention distractor words but carry no request.
BACKGROUND = [
    "사진은 아까 이미 찍어 뒀어", "센서 값은 이따가 따로 볼게", "기록지는 작업대 옆에 펼쳐 놨어",
    "전압계는 잠깐 내려놨어", "조도계는 아직 켜지 않았어", "설명서 두 번째 장을 펴 놨어",
    "이전 회차 결과는 신경 안 써도 돼", "메모는 나중에 한꺼번에 정리할게", "장갑 낀 채로 말하는 중이야",
    "옆자리 연구생이 같이 보고 있어", "타이머는 켜 둔 상태야", "실험 노트 파일은 저장해 뒀어",
    "측정 기록은 지난번에 남겼어", "확인할 게 많아서 정신이 좀 없네", "온도 표시가 조금 높게 나오긴 해",
    "다음 회차 부품도 미리 꺼내 놨어", "손이 바빠서 화면은 못 만져", "드라이버를 들고 있어서 말로 할게",
    "전원 어댑터는 콘센트에 꽂혀 있어", "케이블 묶음은 왼쪽에 모아 뒀어", "센서 상자 뚜껑은 열어 둔 채야",
    "작업대 조명을 좀 밝게 바꿨어", "확대경은 옆으로 치워 뒀어", "부품 목록 종이는 보고 있어",
]

def has_batchim(word):
    ch = word.strip()[-1]
    return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0

def j(word, pair):
    """Attach the right particle: pair like '을/를', '은/는', '이/가', '이야/야', '으로/로'."""
    a, b = pair.split("/")
    if pair == "으로/로":
        ch = word.strip()[-1]
        rieul = "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 == 8
        return word + (b if (not has_batchim(word) or rieul) else a)
    return word + (a if has_batchim(word) else b)

# Core frames per target. {p}=procedure, {s}=current step, {last}=last completed step, {obs}=observation.
# Particle markers: {p:을/를} etc. are expanded by fill().
CORE = {
    "start": [
        "{p:을/를} 지금 바로 시작하자", "{p} 첫 단계부터 안내 시작해 줘", "오늘은 {p:으로/로} 작업 들어갈게 시작해",
        "{p} 세션 열고 첫 안내 읽어 줘", "{p} 진행 시작할게", "{p} 절차 개시해 줘",
        "준비는 끝났고 {p} 이제 시작", "{p} 처음부터 따라 할 테니 시작해 줘", "{p:을/를} 시작 상태로 바꿔 줘",
        "자 이제 {p} 들어가자",
    ],
    "pause": [
        "{p} 잠깐 멈춰 줘 나중에 이어서 할게", "지금 하던 거 일시정지", "{s}에서 잠시 멈추고 위치는 그대로 둬",
        "진행 상태 그대로 두고 잠깐 쉬었다 할게", "{p} 일시정지 걸어 줘", "하던 작업 저장해 두고 잠깐 멈춤",
        "끝내는 건 아니고 잠시만 중단해 줘", "잠깐 자리 비울 거라 작업 멈춰 둬", "{p} 여기서 일시정지하고 이따 다시 올게",
        "타이머랑 같이 작업 잠깐 정지해 줘",
    ],
    "complete": [
        "{s} 끝났어", "{s} 다 했어 완료로 처리해 줘", "{s} 마쳤으니까 다음으로 넘어가자", "방금 {s} 마무리했어",
        "{s} 완료했어 다음 단계 가도 돼", "현재 단계 {s} 끝냈어 체크해 줘", "{s:은/는} 끝까지 했어",
        "{s} 수행 끝 완료 보고할게", "이번 단계 다 했어 넘어가 줘", "{s} 작업 완료",
    ],
    "undo_complete": [
        "방금 {last} 완료한 거 취소해 줘", "{last} 완료 체크 잘못 눌렀어 되돌려 줘", "{last} 완료 처리한 거 철회해",
        "아까 {last} 끝났다고 한 거 취소할게", "직전에 완료로 표시한 {last:을/를} 원래대로 돌려 줘",
        "마지막 완료 기록 하나만 되돌려 줘", "{last} 완료 표시 지워 줘",
        "{last} 완료는 실수였어 취소해",
    ],
    "repeat": [
        "{s} 안내 다시 한 번 말해 줘", "방금 설명 한 번 더 들려줘", "{s} 안내 다시 읽어 줘", "못 들었어 같은 안내 한 번 더",
        "{s} 설명 반복해 줘", "방금 한 말 다시 해 줄래", "{s} 안내를 처음부터 다시 들려줘",
    ],
    "ambiguous_action": [
        "{s} 그거", "{s} 저거 처리해 봐", "{s} 어떻게 좀 해 봐", "{s} 그럼 이제", "{s} 그쪽으로 해 줘", "음 {s} 이거 좀",
        "{s} 그거 해 줘", "{s} 알아서 해 줘",
    ],
    # Guards: keep the strong v2 behaviour for nearby intents while distractors appear.
    "validate_current_step": [
        "{s} 센서 기준 맞는지 판정해 줘", "{s} 측정값이 통과인지 검사해", "지금 {s} 조건 충족하는지 센서로 봐 줘",
        "{s} 기준값 대비 검증 돌려 줘",
    ],
    "record_observation": ["{obs} 이거 관찰 기록에 남겨 줘", "{obs} 메모해 둬", "{obs} 이 내용 기록해 줘"],
    "previous": ["이전 단계였던 {last} 안내 다시 보여 줘", "{last} 단계로 돌아가서 안내 봐야겠어 완료는 그대로 둬",
                 "앞 단계 {last} 설명 보여 줘"],
}

COUNTS = {"start": 80, "pause": 90, "complete": 90, "undo_complete": 60, "repeat": 50, "ambiguous_action": 50,
          "validate_current_step": 24, "record_observation": 24, "previous": 12}

QUESTION = "원하시는 동작이 무엇인지 구체적으로 말씀해 주시겠어요?"


def target(intent, obs):
    if intent == "ambiguous_action":
        return {"type": "clarification", "function": None, "arguments": {}, "reason": "ambiguous_action", "question": QUESTION}
    if intent in ("start", "pause"):
        return {"type": "command", "function": "session_control", "arguments": {"action": intent}, "reason": None, "question": None}
    if intent in ("complete", "undo_complete", "repeat", "previous"):
        return {"type": "command", "function": "step_control", "arguments": {"action": intent}, "reason": None, "question": None}
    if intent == "validate_current_step":
        return {"type": "command", "function": "validate_current_step", "arguments": {}, "reason": None, "question": None}
    if intent == "record_observation":
        return {"type": "command", "function": "record_observation", "arguments": {"text": obs}, "reason": None, "question": None}
    raise ValueError(intent)


def fill(frame, slots):
    out = frame
    for key, value in slots.items():
        for pair in ("을/를", "은/는", "이/가", "이야/야", "으로/로"):
            out = out.replace("{%s:%s}" % (key, pair), j(value, pair))
        out = out.replace("{%s}" % key, value)
    if "{" in out: raise ValueError("Unfilled slot: " + frame)
    return out


def context(intent, p, s, last, idx):
    if intent == "start":
        return {"selected_procedure": {"id": "v4_synthetic_%02d" % PROCEDURES.index(p), "title": p, "status": "approved"},
                "session_state": "ready", "current_step": None, "last_completed_step": None,
                "last_assistant_prompt": "시작 요청 대기", "configured_sensors": ["temperature", "voltage", "current", "illuminance"]}
    order = 3 + idx % 4
    prompt = "요청 동작을 특정하는 이전 대화 없음" if intent == "ambiguous_action" else "현재 단계 안내 완료"
    return {"selected_procedure": {"id": "v4_synthetic_%02d" % PROCEDURES.index(p), "title": p, "status": "approved"},
            "session_state": "running", "current_step": {"order": order, "title": s},
            "last_completed_step": {"order": order - 1, "title": last},
            "last_assistant_prompt": prompt, "configured_sensors": ["temperature", "voltage", "current", "illuminance"]}


RATIONALE = {
    "start": "선택한 절차의 작업 시작 요청이다. 배경 문장의 확인·준비 표현은 센서 검증 요청이 아니다.",
    "pause": "진행 위치를 유지한 일시정지 요청이다. '저장'은 진행 상태 보존을 뜻하며 관찰 기록이나 종료가 아니다.",
    "complete": "작업자의 현재 단계 완료 보고다. 다음 단계 진행 언급은 이전 단계 조회가 아니다.",
    "undo_complete": "직전 완료 표시의 철회다. 이전 단계 조회나 센서 조회가 아니다.",
    "repeat": "방금 읽은 안내의 재생 요청이다. 단계 이름 속 센서 단어는 센서 조회 요청이 아니다.",
    "ambiguous_action": "원하는 동작이 드러나지 않은 짧은 요청이다. 미완료 진술이 없으므로 not_done이 아니다.",
    "validate_current_step": "현재 단계의 센서 기준 검증 요청이다(보호용 예문).",
    "record_observation": "관찰 문장을 그대로 기록하는 요청이다(보호용 예문).",
    "previous": "완료 상태를 바꾸지 않는 이전 단계 안내 조회다(보호용 예문).",
}


def supplemental(prompt):
    rng = random.Random(SEED)
    rows, seen = [], set()
    for intent, count in COUNTS.items():
        frames = CORE[intent]
        n = 0
        attempts = 0
        while n < count:
            attempts += 1
            if attempts > count * 200: raise ValueError("Could not generate enough unique rows for " + intent)
            frame = frames[n % len(frames)] if n < len(frames) else rng.choice(frames)
            p = rng.choice(PROCEDURES)
            s, last = rng.sample(STEPS, 2)
            obs = rng.choice(OBSERVATIONS)
            core = fill(frame, {"p": p, "s": s, "last": last, "obs": obs})
            bg = "" if rng.random() < 0.25 else rng.choice(BACKGROUND)
            utterance = (bg + " " + core).strip()
            key = "".join(utterance.split())
            if key in seen: continue
            seen.add(key)
            tgt = target(intent, obs)
            function = tgt["function"] if tgt["type"] == "command" else tgt["type"]
            label = tgt["arguments"].get("action") if tgt["type"] == "command" else tgt["reason"]
            label = label or ("record" if function == "record_observation" else "validate")
            rows.append({"id": "HV4_%s_%03d" % (intent, n), "function": function, "intent": label,
                         "template_group": "HV4_%s_%02d" % (intent, frames.index(frame)), "source": "assistant_synthetic_v4",
                         "background": bg, "review_rationale": RATIONALE[intent],
                         "messages": [{"role": "system", "content": prompt},
                                      {"role": "user", "content": json.dumps({"context": context(intent, p, s, last, n), "utterance": utterance}, ensure_ascii=False)},
                                      {"role": "assistant", "content": json.dumps(tgt, ensure_ascii=False, separators=(",", ":"))}]})
            n += 1
    return rows
