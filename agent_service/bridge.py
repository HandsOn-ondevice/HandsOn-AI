"""Stateless intent proposals for the frontend's researcher-workflow contract.

This module never calls WorkflowRepository, writes a session, reads a physical
sensor, or performs a command. The caller-supplied session is untrusted context;
the workflow owner must validate any proposal against its current stored state.
"""
from __future__ import annotations

import copy
from datetime import datetime
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("명령 계약을 불러올 수 없습니다.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_contract = _module("handson_bridge_contract", ROOT / "hands_on_llama_baseline/contract.py")
_rules = _module("handson_bridge_rules", ROOT / "hands_on_app_gateway/command_rules.py")
_reasons = json.loads((ROOT / "hands_on_llama_baseline/data/reason_codes.json").read_text())

CHOICES = [
    {"choice": "repeatGuidance", "label": "현재 안내를 다시 듣기"},
    {"choice": "remeasure", "label": "같은 조건·회차 다시 측정"},
    {"choice": "doNothing", "label": "아무것도 하지 않기"},
]
_AMBIGUOUS = {"다시해줘", "다시해주세요", "다시해", "그거다시해줘"}
_REMEASURE = {"다시측정해", "다시측정해줘", "다시측정해주세요", "같은조건다시측정해", "같은조건회차다시측정", "같은조건·회차다시측정"}
# The model was trained without any punctuation; STT adds full stops and commas
# ("엘리디 점등 확인 다 했어." flipped from complete to clarification). Question marks stay.
_MODEL_PUNCT = re.compile(r"[.,!。！、，]")
# A device must be named before an LED proposal; "전원 커넥터 결합 완료" was read as LED off.
_LED_NAMED = re.compile(r"led|엘이디|엘리디|표시등|조명|램프|불", re.IGNORECASE)
# Negation/hold markers, matched on spaceless text. The model proposed completion for
# "완료라고 하지 마" and "측정 중이니까 끝났다고 하지 마", so a model-proposed start or
# completion with any of these is withheld, and so are pause/resume/end, which the backend
# can run. It only ever removes a proposal; the exact rule alias "현재 단계 완료" still
# completes without the model.
_NEGATION = re.compile(r"지마|말고|않|못|아직|아니|덜|안(?!내|녕|전|쪽|에|정|심)")
# Short completion reports ("전원 커넥터 결합 완료", "소비전류 확인 마쳤어"). The model saw
# only 12 sentences of four words or fewer and read 8 of 18 such reports as LED, session end
# or step validation. Fires only when the whole sentence is at most six words, ends with a
# completion word, names what was done, and has no question, negation, condition, quote or
# other command word. On the labeled data it fired 10 times, all labeled complete.
_DONE = re.compile(r"^(?P<head>.+?)\s*(완료|완료했어요?|완료했습니다|완료됐어요?|끝났어요?|끝났습니다|끝냈어요?|"
                   r"마쳤어요?|마췄어|마쳤습니다|다\s?했어요?)(\s*다음으로(\s*(가자|넘어가자|가\s?줘|넘어가\s?줘))?)?$")
_DONE_BLOCK = re.compile(r"면|거든|다고|라고|냐|니까|는데|취소|되돌|켜|꺼|끄|시작|다시|반복|종료|기록|저장|멈|정지|재개|"
                         r"확인해|알려|보여|맞는지|할게|하자|처리|누르|눌러|버튼|체크|표시")
_VAGUE_HEAD = {"다", "이제", "지금", "나", "저", "그거", "그것", "이거", "이것", "저거", "그", "이"}


def _short_completion(model_text: str) -> bool:
    if "?" in model_text or len(model_text.split()) > 6:
        return False
    found = _DONE.match(model_text)
    if not found or found.group("head").strip() in _VAGUE_HEAD:
        return False
    compact = re.sub(r"\s", "", model_text)
    return not _NEGATION.search(compact) and not _DONE_BLOCK.search(compact)


_NO_ACTION = {"아무것도하지않기", "아무것도하지마", "아무것도하지마세요"}
_PHASES = {"preparing", "awaitingDeviceCheck", "readyToExecute", "running"}
_ATTEMPT_STATES = {"sampling", "waiting", "ready", "held", "error", "superseded", "valid"}


class BridgeError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def _require(test: bool, message: str):
    if not test:
        raise BridgeError("INVALID_REQUEST", message)


def _string(value: Any, maximum: int = 200) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= maximum


def _cursor_valid(value: Any) -> bool:
    return (isinstance(value, dict) and all(_string(value.get(k)) for k in ("cursorId", "stepId", "conditionId"))
            and type(value.get("trialIndex")) is int and value["trialIndex"] > 0)


def _input(body: Any):
    _require(isinstance(body, dict) and set(body) == {"requestId", "expectedRevision", "utterance", "session"},
             "requestId·expectedRevision·utterance·session 필드가 필요합니다.")
    _require(_string(body["requestId"], 100), "올바른 요청 ID가 필요합니다.")
    _require(type(body["expectedRevision"]) is int and body["expectedRevision"] >= 0, "상태 버전은 0 이상의 정수여야 합니다.")
    _require(_string(body["utterance"], 200), "발화는 공백을 제외한 내용이 있는 200자 이내 문장이어야 합니다.")
    s = body["session"]
    _require(isinstance(s, dict), "앱의 실험 세션 스냅샷이 필요합니다.")
    required = {"sessionId", "operatorId", "source", "procedure", "phase", "revision", "createdAt", "updatedAt", "checks", "evidence", "events", "deviceChecks"}
    _require(required.issubset(s), "실험 세션의 필수 필드가 누락되었습니다.")
    _require(all(_string(s[k]) for k in ("sessionId", "operatorId", "createdAt", "updatedAt")), "세션 ID·작업자·생성 및 갱신 시각을 확인해 주세요.")
    _require(isinstance(s["source"], str) and s["source"] in {"mock", "api"} and isinstance(s["phase"], str) and s["phase"] in _PHASES, "실험 세션의 출처 또는 진행 상태가 올바르지 않습니다.")
    _require(type(s["revision"]) is int and s["revision"] >= 0, "세션 상태 버전이 올바르지 않습니다.")
    if s["revision"] != body["expectedRevision"]:
        raise BridgeError("REVISION_CONFLICT", "전달한 세션과 요청의 버전이 다릅니다. 앱 상태를 다시 확인해 주세요.", 409)
    for key in ("checks", "evidence", "events", "deviceChecks"):
        _require(isinstance(s[key], list) and len(s[key]) <= 5000 and all(isinstance(v, dict) for v in s[key]), "세션의 확인 항목·이력 형식이 올바르지 않습니다.")
    p = s["procedure"]
    _require(isinstance(p, dict) and all(_string(p.get(k)) for k in ("procedureId", "version", "title", "deviceId")), "선택한 절차의 ID·버전·제목·장치가 필요합니다.")
    _require(p.get("approval") == "approved" and isinstance(p.get("preparation"), list), "승인된 절차와 준비 항목이 필요합니다.")
    _require(all(isinstance(v, dict) for v in p["preparation"]), "절차 준비 항목이 올바르지 않습니다.")
    definition = p.get("execution")
    if definition is not None:
        _require(isinstance(definition, dict) and isinstance(definition.get("conditions"), list) and all(isinstance(v, dict) for v in definition["conditions"]), "절차의 측정 조건 정의가 올바르지 않습니다.")
    device = p.get("deviceCheck")
    if device is not None:
        _require(isinstance(device, dict) and isinstance(device.get("sensors"), list) and all(isinstance(v, dict) and isinstance(v.get("metrics"), list) and all(isinstance(m, dict) and _string(m.get("id")) and _string(m.get("unit")) for m in v["metrics"]) for v in device["sensors"]), "절차의 장치·센서 정의가 올바르지 않습니다.")
    e = s.get("execution")
    if e is not None:
        _require(isinstance(e, dict) and {"cursor", "attempts", "pendingVoice"}.issubset(e), "실행 스냅샷의 커서·측정 시도·음성 확인 상태가 필요합니다.")
        _require(e["cursor"] is None or _cursor_valid(e["cursor"]), "현재 조건·회차 커서가 올바르지 않습니다.")
        _require(isinstance(e["attempts"], list) and len(e["attempts"]) <= 5000, "측정 시도 목록을 확인해 주세요.")
        for a in e["attempts"]:
            _require(isinstance(a, dict) and _string(a.get("attemptId")) and _cursor_valid(a.get("cursor"))
                     and isinstance(a.get("status"), str) and a["status"] in _ATTEMPT_STATES and _string(a.get("requestedAt")), "측정 시도의 ID·커서·상태·요청 시각이 올바르지 않습니다.")
        _require(e["pendingVoice"] is None or isinstance(e["pendingVoice"], dict), "음성 확인 대기 상태를 확인해 주세요.")
        _require(isinstance(e.get("recoveries", []), list) and all(isinstance(v, dict) for v in e.get("recoveries", [])), "복구 이력 형식이 올바르지 않습니다.")
        _require(all(_cursor_valid(v.get("cursor")) for v in e.get("recoveries", [])), "복구 이력의 커서가 올바르지 않습니다.")
    return s


def _current(s):
    e = s.get("execution") or {}
    cursor = e.get("cursor")
    latest = next((a for a in reversed(e.get("attempts", [])) if cursor and a["cursor"]["cursorId"] == cursor["cursorId"]), None)
    return cursor, latest


def _context(s):
    cursor, latest = _current(s)
    p, e = s["procedure"], s.get("execution") or {}
    conditions = (p.get("execution") or {}).get("conditions", [])
    condition = next((v for v in conditions if isinstance(v, dict) and cursor and v.get("id") == cursor["conditionId"]), None)
    configured = sorted({m.get("id") for sensor in (p.get("deviceCheck") or {}).get("sensors", [])
                         if isinstance(sensor, dict) for m in sensor.get("metrics", [])
                         if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"] in _contract.SENSORS - {"all"}})
    state = "running" if s["phase"] == "running" else "ready"
    if latest and latest["status"] in {"held", "error"}:
        state = "held"
    return {
        "selected_procedure": {"id": p["procedureId"], "title": p["title"], "version": p["version"], "status": "approved"},
        "session_state": state,
        "current_step": ({**cursor, "title": f"{condition.get('label', cursor['conditionId']) if condition else cursor['conditionId']} 조건 {cursor['trialIndex']}회차"} if cursor else None),
        "last_completed_step": next((a["cursor"] for a in reversed(e.get("attempts", [])) if a["status"] == "valid"), None),
        "last_assistant_prompt": ("현재 안내 다시 듣기, 같은 조건·회차 다시 측정, 아무것도 하지 않기 중 하나를 선택해 주세요." if e.get("pendingVoice") else None),
        "configured_sensors": configured,
    }


def _execution_reason(s, allow_pending=False):
    e = s.get("execution") or {}
    cursor, latest = _current(s)
    if s["phase"] != "running":
        return "장치 점검을 마치고 실험 실행 화면으로 이동해 주세요."
    definition = s["procedure"].get("execution") or {}
    conditions = definition.get("conditions")
    if not isinstance(conditions, list) or not conditions or not cursor:
        return "진행할 실행 정의나 현재 측정 회차가 없습니다. 앱 상태를 확인해 주세요."
    condition = next((v for v in conditions if isinstance(v, dict) and v.get("id") == cursor["conditionId"]), None)
    if not condition or type(condition.get("repetitions")) is not int or not 1 <= cursor["trialIndex"] <= condition["repetitions"]:
        return "현재 회차와 절차의 조건 정의가 일치하지 않습니다."
    if e.get("pendingVoice") and not allow_pending:
        return "모호한 음성 확인이 남아 있습니다. S07에서 뜻을 선택하거나 취소해 주세요."
    if latest and latest["status"] == "sampling":
        return "측정 응답을 기다리고 있습니다. 응답을 받은 뒤 다시 요청해 주세요."
    recovery = (e.get("recoveries") or [None])[-1]
    if ((latest and latest["status"] in {"held", "error"}) or
            (recovery and (recovery.get("cursor") or {}).get("cursorId") == cursor["cursorId"] and recovery.get("status") != "recovered")):
        return "현재 측정이 보류 또는 오류 상태입니다. 앱의 센서 확인·복구 흐름을 먼저 진행해 주세요."
    return None


def _time(value):
    if not isinstance(value, str):
        return None
    try:
        d = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return d.timestamp() if d.tzinfo else None
    except (ValueError, OverflowError, OSError):
        return None


def _sample_issue(s, attempt):
    """Check snapshot consistency, never impose a fabricated TTL/safety range."""
    cursor, _ = _current(s)
    report = attempt.get("report")
    if attempt["cursor"] != cursor or not isinstance(report, dict):
        return True
    if report.get("attemptId", attempt["attemptId"]) != attempt["attemptId"] or report.get("cursorId") != cursor["cursorId"] or report.get("source") != s["source"] or report.get("stability") != "stable" or report.get("holdReason"):
        return True
    d = report.get("diagnostics")
    definition = s["procedure"].get("deviceCheck")
    if not isinstance(d, dict) or not isinstance(definition, dict) or not isinstance(definition.get("sensors"), list):
        return True
    if d.get("source") != s["source"] or d.get("deviceId") != definition.get("deviceId") or d.get("connection") != "connected" or d.get("issue") or _time(d.get("checkedAt")) is None:
        return True
    sensors, requested = d.get("sensors"), _time(attempt.get("requestedAt"))
    if not isinstance(sensors, list) or requested is None:
        return True
    requirements = [v for v in definition["sensors"] if isinstance(v, dict) and v.get("required")]
    if not requirements:
        return True
    for req in requirements:
        matches = [v for v in sensors if isinstance(v, dict) and v.get("sensorId") == req.get("sensorId")]
        if len(matches) != 1:
            return True
        sensor = matches[0]
        checked = _time(sensor.get("checkedAt"))
        if sensor.get("status") != "passed" or sensor.get("issue") or checked is None or checked > _time(d["checkedAt"]):
            return True
        if not isinstance(sensor.get("readings"), list) or not req.get("metrics"):
            return True
        for metric in req["metrics"]:
            if not isinstance(metric, dict):
                return True
            values = [v for v in sensor["readings"] if isinstance(v, dict) and v.get("metricId") == metric.get("id")]
            if len(values) != 1:
                return True
            v = values[0]
            at, val = _time(v.get("observedAt")), v.get("value")
            if type(val) not in (int, float) or not math.isfinite(val) or v.get("unit") != metric.get("unit") or v.get("source") != s["source"] or at is None or not requested <= at <= checked:
                return True
    return False


def _response(body, kind, message, prediction=None, source="rule", called=False, command=None, choices=None):
    s = body["session"]
    cursor, latest = _current(s)
    return {"requestId": body["requestId"], "sessionId": s["sessionId"],
            "expectedRevision": body["expectedRevision"], "procedureVersion": s["procedure"]["version"],
            "cursor": copy.deepcopy(cursor), "sampleAttemptId": latest["attemptId"] if latest else None,
            "kind": kind, "message": message, "interpretation": {"source": source, "modelCalled": called},
            "prediction": copy.deepcopy(prediction), "workflowCommand": copy.deepcopy(command),
            "choices": copy.deepcopy(choices or []), "executionPerformed": False,
            "contextAuthority": "client_snapshot_unverified", "requiresWorkflowValidation": True,
            "requiresUserConfirmation": kind == "proposal" and command is not None}


def interpret_request(body, backend):
    """Return an interpretation/proposal; this function does not execute it."""
    s = _input(body)
    # A private copy protects the caller even when an injected backend changes its context.
    body = copy.deepcopy(body)
    s = body["session"]
    text = body["utterance"].strip()
    normalized = _rules.normalize(text)
    cursor, latest = _current(s)
    if normalized in _AMBIGUOUS:
        issue = _execution_reason(s, allow_pending=True)
        if issue:
            return _response(body, "blocked", issue)
        command = None if (s.get("execution") or {}).get("pendingVoice") else {"type": "requestVoiceClarification", "cursorId": cursor["cursorId"], "utterance": text}
        return _response(body, "clarification", "현재 안내를 다시 들을지, 같은 조건·회차를 다시 측정할지 선택해 주세요. 선택 전에는 작업을 진행하지 않습니다.", command=command, choices=CHOICES)
    if normalized in _REMEASURE:
        issue = _execution_reason(s)
        return _response(body, "blocked", issue) if issue else _response(body, "proposal", "같은 조건·회차의 새 측정 응답 요청을 제안합니다. 실제 재측정은 앱에서 다시 검증하고 확인한 뒤 처리해야 합니다.", command={"type": "requestExecutionSample", "cursorId": cursor["cursorId"]})
    if normalized in _NO_ACTION:
        return _response(body, "no_op", "요청한 동작을 실행하지 않았습니다. S07에 확인 요청이 남아 있으면 앱에서 미실행 선택 또는 취소를 확정해 주세요.")
    match = _rules.resolve(text)
    source, called = "rule", False
    model_text = re.sub(r"\s+", " ", _MODEL_PUNCT.sub(" ", text)).strip() or text
    if match:
        prediction = _contract.parse_prediction(json.dumps(match[0], ensure_ascii=False), _reasons)
    elif _short_completion(model_text):
        prediction = _contract.parse_prediction(json.dumps({"type": "command", "function": "step_control", "arguments": {"action": "complete"}, "reason": None, "question": None}), _reasons)
    else:
        source, called = "v2", True
        try:
            if backend is None or backend.metadata().get("mode") == "manual_only":
                return _response(body, "recovery_required", "명령 해석 모델을 사용할 수 없습니다. 앱에서 수동으로 동작을 선택해 주세요.", source="unavailable")
            result = backend.interpret(model_text, copy.deepcopy(_context(s)))
            if not isinstance(result, dict) or not isinstance(result.get("raw_output"), str) or len(result["raw_output"]) > 65536:
                raise ValueError("invalid model output")
            prediction = _contract.parse_prediction(result["raw_output"], _reasons)
        except Exception:
            return _response(body, "recovery_required", "모델의 해석 결과를 사용할 수 없습니다. 다시 말하거나 앱의 수동 동작을 선택해 주세요.", source="unavailable", called=called)

    def reply(kind, message, command=None, choices=None):
        return _response(body, kind, message, prediction, source, called, command, choices)

    def ask_action():
        issue = _execution_reason(s, allow_pending=True)
        if issue:
            return reply("blocked", issue)
        command = None if (s.get("execution") or {}).get("pendingVoice") else {"type": "requestVoiceClarification", "cursorId": cursor["cursorId"], "utterance": text}
        return reply("clarification", "원하는 동작을 선택해 주세요. 현재 안내 반복·같은 조건 재측정·미실행 중에서 확인할 수 있습니다.", command, CHOICES)

    if prediction["type"] != "command":
        reason = prediction["reason"]
        messages = {
            "missing_history": "참조할 이전 발화가 없습니다. 원하는 동작을 완전한 문장으로 다시 말해 주세요.",
            "missing_procedure": "실행할 승인 절차를 앱에서 선택해 주세요.",
            "not_done": "아직 작업이 끝나지 않았다는 보고로 해석했습니다. 현재 회차를 완료하지 않았습니다.",
            "negated": "실행하지 말라는 요청으로 해석했습니다. 작업 상태를 바꾸지 않았습니다.",
            "ambiguous_cancel": "현재 앱은 직전 완료 취소와 작업 종료 명령을 제공하지 않습니다. 요청한 대상을 먼저 확인해 주세요.",
            "ambiguous_confirmation": "짧은 동의만으로 실행하지 않습니다. 앱의 확인 화면에서 내용을 확인해 주세요.",
        }
        if reason == "ambiguous_action":
            return ask_action()
        return reply(prediction["type"], messages.get(reason, "요청을 실행하지 않았습니다. 원하는 동작을 한 가지씩 구체적으로 말하거나 앱에서 선택해 주세요."))
    fn, args = prediction["function"], prediction["arguments"]
    if fn == "set_actuator" and not _LED_NAMED.search(text):
        return ask_action()
    if fn in {"set_actuator", "record_observation", "validate_current_step"}:
        return reply("unsupported", "이 기능은 현재 모바일 작업 명령 계약에 연결되어 있지 않습니다. 장치 제어·관찰 기록·단계 판정을 실행하지 않았습니다.")
    if fn == "read_sensor":
        report = latest.get("report") if latest else None
        diagnostic = report.get("diagnostics") if isinstance(report, dict) else None
        if not diagnostic and s["deviceChecks"]:
            diagnostic = s["deviceChecks"][-1].get("report")
        sensor = args["sensor"]
        values = []
        if isinstance(diagnostic, dict) and isinstance(diagnostic.get("sensors"), list):
            for item in diagnostic["sensors"]:
                if not isinstance(item, dict):
                    continue
                readings = item.get("readings")
                if not isinstance(readings, list):
                    continue
                for value in readings:
                    if isinstance(value, dict) and (sensor == "all" or value.get("metricId") == sensor):
                        values.append(f"{value.get('metricId')}: {value.get('value')} {value.get('unit')} ({value.get('observedAt')})")
        if not values:
            return reply("information", "전달받은 스냅샷에 요청한 센서값이 없습니다. 실제 센서를 읽거나 재측정하지 않았습니다.")
        return reply("information", "전달받은 스냅샷의 마지막 센서값입니다. 실제 센서를 새로 읽거나 재측정한 결과가 아닙니다. " + " / ".join(values))
    action = args.get("action")
    if called and action in {"start", "complete", "pause", "resume", "end"} and _NEGATION.search(re.sub(r"\s", "", text)):
        return reply("no_op", "부정하거나 미루는 표현이 들어 있어 시작·완료·일시정지·재개·종료를 제안하지 않았습니다. 진행하려면 '현재 단계 완료'처럼 짧게 다시 말하거나 앱에서 선택해 주세요.")
    if action in {"pause", "resume", "end", "undo_complete", "previous"}:
        return reply("unsupported", "요청한 일시정지·재개·종료·직전 완료 취소·이전 단계 조회는 현재 앱 명령 계약에서 지원하지 않습니다. 다른 동작으로 바꾸어 실행하지 않았습니다.")
    if action == "start":
        if s["phase"] != "readyToExecute":
            return reply("blocked", "준비와 장치 점검을 완료해 실행 준비 상태가 된 뒤 시작해 주세요. 이미 실행 중인 실험을 새로 시작하지 않습니다.")
        return reply("proposal", "실험 시작을 제안합니다. 앱에서 준비·장치 점검 근거를 다시 확인하고 확정해야 합니다.", {"type": "startExecution"})
    if action == "help":
        topic = args["topic"]
        preparations = s["procedure"]["preparation"]
        if topic in {"materials", "confirmation"}:
            lines = [p.get("guidance") or p.get("title") for p in preparations if p.get("owner") == "operator"]
            lines = [v for v in lines if _string(v, 1000)]
            return reply("information", "절차에 제공된 작업자 준비 확인 안내입니다. " + " / ".join(lines) if lines else "전달받은 절차에 준비물·작업자 확인 상세가 없습니다. 숙련자의 절차 설명을 확인해 주세요.")
        return reply("information", "전달받은 절차에 요청한 주의사항·도구·작업 방법의 상세 안내가 없습니다. 현재 안내 반복으로 대신하지 않았습니다. 숙련자의 설명을 확인해 주세요.")
    issue = _execution_reason(s)
    if issue:
        return reply("blocked", issue)
    if action == "repeat":
        condition = _context(s)["current_step"]["title"]
        return reply("information", f"현재 안내입니다. {condition} 측정 응답을 확인하고 작업이 끝났으면 완료를 요청해 주세요. 안내만 반복하며 새 측정을 요청하지 않습니다.")
    if action == "complete":
        if latest is None or latest["status"] != "ready" or _sample_issue(s, latest):
            return reply("blocked", "현재 조건·회차의 준비된 최신 측정 응답이 필요합니다. 앱에서 측정 상태와 근거를 확인한 뒤 완료를 요청해 주세요.")
        return reply("proposal", "현재 조건·회차 완료를 제안합니다. 앱에서 커서와 측정 시도를 다시 검증하고 사용자가 확인한 뒤 처리해야 합니다.", {"type": "completeExecutionStep", "cursorId": cursor["cursorId"], "sampleAttemptId": latest["attemptId"]})
    return reply("unsupported", "현재 앱에서 지원하는 동작으로 연결할 수 없습니다. 작업 상태를 바꾸지 않았습니다.")
