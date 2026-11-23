"""Contract tests use stub outputs only; no model, training or device access."""
import copy
import json
import unittest

try:
    from .bridge import BridgeError, interpret_request
except ImportError:
    from bridge import BridgeError, interpret_request


def command(action, function="step_control", **kwargs):
    return {"type": "command", "function": function, "arguments": {"action": action, **kwargs}, "reason": None, "question": None}


class Stub:
    def __init__(self, output=None, failure=False, manual=False):
        self.output, self.failure, self.manual = output, failure, manual
        self.calls = []

    def metadata(self):
        return {"mode": "manual_only" if self.manual else "v2"}

    def interpret(self, text, context):
        self.calls.append((text, copy.deepcopy(context)))
        context["selected_procedure"]["title"] = "mutated only in private context"
        if self.failure:
            raise RuntimeError("secret backend traceback must not be exposed")
        return {"raw_output": self.output if isinstance(self.output, str) else json.dumps(self.output)}


def snapshot():
    at = "2026-11-09T10:00:00+09:00"
    cursor = {"cursorId": "cursor-50-2", "stepId": "measure:output-50", "conditionId": "output-50", "trialIndex": 2}
    diagnostics = {"source": "mock", "deviceId": "mock-orange-pi-5-plus", "connection": "connected", "checkedAt": at,
                   "sensors": [{"sensorId": "ina219", "status": "passed", "checkedAt": at,
                                "readings": [{"metricId": "voltage", "value": 5.01, "unit": "V", "observedAt": at, "source": "mock"}]}]}
    attempt = {"attemptId": "attempt-50-2", "cursor": copy.deepcopy(cursor), "status": "ready", "requestedAt": at,
               "report": {"attemptId": "attempt-50-2", "cursorId": cursor["cursorId"], "source": "mock", "stability": "stable", "diagnostics": diagnostics}}
    return {"sessionId": "session-fixture", "operatorId": "researcher-fixture", "source": "mock", "phase": "running", "revision": 8,
            "createdAt": at, "updatedAt": at, "checks": [], "evidence": [], "events": [], "deviceChecks": [],
            "procedure": {"procedureId": "mock-led-output", "version": "1.2", "approval": "approved", "title": "LED 특성 측정", "deviceId": "LED-M03",
                          "preparation": [{"id": "materials", "title": "필수 준비물 확인", "guidance": "실습 준비물을 확인해 주세요.", "owner": "operator"}],
                          "execution": {"provenance": "mock-draft", "profileVersion": "led-draft-1", "settlingSeconds": 5,
                                        "conditions": [{"id": "output-50", "label": "50%", "repetitions": 3}]},
                          "deviceCheck": {"deviceId": "mock-orange-pi-5-plus", "title": "Orange Pi 5+", "sensors": [
                              {"sensorId": "ina219", "required": True, "metrics": [{"id": "voltage", "label": "전압", "unit": "V"}]}]}},
            "execution": {"cursor": cursor, "attempts": [attempt], "pendingVoice": None}}


def request(utterance="현재 단계 완료했어", session=None):
    session = snapshot() if session is None else session
    return {"requestId": "request-fixture", "expectedRevision": session["revision"], "utterance": utterance, "session": session}


class BridgeTests(unittest.TestCase):
    def invoke(self, body=None, backend=None):
        body = request() if body is None else body
        old = copy.deepcopy(body)
        result = interpret_request(body, backend)
        self.assertEqual(body, old)
        self.assertFalse(result["executionPerformed"])
        self.assertEqual(result["contextAuthority"], "client_snapshot_unverified")
        self.assertTrue(result["requiresWorkflowValidation"])
        self.assertEqual(result["expectedRevision"], body["expectedRevision"])
        return result

    def test_clear_complete_proposes_current_cursor_without_backend_or_mutation(self):
        backend = Stub(failure=True)
        r = self.invoke(backend=backend)
        self.assertEqual(backend.calls, [])
        self.assertEqual(r["interpretation"], {"source": "rule", "modelCalled": False})
        self.assertEqual(r["workflowCommand"], {"type": "completeExecutionStep", "cursorId": "cursor-50-2", "sampleAttemptId": "attempt-50-2"})
        self.assertEqual(r["procedureVersion"], "1.2")
        self.assertTrue(r["requiresUserConfirmation"])

    def test_start_only_at_ready_to_execute(self):
        for phase in ("preparing", "awaitingDeviceCheck", "running", "readyToExecute"):
            s = snapshot(); s["phase"] = phase
            r = self.invoke(request("작업 시작해", s))
            self.assertEqual(r["kind"], "proposal" if phase == "readyToExecute" else "blocked")
            self.assertEqual(r["workflowCommand"], {"type": "startExecution"} if phase == "readyToExecute" else None)

    def test_paused_related_commands_are_not_remapped(self):
        for utterance in ("일시정지해", "재개", "직전 완료 취소해"):
            r = self.invoke(request(utterance))
            self.assertEqual(r["kind"], "unsupported")
            self.assertIsNone(r["workflowCommand"])
        for action, fn in (("end", "session_control"), ("previous", "step_control")):
            r = self.invoke(request("규칙에 없는 표현"), Stub(command(action, fn)))
            self.assertEqual(r["kind"], "unsupported")

    def test_repeat_is_information_and_never_remeasurement(self):
        r = self.invoke(request("반복 안내"))
        self.assertEqual(r["kind"], "information")
        self.assertIsNone(r["workflowCommand"])
        self.assertIn("새 측정을 요청하지", r["message"])

    def test_remeasurement_rule_does_not_forge_trained_prediction(self):
        r = self.invoke(request("다시 측정해"))
        self.assertIsNone(r["prediction"])
        self.assertEqual(r["workflowCommand"], {"type": "requestExecutionSample", "cursorId": "cursor-50-2"})

    def test_ambiguous_utterance_proposes_clarification_not_execution(self):
        r = self.invoke(request("다시 해줘"))
        self.assertEqual(r["kind"], "clarification")
        self.assertEqual([v["choice"] for v in r["choices"]], ["repeatGuidance", "remeasure", "doNothing"])
        self.assertEqual(r["workflowCommand"]["type"], "requestVoiceClarification")
        self.assertFalse(r["requiresUserConfirmation"])

    def test_pending_voice_and_sampling_or_recovery_block_completion(self):
        for status in ("sampling", "waiting", "held", "error", "superseded", "valid"):
            s = snapshot(); s["execution"]["attempts"][0]["status"] = status
            self.assertEqual(self.invoke(request(session=s))["kind"], "blocked")
        s = snapshot(); s["execution"]["pendingVoice"] = {"commandId": "pending-fixture"}
        self.assertEqual(self.invoke(request(session=s))["kind"], "blocked")
        r = self.invoke(request("다시 해줘", s))
        self.assertEqual(r["kind"], "clarification")
        self.assertIsNone(r["workflowCommand"])
        s = snapshot(); s["execution"]["recoveries"] = [{"cursor": copy.deepcopy(s["execution"]["cursor"]), "status": "checking"}]
        self.assertEqual(self.invoke(request(session=s))["kind"], "blocked")

    def test_current_latest_attempt_wins_over_old_ready(self):
        s = snapshot(); latest = copy.deepcopy(s["execution"]["attempts"][0]); latest.update(attemptId="latest-waiting", status="waiting")
        s["execution"]["attempts"].append(latest)
        self.assertEqual(self.invoke(request(session=s))["kind"], "blocked")

    def test_sample_source_cursor_attempt_time_units_and_values_are_checked(self):
        changes = [
            lambda a: a["report"].update(source="api"),
            lambda a: a["report"].update(cursorId="different"),
            lambda a: a["report"].update(attemptId="different"),
            lambda a: a["report"].update(stability="waiting"),
            lambda a: a["report"]["diagnostics"]["sensors"][0].update(status="stale"),
            lambda a: a["report"]["diagnostics"]["sensors"][0]["readings"][0].update(observedAt="2026-11-09T09:59:59+09:00"),
            lambda a: a["report"]["diagnostics"]["sensors"][0]["readings"][0].update(unit="mV"),
            lambda a: a["report"]["diagnostics"]["sensors"][0]["readings"][0].update(value=None),
            lambda a: a["cursor"].update(conditionId="different"),
        ]
        for change in changes:
            s = snapshot(); change(s["execution"]["attempts"][0])
            self.assertEqual(self.invoke(request(session=s))["kind"], "blocked")

    def test_model_output_and_context_are_used_without_session_mutation(self):
        b = Stub(command("complete"))
        r = self.invoke(request("현재 회차 측정은 마무리됐으니 넘어가 줘"), b)
        self.assertEqual(r["interpretation"], {"source": "v2", "modelCalled": True})
        self.assertEqual(b.calls[0][1]["selected_procedure"]["id"], "mock-led-output")
        self.assertEqual(b.calls[0][1]["current_step"]["conditionId"], "output-50")
        self.assertEqual(b.calls[0][1]["configured_sensors"], ["voltage"])

    def test_unavailable_failed_and_invalid_model_outputs_do_not_leak_errors(self):
        invalid = [Stub(failure=True), Stub("not JSON"), Stub('{"type":"command","type":"no_op"}'),
                   Stub({"type": "command", "function": "step_control", "arguments": {"action": "remeasure"}, "reason": None, "question": None}),
                   Stub(command("complete") | {"extra": True}), Stub(manual=True), None]
        for backend in invalid:
            r = self.invoke(request("모델이 필요한 새 표현"), backend)
            self.assertEqual(r["kind"], "recovery_required")
            self.assertIsNone(r["workflowCommand"])
            self.assertNotIn("secret", r["message"])
            self.assertNotIn("traceback", r["message"])

    def test_missing_history_is_previous_utterance_not_completion_history(self):
        p = {"type": "clarification", "function": None, "arguments": {}, "reason": "missing_history", "question": "unsupported generated wording"}
        r = self.invoke(request("아까 그거"), Stub(p))
        self.assertIn("이전 발화", r["message"])
        self.assertNotIn("직전 완료", r["message"])

    def test_sensor_query_reports_snapshot_and_never_fresh_read(self):
        p = {"type": "command", "function": "read_sensor", "arguments": {"sensor": "voltage"}, "reason": None, "question": None}
        r = self.invoke(request("전압 읽어줘"), Stub(p))
        self.assertEqual(r["kind"], "information")
        self.assertIn("5.01 V", r["message"])
        self.assertIn("스냅샷", r["message"])
        self.assertIsNone(r["workflowCommand"])

    def test_missing_snapshot_readings_are_not_an_unhandled_exception(self):
        p = {"type": "command", "function": "read_sensor", "arguments": {"sensor": "all"}, "reason": None, "question": None}
        s = snapshot(); s["execution"]["attempts"][0]["report"]["diagnostics"]["sensors"][0]["readings"] = None
        r = self.invoke(request("모든 센서값", s), Stub(p))
        self.assertIn("센서값이 없습니다", r["message"])
        self.assertIsNone(r["workflowCommand"])

    def test_help_does_not_treat_method_as_repeat(self):
        r = self.invoke(request("작업 방법 알려줘"), Stub(command("help", topic="method")))
        self.assertIn("상세 안내가 없습니다", r["message"])
        self.assertNotIn("현재 안내입니다", r["message"])
        r = self.invoke(request("준비물 알려줘"), Stub(command("help", topic="materials")))
        self.assertIn("실습 준비물을 확인", r["message"])

    def test_unsupported_schema_valid_functions_are_not_executed(self):
        values = [("set_actuator", {"device": "led", "state": "on"}), ("record_observation", {"text": "관찰"}), ("validate_current_step", {})]
        for fn, args in values:
            p = {"type": "command", "function": fn, "arguments": args, "reason": None, "question": None}
            r = self.invoke(request("LED 켜 줘" if fn == "set_actuator" else "지원하지 않는 기능 표현"), Stub(p))
            self.assertEqual(r["kind"], "unsupported")
            self.assertIsNone(r["workflowCommand"])

    def test_actuator_without_named_device_asks_instead(self):
        p = {"type": "command", "function": "set_actuator", "arguments": {"device": "led", "state": "off"}, "reason": None, "question": None}
        r = self.invoke(request("전원 커넥터 상태 바꿔 줘"), Stub(p))
        self.assertEqual(r["kind"], "clarification")
        self.assertEqual(r["workflowCommand"]["type"], "requestVoiceClarification")
        r = self.invoke(request("엘이디 꺼 줘"), Stub(p))
        self.assertEqual(r["kind"], "unsupported")

    def test_model_gets_stt_text_without_punctuation(self):
        stub = Stub(command("complete"))
        r = self.invoke(request("엘리디 점등 확인 다 했으니 넘어가 줘."), stub)
        self.assertEqual(stub.calls[0][0], "엘리디 점등 확인 다 했으니 넘어가 줘")
        self.assertEqual(r["workflowCommand"]["type"], "completeExecutionStep")
        stub = Stub(command("complete"))
        self.invoke(request("소비전류 확인 마쳤으니. 다음으로, 가자!"), stub)
        self.invoke(request("끝났어?"), stub)
        self.assertEqual([c[0] for c in stub.calls], ["소비전류 확인 마쳤으니 다음으로 가자", "끝났어?"])

    def test_model_completion_with_negation_is_withheld(self):
        for text in ["완료라고 하지 마", "측정 중이니까 끝났다고 하지 마.", "아직 완료 아니야", "시작하지 말고 기다려"]:
            stub = Stub(command("complete" if "시작" not in text else "start", "step_control" if "시작" not in text else "session_control"))
            r = self.invoke(request(text), stub)
            self.assertEqual(r["kind"], "no_op", text)
            self.assertIsNone(r["workflowCommand"])
        stub = Stub({"type": "command", "function": "session_control", "arguments": {"action": "pause"}, "reason": None, "question": None})
        r = self.invoke(request("멈추지 말고 계속해"), stub)
        self.assertEqual((r["kind"], r["workflowCommand"]), ("no_op", None))
        r = self.invoke(request("현재 단계 완료"), Stub(failure=True))
        self.assertEqual(r["workflowCommand"]["type"], "completeExecutionStep")
        r = self.invoke(request("안내받은 측정 끝났어"), Stub(command("complete")))
        self.assertEqual(r["workflowCommand"]["type"], "completeExecutionStep")

    def test_short_completion_report_skips_the_model(self):
        for text in ["전원 커넥터 결합 완료.", "소비전류 확인 마췄어. 다음으로", "이번 회차 끝났어", "배선 점검 마쳤어"]:
            r = self.invoke(request(text), Stub(failure=True))
            self.assertEqual(r["workflowCommand"]["type"], "completeExecutionStep", text)
            self.assertFalse(r["interpretation"]["modelCalled"])
        for text in ["완료라고 하지 마", "다 했어", "그거 다 했어", "측정 끝났어?", "끝나면 완료", "LED 켜기 완료",
                     "완료 취소 완료", "측정 끝났으면 완료", "확인 못 했어 완료", "아직 안 끝났어",
                     "보드 확인하고 케이블도 정리하고 센서 점검 완료"]:
            stub = Stub(command("repeat"))
            self.invoke(request(text), stub)
            self.assertEqual(len(stub.calls), 1, text)

    def test_no_action_is_not_cancellation_or_end(self):
        r = self.invoke(request("아무것도 하지 않기"))
        self.assertEqual(r["kind"], "no_op")
        self.assertIsNone(r["workflowCommand"])

    def test_request_validation_and_revision_conflict(self):
        modifications = [lambda b: b.pop("utterance"), lambda b: b.update(utterance="x"*201), lambda b: b.update(utterance=" "),
                         lambda b: b.update(expectedRevision=True), lambda b: b["session"].pop("operatorId"),
                         lambda b: b["session"].update(phase={}), lambda b: b["session"]["procedure"].update(execution=[]),
                         lambda b: b["session"]["procedure"].update(approval="draft"), lambda b: b.update(extra="unsupported")]
        for modify in modifications:
            b = request(); modify(b)
            with self.assertRaises(BridgeError) as error:
                interpret_request(b, None)
            self.assertEqual(error.exception.status, 400)
        b = request(); b["expectedRevision"] += 1
        with self.assertRaises(BridgeError) as error:
            interpret_request(b, None)
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(error.exception.code, "REVISION_CONFLICT")


if __name__ == "__main__":
    unittest.main()
