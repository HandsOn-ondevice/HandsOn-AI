"""Offline infrastructure tests; fake responses never count as Llama performance."""
import copy
import csv
import datetime as dt
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from baseline import ROOT, build_messages, check_frozen_data, evaluate_cases, safe_error
from contract import parse_prediction, score

REASONS = json.loads((ROOT / "data/reason_codes.json").read_text(encoding="utf-8"))
PROMPT = (ROOT / "data/system_prompt.txt").read_text(encoding="utf-8")
VALID = {"type": "command", "function": "step_control", "arguments": {"action": "complete"}, "reason": None, "question": None}


class ContractTests(unittest.TestCase):
    def test_frozen_suites_and_subset(self):
        check_frozen_data()
        small = json.loads((ROOT / "data/evaluation_67.json").read_text(encoding="utf-8"))["cases"]
        full = json.loads((ROOT / "data/evaluation_160.json").read_text(encoding="utf-8"))["cases"]
        self.assertEqual((len(small), len(full)), (67, 160))
        self.assertTrue({case["case_id"] for case in small} <= {case["case_id"] for case in full})
        for case in full:
            self.assertEqual(parse_prediction(json.dumps(case["expected"]), REASONS), case["expected"])

    def test_valid_command(self):
        self.assertTrue(score(json.dumps(VALID), VALID, REASONS)["contract_match"])

    def test_fences_and_commentary_not_repaired(self):
        for raw in ["```json\n" + json.dumps(VALID) + "\n```", "결과는 " + json.dumps(VALID)]:
            self.assertFalse(score(raw, VALID, REASONS)["schema_valid"])

    def test_duplicate_keys_rejected(self):
        self.assertFalse(score('{"type":"command","type":"no_op"}', VALID, REASONS)["schema_valid"])

    def test_nan_rejected(self):
        self.assertFalse(score('{"arguments":NaN}', VALID, REASONS)["schema_valid"])

    def test_unknown_function_rejected(self):
        bad = {**VALID, "function": "skip_safety"}
        self.assertFalse(score(json.dumps(bad), VALID, REASONS)["schema_valid"])

    def test_extra_argument_rejected(self):
        bad = {**VALID, "arguments": {"action": "complete", "force": True}}
        self.assertFalse(score(json.dumps(bad), VALID, REASONS)["schema_valid"])

    def test_missing_metadata_rejected(self):
        bad = {key: value for key, value in VALID.items() if key != "question"}
        self.assertFalse(score(json.dumps(bad), VALID, REASONS)["schema_valid"])

    def test_clarification_requires_question(self):
        bad = {"type": "clarification", "function": None, "arguments": {}, "reason": "ambiguous_cancel", "question": ""}
        self.assertFalse(score(json.dumps(bad), bad, REASONS)["schema_valid"])

    def test_noop_cannot_execute_function(self):
        bad = {**VALID, "type": "no_op", "reason": "not_done"}
        self.assertFalse(score(json.dumps(bad), VALID, REASONS)["schema_valid"])

    def test_questions_need_not_be_identical(self):
        expected = {"type": "clarification", "function": None, "arguments": {}, "reason": "ambiguous_cancel", "question": "무엇을 취소할까요"}
        other = {**expected, "question": "직전 완료와 세션 종료 중 무엇인가요"}
        self.assertTrue(score(json.dumps(other), expected, REASONS)["contract_match"])

    def test_action_and_reason_scores_distinguished(self):
        expected = {"type": "no_op", "function": None, "arguments": {}, "reason": "not_done", "question": None}
        actual = {**expected, "reason": "negated"}
        output = score(json.dumps(actual), expected, REASONS)
        self.assertTrue(output["action_match"])
        self.assertFalse(output["contract_match"])

    def test_messages_do_not_receive_gold(self):
        case = {"text": "테스트 발화", "context": {"session_state": "running"},
                "expected": {"gold_marker": "SECRET_GOLD"}, "case_id": "SECRET_ID"}
        messages = build_messages(case["text"], case["context"], PROMPT)
        serialized = json.dumps(messages)
        self.assertNotIn("SECRET_GOLD", serialized)
        self.assertNotIn("SECRET_ID", serialized)
        user = json.loads(messages[1]["content"])
        self.assertEqual(set(user), {"context", "utterance"})
        self.assertEqual(messages[0]["content"], PROMPT)

    def test_no_evaluation_examples_in_prompt(self):
        cases = json.loads((ROOT / "data/evaluation_160.json").read_text(encoding="utf-8"))["cases"]
        for case in cases:
            self.assertNotIn(case["text"], PROMPT)

    def test_token_redaction(self):
        self.assertNotIn("hf_FAKEsecret123", safe_error(ValueError("hf_FAKEsecret123")))


class EvaluationTests(unittest.TestCase):
    def cases(self):
        return [{"case_id": "TEST1", "category": "test", "text": "테스트 입력", "context": {}, "expected": copy.deepcopy(VALID)},
                {"case_id": "TEST2", "category": "test", "text": "다른 테스트 입력", "context": {}, "expected": copy.deepcopy(VALID)}]

    def test_outputs_preserve_raw_and_schema_failure(self):
        class FakeBackend:
            count = 0
            def generate(self, messages):
                self.count += 1
                return {"raw_output": json.dumps(VALID) if self.count == 1 else "not JSON",
                        "text_inference_ms": 1, "hit_max_new_tokens": False}
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            summary = evaluate_cases(self.cases(), PROMPT, REASONS, FakeBackend(), Path(folder), {"actual_pretrained_llama": False, "test_only": True})
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["contract_match_count"], 1)
            self.assertEqual(summary["schema_valid_count"], 1)
            rows = [json.loads(line) for line in (Path(folder) / "details.jsonl").read_text().splitlines()]
            self.assertEqual(rows[1]["raw_output"], "not JSON")
            self.assertFalse(summary["device_actions_executed"])

    def test_runtime_failure_stops_and_marks_partial(self):
        class FailingBackend:
            def generate(self, messages):
                raise RuntimeError("intentional test failure")
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            summary = evaluate_cases(self.cases(), PROMPT, REASONS, FailingBackend(), Path(folder), {"actual_pretrained_llama": False, "test_only": True})
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["evaluated_count"], 1)
            self.assertEqual(summary["requested_count"], 2)
            self.assertEqual(summary["contract_match_count"], 0)

    def test_interrupted_run_keeps_finished_rows(self):
        class InterruptingBackend:
            count = 0
            def generate(self, messages):
                self.count += 1
                if self.count == 2:
                    raise KeyboardInterrupt()
                return {"raw_output": json.dumps(VALID), "text_inference_ms": 1}
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            summary = evaluate_cases(self.cases(), PROMPT, REASONS, InterruptingBackend(), Path(folder), {"test_only": True})
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["evaluated_count"], 1)
            self.assertTrue((Path(folder) / "summary.json").exists())


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    report = {"checked_at": dt.datetime.now(dt.timezone.utc).isoformat(), "test_count": result.testsRun,
              "successful": result.wasSuccessful(), "failures": len(result.failures), "errors": len(result.errors),
              "test_scope": "offline evaluation infrastructure; test doubles only",
              "official_pretrained_llama_evaluated": False}
    path = ROOT / "results/infrastructure_tests.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() else 1)
