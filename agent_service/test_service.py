"""stub HTTP 검사. 실제 모델·학습·평가·음성·장치는 실행하지 않는다."""
import copy
import http.client
import json
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest import mock

try:
    from .service import BODY_LIMIT, make_server, runtime_path, HERE, ROOT
    from . import service
    from .test_bridge import Stub, command, request
except ImportError:
    from service import BODY_LIMIT, make_server, runtime_path, HERE, ROOT
    import service
    from test_bridge import Stub, command, request


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.token = "local-test-connection-key"
        self.backend = Stub(command("complete"))
        self.backend.metadata = lambda: {"mode": "v2", "actual_llm": True, "private_path": "/secret/model"}
        self.server = make_server(self.backend, self.token, port=0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def http(self, method="POST", path="/v1/agent/interpret", body=None, headers=None, auth=True):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        request_headers = {"Content-Type": "application/json"}
        if auth:
            request_headers["Authorization"] = "Bearer " + self.token
        request_headers.update(headers or {})
        if body is None:
            body = request("현재 회차 측정은 마무리됐으니 넘어가 줘")
        raw = json.dumps(body, ensure_ascii=False).encode() if isinstance(body, (dict, list)) else body
        connection.request(method, path, raw, request_headers)
        response = connection.getresponse()
        data = response.read()
        result = json.loads(data) if data else None
        result_headers = dict(response.getheaders())
        status = response.status
        connection.close()
        return status, result, result_headers

    def test_binds_loopback_and_health_has_no_secret_or_execution(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        status, body, _ = self.http("GET", "/health", auth=False)
        self.assertEqual(status, 200)
        self.assertTrue(body["proposalOnly"])
        self.assertTrue(body["actual_llm"])
        self.assertFalse(body["executionPerformed"])
        self.assertEqual(body["contextAuthority"], "client_snapshot_unverified")
        self.assertNotIn(self.token, json.dumps(body))
        self.assertNotIn("/secret", json.dumps(body))
        self.assertEqual(self.backend.calls, [])

    def test_rules_only_is_explicit_and_never_claims_actual_model(self):
        self.server.backend = None
        status, body, _ = self.http("GET", "/health", auth=False)
        self.assertEqual(status, 200)
        self.assertEqual(body["mode"], "rules_only")
        self.assertFalse(body["actual_llm"])
        status, body, _ = self.http(body=request("반복 안내"))
        self.assertEqual(status, 200)
        self.assertEqual(body["interpretation"]["source"], "rule")
        body_request = request("현재 회차 측정은 마무리됐으니 넘어가 줘"); body_request["requestId"] = "model-unavailable"
        status, body, _ = self.http(body=body_request)
        self.assertEqual(body["kind"], "recovery_required")
        self.assertFalse(body["executionPerformed"])

    def test_post_requires_bearer_token(self):
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic anything"}, {"Authorization": "Bearer é"}):
            status, body, _ = self.http(headers=headers, auth=False)
            self.assertEqual(status, 401)
            self.assertEqual(body["error"]["code"], "UNAUTHORIZED")
        self.assertEqual(self.backend.calls, [])

    def test_allowed_web_and_service_origins_receive_specific_cors(self):
        for origin in ("http://localhost:8081", "http://127.0.0.1:8081", f"http://127.0.0.1:{self.port}"):
            status, body, headers = self.http(headers={"Origin": origin})
            self.assertEqual(status, 200)
            self.assertEqual(headers["Access-Control-Allow-Origin"], origin)
            self.assertNotEqual(headers["Access-Control-Allow-Origin"], "*")

    def test_foreign_origin_and_host_are_rejected_before_model(self):
        for headers in ({"Origin": "https://foreign.example"}, {"Origin": "null"},
                        {"Host": "foreign.example"}, {"Host": f"127.0.0.1:{self.port+1}"}):
            status, body, result_headers = self.http(headers=headers)
            self.assertEqual(status, 403)
            self.assertNotIn("Access-Control-Allow-Origin", result_headers)
        self.assertEqual(self.backend.calls, [])

    def test_emulator_host_is_allowed_but_server_remains_loopback(self):
        status, _, _ = self.http(headers={"Host": f"10.0.2.2:{self.port}"})
        self.assertEqual(status, 200)
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_preflight_allows_only_known_origin_method_and_headers(self):
        headers = {"Origin": "http://localhost:8081", "Access-Control-Request-Method": "POST",
                   "Access-Control-Request-Headers": "authorization, content-type"}
        status, _, result_headers = self.http("OPTIONS", headers=headers, auth=False)
        self.assertEqual(status, 200)
        self.assertIn("Authorization", result_headers["Access-Control-Allow-Headers"])
        for change in ({"Access-Control-Request-Method": "DELETE"}, {"Access-Control-Request-Headers": "X-Unapproved"}):
            status, _, _ = self.http("OPTIONS", headers={**headers, **change}, auth=False)
            self.assertEqual(status, 403)
        self.assertEqual(self.backend.calls, [])

    def test_duplicate_json_keys_nan_and_bad_utf8_are_rejected(self):
        for raw in (b'{"requestId":"a","requestId":"b"}', b'{"value":NaN}', b'{"value":Infinity}',
                    b'{"value":-Infinity}', b'{"value":"\xff"}', b'[]', b'not-json'):
            status, body, _ = self.http(body=raw)
            self.assertEqual(status, 400)
            self.assertFalse(body["executionPerformed"])
        self.assertEqual(self.backend.calls, [])

    def test_content_type_and_body_size_are_checked(self):
        status, _, _ = self.http(headers={"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        status, _, _ = self.http(body=b"x"*(BODY_LIMIT+1))
        self.assertEqual(status, 413)
        self.assertEqual(self.backend.calls, [])

    def test_duplicate_content_length_and_transfer_encoding_are_rejected(self):
        for header_pairs in (
            [("Content-Length", "2"), ("Content-Length", "2")],
            [("Transfer-Encoding", "chunked"), ("Content-Length", "2")],
            [("Content-Length", "-1")],
        ):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            conn.putrequest("POST", "/v1/agent/interpret")
            conn.putheader("Authorization", "Bearer " + self.token)
            conn.putheader("Content-Type", "application/json")
            for key, value in header_pairs:
                conn.putheader(key, value)
            conn.endheaders(b"{}")
            response = conn.getresponse(); response.read()
            self.assertEqual(response.status, 400)
            conn.close()
        self.assertEqual(self.backend.calls, [])

    def test_snapshot_revision_conflict_has_no_model_call(self):
        body = request("현재 회차 측정은 마무리됐으니 넘어가 줘"); body["expectedRevision"] += 1
        status, result, _ = self.http(body=body)
        self.assertEqual(status, 409)
        self.assertEqual(result["error"]["code"], "REVISION_CONFLICT")
        self.assertEqual(self.backend.calls, [])

    def test_request_returns_proposal_without_mutating_or_executing_session(self):
        body = request("현재 회차 측정은 마무리됐으니 넘어가 줘"); original = copy.deepcopy(body)
        status, result, _ = self.http(body=body)
        self.assertEqual(status, 200)
        self.assertEqual(body, original)
        self.assertEqual(result["kind"], "proposal")
        self.assertEqual(result["workflowCommand"]["type"], "completeExecutionStep")
        self.assertFalse(result["executionPerformed"])
        self.assertTrue(result["requiresWorkflowValidation"])
        self.assertTrue(result["requiresUserConfirmation"])

    def test_same_request_replays_without_second_inference(self):
        first_status, first, _ = self.http()
        second_status, second, _ = self.http()
        self.assertEqual((first_status, second_status), (200, 200))
        self.assertFalse(first["replayed"])
        self.assertTrue(second["replayed"])
        self.assertEqual(len(self.backend.calls), 1)
        self.assertEqual(first["workflowCommand"], second["workflowCommand"])

    def test_same_id_different_content_conflicts(self):
        self.http()
        modified = request("다른 발화")
        status, result, _ = self.http(body=modified)
        self.assertEqual(status, 409)
        self.assertEqual(result["error"]["code"], "REQUEST_ID_CONFLICT")
        self.assertEqual(len(self.backend.calls), 1)

    def test_cache_is_bounded(self):
        self.server.request_cache_limit = 2
        for number in range(3):
            body = request("현재 회차 측정은 마무리됐으니 넘어가 줘"); body["requestId"] = f"bounded-{number}"
            self.assertEqual(self.http(body=body)[0], 200)
        self.assertEqual(len(self.server.request_cache), 2)
        self.assertNotIn("bounded-0", self.server.request_cache)

    def test_inflight_request_is_not_inferred_twice(self):
        started, release = threading.Event(), threading.Event()
        original = self.backend.interpret
        def delayed(text, context):
            started.set()
            if not release.wait(4):
                raise RuntimeError("stub wait timeout")
            return original(text, context)
        self.backend.interpret = delayed
        results = []
        worker = threading.Thread(target=lambda: results.append(self.http()))
        worker.start()
        self.assertTrue(started.wait(3))
        try:
            status, result, _ = self.http()
            self.assertEqual(status, 503)
            self.assertEqual(result["error"]["code"], "AGENT_BUSY")
            changed = request("다른 발화")
            self.assertEqual(self.http(body=changed)[0], 409)
        finally:
            release.set()
            worker.join(timeout=4)
        self.assertEqual(results[0][0], 200)
        self.assertEqual(len(self.backend.calls), 1)

    def test_execution_routes_do_not_exist(self):
        for path in ("/v1/confirm", "/v1/manual", "/v1/demo/sensors", "/v1/execute"):
            status, result, _ = self.http(path=path)
            self.assertEqual(status, 404)
            self.assertFalse(result["executionPerformed"])
        self.assertEqual(self.backend.calls, [])

    def test_model_failure_returns_recovery_without_internal_error(self):
        self.backend.failure = True
        status, result, _ = self.http()
        self.assertEqual(status, 200)
        self.assertEqual(result["kind"], "recovery_required")
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("traceback", json.dumps(result))
        self.assertFalse(result["executionPerformed"])

    def test_runtime_is_under_new_service_and_cannot_overlap_legacy(self):
        for path in (HERE, ROOT / "hands_on_app_gateway/runtime", ROOT / "hands_on_llama_baseline", HERE / "../runtime"):
            with self.assertRaises(ValueError):
                runtime_path(path)
        self.assertEqual(runtime_path(HERE / "runtime"), HERE / "runtime")


class RuntimeTests(unittest.TestCase):
    def test_new_token_is_private_reused_and_has_no_external_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            here = root / "new_service"
            with mock.patch.object(service, "ROOT", root), mock.patch.object(service, "HERE", here):
                runtime = here / "runtime"
                token = service.app_token(runtime)
                path = runtime / "app_token.txt"
                self.assertTrue(token)
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(runtime.stat().st_mode), 0o700)
                self.assertEqual(service.app_token(runtime), token)
                with self.assertRaises(ValueError):
                    service.app_token(root / "legacy/runtime")


if __name__ == "__main__":
    unittest.main()
