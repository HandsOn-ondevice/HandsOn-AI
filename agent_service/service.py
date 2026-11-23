#!/usr/bin/env python3
"""모바일 세션 스냅샷을 받아 해석·제안만 반환하는 로컬 HTTP 서버."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import secrets
import stat
import sys
import threading
from urllib.parse import urlsplit

try:
    from . import draft_rules
    from .bridge import BridgeError, interpret_request
except ImportError:
    import draft_rules
    from bridge import BridgeError, interpret_request


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BODY_LIMIT = 256 * 1024
CACHE_LIMIT = 256
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "10.0.2.2"}
WEB_ORIGINS = {"http://localhost:8081", "http://127.0.0.1:8081"}


class RequestError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("중복 JSON 키")
        value[key] = item
    return value


def _reject_constant(_value):
    raise ValueError("비표준 JSON 숫자")


def _decode(raw: bytes):
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=_reject_constant)
        # 이 정규 표현은 fingerprint에만 쓴다. 원문이나 fingerprint를 로그에 남기지 않는다.
        canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                               allow_nan=False).encode("utf-8")
        return value, hashlib.sha256(canonical).hexdigest()
    except (UnicodeError, ValueError, RecursionError):
        raise RequestError(400, "INVALID_JSON", "UTF-8의 올바른 JSON 객체를 보내 주세요. 중복 키와 NaN은 허용하지 않습니다.") from None


class AgentServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, backend, token: str, port: int):
        if not isinstance(token, str) or not token.strip() or token != token.strip():
            raise ValueError("앱 연결 키가 올바르지 않습니다.")
        self.backend = backend
        self.app_token = token
        self.cache_lock = threading.Lock()
        self.request_cache = OrderedDict()
        self.request_cache_limit = CACHE_LIMIT
        self.active_request = None
        super().__init__(("127.0.0.1", port), AgentHandler)
        service_port = self.server_address[1]
        self.allowed_origins = WEB_ORIGINS | {f"http://{host}:{service_port}" for host in ALLOWED_HOSTS}

    def interpret_once(self, body, fingerprint: str):
        if not isinstance(body, dict) or not isinstance(body.get("requestId"), str):
            raise RequestError(400, "INVALID_REQUEST", "문자열 requestId를 포함한 요청 객체가 필요합니다.")
        request_id = body["requestId"]
        with self.cache_lock:
            cached = self.request_cache.get(request_id)
            if cached:
                if cached[0] != fingerprint:
                    raise RequestError(409, "REQUEST_ID_CONFLICT", "같은 요청 ID로 다른 내용을 보낼 수 없습니다. 새 요청 ID를 사용해 주세요.")
                self.request_cache.move_to_end(request_id)
                return cached[1], True
            if self.active_request is not None:
                if self.active_request[0] == request_id and self.active_request[1] != fingerprint:
                    raise RequestError(409, "REQUEST_ID_CONFLICT", "처리 중인 요청 ID와 내용이 다릅니다. 새 요청 ID를 사용해 주세요.")
                raise RequestError(503, "AGENT_BUSY", "다른 해석 요청을 처리하고 있습니다. 잠시 뒤 같은 요청을 다시 확인해 주세요.")
            self.active_request = (request_id, fingerprint)
        try:
            result = interpret_request(body, self.backend)
            with self.cache_lock:
                self.request_cache[request_id] = (fingerprint, result)
                self.request_cache.move_to_end(request_id)
                while len(self.request_cache) > self.request_cache_limit:
                    self.request_cache.popitem(last=False)
            return result, False
        finally:
            with self.cache_lock:
                self.active_request = None


class AgentHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HandsOnAgent"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, _format, *_args):
        # 경로·요청 본문·헤더·토큰·모델 원문은 로그에 남기지 않는다.
        pass

    def _single(self, name: str, required=False):
        values = self.headers.get_all(name, [])
        if len(values) > 1 or (required and len(values) != 1):
            raise RequestError(400, "INVALID_HEADERS", "필수 HTTP 헤더가 없거나 중복되었습니다.")
        return values[0] if values else None

    def _boundary(self):
        host = self._single("Host", required=True)
        try:
            parsed = urlsplit("http://" + host)
            port = parsed.port
            host_ok = (parsed.hostname in ALLOWED_HOSTS and parsed.username is None and parsed.password is None
                       and not parsed.path and not parsed.query and not parsed.fragment
                       and port in {None, self.server.server_address[1]})
        except (ValueError, TypeError):
            host_ok = False
        if not host_ok:
            raise RequestError(403, "HOST_REJECTED", "허용된 로컬 호스트에서만 접근할 수 있습니다.")
        origin = self._single("Origin")
        if origin is not None and origin not in self.server.allowed_origins:
            raise RequestError(403, "ORIGIN_REJECTED", "허용되지 않은 웹 출처입니다.")
        return origin

    def _auth(self):
        authorization = self._single("Authorization")
        expected = "Bearer " + self.server.app_token
        if not isinstance(authorization, str) or not secrets.compare_digest(authorization.encode("utf-8"), expected.encode("utf-8")):
            raise RequestError(401, "UNAUTHORIZED", "앱 연결 키를 확인해 주세요.")

    def _send_json(self, status: int, body: dict, headers=None, head=False):
        payload = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        origin = self.headers.get("Origin") if hasattr(self, "headers") else None
        if origin in self.server.allowed_origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.close_connection = True
        if not head:
            self.wfile.write(payload)

    def _error(self, exc, head=False):
        self._send_json(exc.status, {"error": {"code": exc.code, "message": exc.message},
                                    "executionPerformed": False}, head=head)

    def send_error(self, code, message=None, explain=None):
        # 기본 HTML 오류와 내부 진단 문자열을 노출하지 않는다.
        self._send_json(code, {"error": {"code": "HTTP_ERROR", "message": "HTTP 요청을 처리할 수 없습니다."},
                               "executionPerformed": False}, head=getattr(self, "command", "") == "HEAD")

    def do_GET(self):
        try:
            self._boundary()
            if self.path != "/health":
                raise RequestError(404, "NOT_FOUND", "제공하지 않는 경로입니다.")
            metadata = self.server.backend.metadata() if self.server.backend is not None else {}
            self._send_json(200, {"status": "ok", "service": "hands_on_agent_service", "proposalOnly": True,
                                  "actual_llm": metadata.get("actual_llm") is True,
                                  "mode": metadata.get("mode", "v2") if self.server.backend is not None else "rules_only",
                                  "executionPerformed": False, "contextAuthority": "client_snapshot_unverified",
                                  "requiresWorkflowValidation": True})
        except RequestError as exc:
            self._error(exc)
        except Exception:
            self._error(RequestError(500, "INTERNAL_ERROR", "서비스 상태를 확인할 수 없습니다."))

    def do_OPTIONS(self):
        try:
            origin = self._boundary()
            if self.path != "/v1/agent/interpret":
                raise RequestError(404, "NOT_FOUND", "제공하지 않는 경로입니다.")
            method = self._single("Access-Control-Request-Method", required=True)
            requested = self._single("Access-Control-Request-Headers") or ""
            header_names = {part.strip().lower() for part in requested.split(",") if part.strip()}
            if origin is None or method != "POST" or not header_names.issubset({"authorization", "content-type"}):
                raise RequestError(403, "PREFLIGHT_REJECTED", "허용된 해석 요청의 웹 사전 확인만 지원합니다.")
            self._send_json(200, {"allowed": True}, {"Access-Control-Allow-Methods": "POST, OPTIONS",
                            "Access-Control-Allow-Headers": "Authorization, Content-Type"})
        except RequestError as exc:
            self._error(exc)

    def do_POST(self):
        try:
            self._boundary()
            if self.path not in {"/v1/agent/interpret", "/v1/agent/draft"}:
                raise RequestError(404, "NOT_FOUND", "이 서버는 명령 해석 제안과 절차 초안 구조만 제공합니다. 실행 경로는 없습니다.")
            self._auth()
            if self._single("Transfer-Encoding") is not None:
                raise RequestError(400, "INVALID_TRANSFER", "Content-Length를 지정한 JSON 요청만 지원합니다.")
            length_header = self._single("Content-Length")
            if length_header is None:
                raise RequestError(411, "LENGTH_REQUIRED", "요청 본문의 Content-Length가 필요합니다.")
            if len(length_header) > 9 or not length_header.isascii() or not length_header.isdigit():
                raise RequestError(400, "INVALID_LENGTH", "요청 본문 길이가 올바르지 않습니다.")
            length = int(length_header)
            if length > BODY_LIMIT:
                raise RequestError(413, "BODY_TOO_LARGE", "요청 본문은 256KiB 이하여야 합니다.")
            content_type = self._single("Content-Type", required=True).split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                raise RequestError(415, "JSON_REQUIRED", "application/json 형식으로 보내 주세요.")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise RequestError(400, "INCOMPLETE_BODY", "요청 본문이 완전히 수신되지 않았습니다.")
            body, fingerprint = _decode(raw)
            if self.path == "/v1/agent/draft":
                # Rule-based structure of an expert transcript; no model call, nothing is saved.
                text = body.get("text") if isinstance(body, dict) else None
                if not isinstance(body, dict) or set(body) != {"text"} or not isinstance(text, str) \
                        or not text.strip() or len(text) > 10000:
                    raise RequestError(400, "INVALID_REQUEST", '{"text": "확정 전사문(1~10000자)"}만 보내 주세요.')
                self._send_json(200, {**draft_rules.build_draft(text), "executionPerformed": False})
                return
            result, replayed = self.server.interpret_once(body, fingerprint)
            self._send_json(200, {**result, "replayed": replayed})
        except (RequestError, BridgeError) as exc:
            self._error(exc)
        except (TimeoutError, ConnectionError, OSError):
            self.close_connection = True
        except Exception:
            self._error(RequestError(500, "INTERNAL_ERROR", "요청을 처리하지 못했습니다. 상태를 확인하고 다시 요청해 주세요."))

    def _method_not_allowed(self, head=False):
        try:
            self._boundary()
            raise RequestError(405, "METHOD_NOT_ALLOWED", "이 HTTP 메서드는 제공하지 않습니다.")
        except RequestError as exc:
            self._error(exc, head=head)

    def do_HEAD(self):
        self._method_not_allowed(head=True)

    do_PUT = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_DELETE = _method_not_allowed


def make_server(backend, token: str, port: int = 8767) -> ThreadingHTTPServer:
    """포트 0으로 stub 테스트 가능. 항상 127.0.0.1에만 바인딩한다."""
    return AgentServer(backend, token, port)


def runtime_path(value: Path | str) -> Path:
    path = Path(value).expanduser().resolve()
    if path == HERE or not path.is_relative_to(HERE):
        raise ValueError("실행 데이터는 새 서비스 폴더 하위에만 저장할 수 있습니다.")
    # HERE 밖의 legacy 데이터·모델·게이트웨이 경로와 겹칠 수 없게 제한한다.
    for legacy in (ROOT / "hands_on_app_gateway", ROOT / "hands_on_llama_baseline", ROOT / "hands_on_voice_ai"):
        if path.is_relative_to(legacy.resolve()) or legacy.resolve().is_relative_to(path):
            raise ValueError("기존 프로젝트 데이터와 실행 경로를 공유할 수 없습니다.")
    return path


def app_token(runtime: Path) -> str:
    runtime = runtime_path(runtime)
    runtime.mkdir(parents=True, mode=0o700, exist_ok=True)
    runtime.chmod(0o700)
    path = runtime / "app_token.txt"
    if path.is_symlink():
        raise ValueError("연결 키는 일반 파일이어야 합니다.")
    if not path.exists():
        value = secrets.token_urlsafe(32)
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(value + "\n")
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("연결 키는 일반 파일이어야 합니다.")
    path.chmod(0o600)
    value = path.read_text(encoding="utf-8").strip()
    if not value or len(value) > 200 or any(character.isspace() for character in value):
        raise ValueError("앱 연결 키 파일이 올바르지 않습니다.")
    return value


def load_v2():
    """기존 고정 v2만 재사용한다. 실패 시 가짜 모델로 전환하지 않는다."""
    path = ROOT / "hands_on_app_gateway/backend.py"
    spec = importlib.util.spec_from_file_location("hands_on_agent_existing_v2_backend", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("기존 v2 추론 환경을 불러올 수 없습니다.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.V2()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="로컬 명령 제안 서버 실행")
    serve.add_argument("--port", type=int, default=8767, help="로컬 포트, 기본 8767")
    serve.add_argument("--rules-only", action="store_true", help="모델 없이 규칙 제안만 시험")
    serve.add_argument("--board-llm", metavar="URL", help="보드 llama-server 주소(예: http://127.0.0.1:8770). 지정하면 v2 대신 보드 LLM 사용")
    serve.add_argument("--prompt", type=Path, default=ROOT / "hands_on_llama_baseline/lora_data/system_prompt.txt", help="--board-llm용 시스템 프롬프트")
    serve.add_argument("--runtime-dir", type=Path, default=HERE / "runtime", help="새 서비스 내부 실행 폴더")
    token_command = commands.add_parser("token", help="이 서비스 전용 연결 키 확인")
    token_command.add_argument("--runtime-dir", type=Path, default=HERE / "runtime")
    args = parser.parse_args(argv)
    try:
        token = app_token(args.runtime_dir)
        if args.command == "token":
            print(token)
            return 0
        backend = None
        if args.rules_only and args.board_llm:
            parser.error("--rules-only와 --board-llm은 함께 쓸 수 없습니다.")
        if args.board_llm:
            try:
                from .board_llm import BoardLlama
            except ImportError:
                from board_llm import BoardLlama
            backend = BoardLlama(args.board_llm, args.prompt)
        elif not args.rules_only:
            print("기존 v2 모델을 불러오고 있습니다. 다른 모델 서버를 먼저 종료해 주세요.")
            # 모델 라이브러리의 내부 경로·예외·진행 출력을 사용자 로그에 복사하지 않는다.
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                backend = load_v2()
        server = make_server(backend, token, args.port)
    except Exception:
        print("서버를 준비하지 못했습니다. 포트와 실행 경로, 기존 v2 설치·모델 파일을 확인해 주세요. 모델 없는 시험은 --rules-only로 직접 선택할 수 있습니다.", file=sys.stderr)
        return 2
    mode = ("규칙 전용 · 실제 모델 없음" if args.rules_only else
            "보드 LLM(llama.cpp) · 실행 없는 제안 전용" if args.board_llm else "실제 v2 · 실행 없는 제안 전용")
    print(f"명령 제안 서버 준비: http://127.0.0.1:{server.server_address[1]} ({mode})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n명령 제안 서버를 종료합니다.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
