"""Loopback-only development API. Not a public/production server."""
import argparse
import fcntl
import hmac
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from backend import ManualOnly, V2
from engine import APIError, Engine

HERE = Path(__file__).resolve().parent


def token_for(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'app_token.txt'
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return path.read_text().strip()
    value = secrets.token_urlsafe(32)
    with os.fdopen(fd, 'w') as f: f.write(value)
    return value


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result: raise ValueError('duplicate JSON key')
        result[k] = v
    return result


def make_server(engine, token, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Do not log credentials, request bodies, or query strings.
            pass

        def send(self, status, value, content_type='application/json; charset=utf-8'):
            data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            try: self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError): pass

        def check(self, auth=True):
            port = self.server.server_port
            hosts = {f'{host}:{port}' for host in ('127.0.0.1', 'localhost', '10.0.2.2')}
            if self.headers.get('Host') not in hosts:
                raise APIError(403, 'HOST_DENIED', '로컬 연결만 허용합니다.')
            origin = self.headers.get('Origin')
            if origin and origin not in {'http://' + h for h in hosts}:
                raise APIError(403, 'ORIGIN_DENIED', '다른 웹사이트의 요청은 허용하지 않습니다.')
            if auth and not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + token):
                raise APIError(401, 'UNAUTHORIZED', '이 앱의 연결 키를 입력하세요. Hugging Face 토큰이 아닙니다.')

        def dispatch(self, post=False):
            try:
                self.connection.settimeout(30)
                self.check(auth=self.path.startswith('/v1/'))
                if not post:
                    if self.path == '/health': return self.send(200, {'ready': True, 'hardware_connected': False})
                    if self.path == '/v1/state': return self.send(200, engine.view())
                    if self.path == '/v1/events': return self.send(200, {'events': engine.events()})
                    static = {'/': ('index.html', 'text/html; charset=utf-8'),
                              '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                              '/voice.js': ('voice.js', 'text/javascript; charset=utf-8'),
                              '/style.css': ('style.css', 'text/css; charset=utf-8')}
                    if self.path in static:
                        name, kind = static[self.path]
                        return self.send(200, (HERE / 'ui' / name).read_bytes(), kind)
                else:
                    routes = {'/v1/interpret': 'interpret', '/v1/manual': 'manual',
                              '/v1/confirm': 'confirm', '/v1/demo/sensors': 'sensors'}
                    if self.path in routes:
                        if self.headers.get('Content-Type', '').split(';')[0].strip() != 'application/json':
                            raise APIError(415, 'JSON_REQUIRED', 'application/json 요청이 필요합니다.')
                        if self.headers.get('Transfer-Encoding'):
                            raise APIError(400, 'INVALID_ENCODING', '고정 Content-Length를 사용하세요.')
                        try: length = int(self.headers.get('Content-Length', '0'))
                        except ValueError: length = 0
                        if not 0 < length <= 16384: raise APIError(413, 'BODY_SIZE', '요청 크기가 잘못되었습니다.')
                        try:
                            body = json.loads(self.rfile.read(length), object_pairs_hook=unique,
                                parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
                        except (ValueError, UnicodeError): raise APIError(400, 'BAD_JSON', '올바른 JSON 요청이 필요합니다.')
                        return self.send(200, engine.handle(routes[self.path], body))
                raise APIError(404, 'NOT_FOUND', '없는 경로입니다.')
            except APIError as exc:
                self.send(exc.status, {'error': exc.code, 'message': exc.message})
            except Exception:
                self.send(500, {'error': 'INTERNAL_ERROR', 'message': '요청 결과를 확인할 수 없습니다. 상태를 새로 조회하세요. 자동 재전송하지 마세요.'})

        def do_GET(self): self.dispatch()
        def do_POST(self): self.dispatch(True)

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manual-only', action='store_true', help='명시적으로 AI를 끄고 수동 흐름만 시험')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--runtime', type=Path, default=HERE / 'runtime')
    args = parser.parse_args()
    if not args.runtime.resolve().is_relative_to(HERE):
        parser.error('runtime은 새 hands_on_app_gateway 폴더 안에만 만들 수 있습니다.')
    token = token_for(args.runtime)
    process_lock = (args.runtime / '.server.lock').open('a')
    try: fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: parser.error('같은 runtime을 사용하는 서버가 이미 실행 중입니다. 기존 서버를 먼저 종료하세요.')
    backend = ManualOnly() if args.manual_only else V2()
    engine = Engine(args.runtime / 'gateway.sqlite3', backend)
    server = make_server(engine, token, args.port)
    print(f'HandsOn {backend.metadata()["mode"]} ready: http://127.0.0.1:{args.port}/', flush=True)
    print('별도 터미널: bash hands_on_app_gateway/run.sh token', flush=True)
    print('가짜 센서 / 브라우저 STT·TTS(선택) / 실제 장치 제어 없음. 종료: Ctrl+C', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        server.server_close()
        # Daemon request threads may still finish inference; do not close their SQLite handle here.


if __name__ == '__main__': main()
