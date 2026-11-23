"""Send synthetic frontend snapshots to the local proposal-only API."""
import argparse
import json
from pathlib import Path
import urllib.error
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent


def send(port, token, session, text):
    body = {'requestId': 'demo-' + uuid.uuid4().hex, 'expectedRevision': session['revision'],
            'utterance': text, 'session': session}
    request = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/agent/interpret',
        data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token},
        method='POST',
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        result = json.loads(exc.read())
        raise RuntimeError(result.get('error', {}).get('message', 'API 요청을 확인해 주세요.')) from None
    if result.get('executionPerformed') is not False:
        raise RuntimeError('실행하지 않는 제안 API인지 확인할 수 없습니다.')
    print('\n입력:', text)
    print('처리 경로:', result.get('interpretation', {}).get('source'))
    print('결과:', result.get('kind'))
    print('안내:', result.get('message'))
    print('제안:', json.dumps(result.get('workflowCommand'), ensure_ascii=False))
    if result.get('choices'):
        print('선택지:', ' / '.join(c['label'] for c in result['choices']))
    print('실행 여부: 실행하지 않음 / 워크플로 서버의 최신 상태 검증 필요')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--token-file', type=Path, default=HERE / 'runtime/app_token.txt')
    parser.add_argument('--snapshot', type=Path, default=HERE / 'examples/session_running.json')
    parser.add_argument('--text', help='생략하면 등록 규칙 예시 5개를 보냅니다.')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('로컬 포트 번호를 확인해 주세요.')
    try:
        token = args.token_file.read_text().strip()
        session = json.loads(args.snapshot.read_text())
        print('합성 앱 스냅샷을 사용합니다. 실제 앱·센서·작업 상태는 바뀌지 않습니다.')
        for text in ([args.text] if args.text else [
                '현재 단계 완료했어', '다시 해줘', '다시 측정해', '일시정지해', '아무것도 하지마']):
            send(args.port, token, session, text)
    except FileNotFoundError:
        parser.exit(1, '먼저 새 서비스 서버를 실행하고 연결 키·예제 스냅샷 경로를 확인해 주세요.\n')
    except (urllib.error.URLError, TimeoutError):
        parser.exit(1, '로컬 서버 연결이 되지 않았습니다. 서버 실행과 포트를 확인해 주세요.\n')
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, str(exc) + '\n')


if __name__ == '__main__':
    main()
