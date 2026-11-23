# HandsOn 모바일 명령 제안 서버

앱의 실험 세션 스냅샷과 발화를 받아 규칙 또는 기존 v2로 해석하고 **실행하지 않은 제안**을 반환한다. 전체 작업 서버나 기존 웹 데모의 대체품은 아니다. 프런트엔드는 수정하거나 연결하지 않았다. 모델·학습 데이터·개발150·고정 평가·과거 결과도 변경하지 않는다.

## 실행 순서

프로젝트 최상위 폴더에서 다음을 실행한다.

```bash
bash hands_on_agent_service/run.sh test
```

stub만 사용하는 계약·HTTP 검사다. 실제 모델·학습·평가·마이크·센서를 실행하지 않는다.

감사 보고서가 필요하면 **존재하지 않는 새 결과 경로**를 지정한다.

```bash
bash hands_on_agent_service/run.sh audit --output hands_on_agent_service/artifacts/contract_audit_002
```

실제 v2를 띄울 때는 **본인 Mac에서 실행 중인 기존 8766 모델 서버를 그 터미널의 Ctrl+C로 먼저 종료**한다. 두 모델 프로세스를 동시에 올리면 메모리가 부족할 수 있다. 기존 작업 DB는 이 서버에서 사용하지 않는다.

```bash
bash hands_on_agent_service/run.sh serve
```

기존 `hands_on_app_gateway/backend.py`의 고정 v2 어댑터·prompt 검증과 추론을 재사용한다. 준비에 실패하면 종료하며 모델 없는 모드로 자동 전환하지 않는다. 기본 주소는 `http://127.0.0.1:8767`이다. 이 서버는 브라우저 테스트 UI를 제공하지 않는다.

모델 없이 규칙과 응답 계약만 확인하려면 사용자가 직접 다음 모드를 선택한다.

```bash
bash hands_on_agent_service/run.sh serve --rules-only
```

이 경우 `/health`에 `mode: rules_only`, `actual_llm: false`가 표시된다. 등록되지 않아 모델이 필요한 발화는 수동 복구 안내를 반환한다. 이 모드를 실제 모델 시연으로 설명하지 않는다.

서버를 켜 둔 상태에서 다른 터미널에 다음을 입력하면 합성 앱 스냅샷으로 완료·모호한 요청·재측정·미지원 명령·미실행 요청을 확인할 수 있다. 연결 키는 예제 클라이언트가 새 runtime에서 읽으며 출력하지 않는다.

```bash
bash hands_on_agent_service/run.sh demo
```

화면이나 작업 상태는 바뀌지 않고 제안 결과만 출력한다. 예제 스냅샷은 브리지용 합성 자료이며 실제 앱 세션의 승인·장치 점검을 증명하지 않는다. 이 다섯 예제는 등록 규칙 경로이므로 모델 정확도 평가가 아니다. 실제 v2 서버에서 등록 규칙 밖의 발화를 확인하려면 다음처럼 별도 문장을 보낼 수 있다. 결과가 잘못되더라도 동작은 실행하지 않는다.

```bash
bash hands_on_agent_service/run.sh demo --text '현재 회차를 마쳤습니다'
```

별도 터미널에서 이 서비스의 연결 키를 확인한다.

```bash
bash hands_on_agent_service/run.sh token
```

키는 새 `hands_on_agent_service/runtime/app_token.txt`에 권한 `0600`으로 저장한다. 서버 시작 로그에는 키를 출력하지 않는다. Hugging Face 토큰이나 기존 8766 키를 사용하지 않으며 키 파일·터미널 출력을 발표 화면이나 저장소에 공개하지 않는다. 실행 폴더는 이 새 서비스 폴더 하위로만 지정할 수 있다.

## HTTP 계약

| 메서드·경로 | 역할 |
| --- | --- |
| GET `/health` | 모델 유무와 제안 전용 상태 확인. 인증 불필요 |
| POST `/v1/agent/interpret` | 발화 해석·정보·재질문·실행 제안. Bearer 연결 키 필요 |
| OPTIONS `/v1/agent/interpret` | 허용한 웹 개발 출처의 사전 요청 |

POST는 `Authorization: Bearer <이 서비스 연결 키>`와 `Content-Type: application/json`을 사용한다. 본문 필드는 정확히 `requestId`, `expectedRevision`, `utterance`, `session`이다. 세션은 모바일 researcher-workflow의 절차·현재 커서·측정 시도·확인 및 복구 이력을 담은 스냅샷이다. 브리지의 [계약 감사](docs/CONTRACT_AUDIT.md)와 `test_bridge.py`의 합성 세션을 참고한다. 토큰을 URL이나 본문에 넣지 않는다.

응답의 `workflowCommand`는 앱 실행 계층에 전달할 **제안**이며 다음 표시를 유지한다.

```json
{
  "executionPerformed": false,
  "contextAuthority": "client_snapshot_unverified",
  "requiresWorkflowValidation": true
}
```

이 서버는 앱이 전달한 스냅샷을 독립적으로 인증하거나 실제 최신 상태와 대조하지 못한다. `expectedRevision`과 전달된 `session.revision`의 일치 검사만 한다. 앱의 실제 상태 소유자가 절차 버전·커서·현재 시도·근거·상태를 다시 검증하고 필요한 사용자 확인을 받은 뒤 처리해야 한다. `/confirm`, 실제 센서 변경, 장치 제어, 작업 완료 실행 엔드포인트는 제공하지 않는다.

`requestId`와 본문 fingerprint를 최근 256건까지 메모리에 보존한다. 같은 ID·같은 본문은 저장한 제안을 재사용하고, 같은 ID·다른 본문은 409로 거부한다. 처리 중인 중복·다른 해석 요청에는 503을 반환해 중복 추론을 막는다. 재시작 또는 캐시 퇴거 뒤에는 영구 중복 방지를 제공하지 않으며 실제 workflow의 요청·상태 검증을 대신하지 않는다.

## 모바일 연결 경계

현재 확인한 프런트엔드 `main`은 `c8db8b7`이고 S08 Mock 복구는 별도 작업 이력 `101ea9d` 기준이다. 상세한 [계약 차이와 보존 기준](docs/CONTRACT_AUDIT.md)을 먼저 확인한다.

- 기존 학습의 pause·resume·end·undo_complete·previous를 현재 모바일 계약의 다른 동작으로 임의 변환하지 않는다.
- 안내 반복과 같은 조건 재측정은 다르다. 재측정 규칙은 새 모바일 제안으로 표시하며 v2가 학습한 함수처럼 예측값을 꾸미지 않는다.
- 센서 조회는 전달된 스냅샷의 마지막 값에 대한 안내다. 실제 센서를 새로 읽은 값으로 표시하지 않는다.
- missing_history는 참조할 이전 발화가 없다는 의미로 안내한다. help는 현재 절차가 가진 항목만 사용하고 없는 방법을 만들어 답하지 않는다.
- 현재 서버는 로컬 제안만 반환한다. 모바일의 실제 Repository·작업 실행, 음성, Orange Pi·센서 통신, 완전 오프라인 음성 파이프라인을 연결한 상태가 아니다.

## 접근 범위

서버는 `127.0.0.1`에만 바인딩한다. Host는 localhost·127.0.0.1·Android 에뮬레이터의 10.0.2.2를 허용하며 다른 외부 호스트를 거부한다. CORS는 `http://localhost:8081`, `http://127.0.0.1:8081`과 같은 포트의 서비스 Origin만 허용한다. 실물 휴대전화 LAN 연결·계정 권한·운영 배포 설정은 제공하지 않는다.

중복 JSON 키·NaN/Infinity·부적절한 헤더·256KiB를 넘는 본문은 거부한다. 서버는 요청 본문·헤더·토큰·개별 모델 출력을 로그에 남기지 않는다. HTTP 검사는 stub만으로 수행하며 실제 v2 품질·모바일 통합·장치 성능 검증 결과와 구분한다.
