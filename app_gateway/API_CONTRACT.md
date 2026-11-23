# HandsOn v2 앱 API · 로컬 개발용

## 2026-10-29: 규칙 보조와 처리 경로 (응답 필드 추가)

`/v1/interpret` 요청 형식은 그대로입니다. 등록된 단일 명령과 문장 전체가 일치하면 v2를 호출하지 않고 규칙으로 해석합니다. 공백과 끝의 마침표/느낌표만 정규화하며 부정·인용·질문·복합 요청은 긍정 명령의 부분 일치로 처리하지 않습니다. ‘취소’만 입력하면 규칙으로 재질문합니다. 나머지는 기존 v2와 간결한 프롬프트로 해석합니다. manual-only 모드는 텍스트 규칙 처리도 활성화하지 않습니다.

모든 새 POST 응답에 `interpretation`을 추가합니다:

```json
{"source":"rule","model_called":false,"rule_id":"explicit-commands-v1/start"}
```

- source: `rule`, `v2`, `manual`, `system`, `unavailable`.
- rule_id: 규칙 식별자. 규칙이 아니면 null.
- model_called: **최초 명령 해석 단계**에서 v2 경로를 호출했는지 표시. 실패해도 v2 경로를 시도했다면 true일 수 있습니다. confirm은 원래 해석 정보를 이어받으며 모델을 새로 호출하지 않습니다.
- 상태 `last_interpretation`, 대기 제안 `interpretation`, 완료 근거의 `source`/`interpretation`에도 기록합니다. 과거 `source:ai` 기록은 수정하지 않으며, 과거 대기 제안 확인 시 v2로 해석합니다.
- 규칙 원문·해석은 `rule_interpretation`, v2 원문·출력은 `model_interpretation` 이벤트로 구분합니다. 상태/센서 검증은 두 경로에 공통 적용됩니다. `v2` 표시는 모델 출력이 그대로 실행됐다는 의미가 아닙니다.
- 재전송 영수증의 과거 응답에는 새 필드가 없을 수 있습니다. 필드가 없을 때 v2라고 추정하지 마세요.

규칙 경로도 실행 확인·60초 만료·중복 방지·상태/센서 재검증을 통과해야 합니다. 반복 안내는 조회라 별도 실행 확인이 없습니다. 취소 명령은 대상이 명확할 때 직전 완료 한 건만 되돌리고 일시정지합니다. [시연 문장](HYBRID_GUIDE.md).

## 브라우저 음성 연결 추가

STT·TTS는 프런트엔드 `ui/voice.js`에서 브라우저 API로 수행합니다. 서버 JSON 계약 및 명령 실행 계층은 바꾸지 않았습니다. 서버에 `/stt`, `/tts`, 음성 업로드 엔드포인트를 새로 만들지 않았습니다.

음성 인식의 확정 결과는 입력칸에만 반영합니다. 사용자가 문장을 확인하고 ‘명령 해석 (규칙 + v2)’을 눌렀을 때 기존 `/v1/interpret`로 **텍스트만** 전송합니다. 말하기 결과나 “네” 발화가 `/v1/confirm`을 자동 호출하지 않습니다. 자동 재시작·상시 청취·음성 자동 승인은 없습니다.

TTS는 사용자가 켜면 한국어 현재 단계 안내와 서버의 `message`를 읽습니다. 모델 원문 JSON은 읽지 않습니다. 한국어 음성이 없으면 화면 안내를 유지하고 다른 언어로 임의 대체하지 않습니다. 브라우저가 원격 음성으로 표시하는 경우 외부 처리 동의가 필요합니다. 음성 인식 중 TTS가 요청되면 인식을 중단하고 종료 이벤트를 받은 뒤 읽습니다. 종료 확인 실패 시 TTS를 보류합니다.

외부 음성 처리 동의는 브라우저 UI의 사용 선택이며 서버 사용자 권한 체계는 아닙니다. 브라우저의 STT 서비스는 원본 음성을 외부 처리할 수 있고, 원격 TTS도 텍스트를 외부 처리할 수 있으므로 완전한 온디바이스 구현으로 주장하지 마세요. [사용 방법·검증 순서](VOICE_GUIDE.md).

## 연결과 보안

Mac 브라우저: `http://127.0.0.1:8766`. Android Emulator: `http://10.0.2.2:8766` (개발 PC의 loopback 별칭, [Android 공식 문서](https://developer.android.com/studio/run/emulator-networking-address)). 실물 휴대전화의 `127.0.0.1`은 Mac이 아닙니다. 이번 서버는 LAN에 공개하지 않습니다.

Android 개발 빌드에는 INTERNET 권한이 필요하고, 로컬 HTTP를 쓰려면 debug 전용 네트워크 보안 설정을 검토하세요. 운영 앱에 전역 HTTP 허용을 그대로 적용하지 마세요. [Android 네트워크 보안 설정](https://developer.android.com/privacy-and-security/security-config). Android 실제 빌드·에뮬레이터 통합은 아직 검증하지 않았습니다.

모든 `/v1/*` 요청 헤더:

```http
Authorization: Bearer <앱 전용 연결 키>
Content-Type: application/json
```

키는 `bash hands_on_app_gateway/run.sh token`으로 확인합니다. HF 토큰을 보내지 마세요. `/health`와 정적 테스트 화면만 인증 없이 열립니다. 외부 Origin/CORS 접근은 허용하지 않습니다. 운영용 TLS·계정 인증·역할 권한은 별도 구현 사항입니다.

## API 표

| 메서드·경로 | 용도 | 추가 필드 |
|---|---|---|
| GET `/v1/state` | 서버 소유 작업 상태·센서·대기 확인·모델 정보 | 없음 |
| GET `/v1/events` | 최근 200개 이벤트, 최신순 | 없음 |
| POST `/v1/interpret` | 정확 일치 규칙 또는 실제 v2 해석 후 공통 검증·재질문·실행 제안 | `text` |
| POST `/v1/manual` | AI 없이 동일 실행 검증으로 제안 | `action` |
| POST `/v1/confirm` | 서버에 저장된 제안만 확인/취소 | `proposal_id`, `accept` |
| POST `/v1/demo/sensors` | **테스트 전용** 가짜 센서 오류 주입 | `mode` |

모든 POST는 `request_id`(고유 문자열, UUID 권장), `expected_revision`(마지막 조회 상태의 정수 revision)을 추가로 요구합니다. 지정된 필드 외에는 거부합니다. `context`, `prediction`, 임의 센서 수치, 단계 번호를 클라이언트가 지정할 수 없습니다.

## 요청 예시

먼저 GET `/v1/state`로 `revision`을 읽습니다. 아래 0, 1은 예시이며 하드코딩하면 안 됩니다.

```json
{
  "request_id": "20f5dd39-c746-4098-9414-377847712eb5",
  "expected_revision": 0,
  "text": "작업 시작해"
}
```

위 객체를 `/v1/interpret`로 전송합니다. 실행 제안 응답 예:

```json
{
  "kind": "confirmation_required",
  "message": "새 작업 시작 ... 실제로 이 동작을 원하나요?",
  "code": null,
  "proposal": {
    "id": "서버가-생성한-제안-ID",
    "command": {"type":"command","function":"session_control","arguments":{"action":"start"},"reason":null,"question":null},
    "source": "rule",
    "target_step": {"order":1,"title":"준비물 확인"},
    "expires_at": 1793174400
  },
  "interpretation": {"source":"rule","model_called":false,"rule_id":"explicit-commands-v1/start"},
  "replayed": false,
  "state": {"revision":1,"status":"ready","pending":"실제 응답에는 proposal 전체 객체가 포함됨"}
}
```

예시는 설명을 위해 `state`, `target_step` 등을 축약했습니다. 앱은 실제 응답의 전체 `state`를 저장하세요. `confirmation_required`는 **아직 실행되지 않은 것**입니다.

사용자가 확인 카드의 동작·단계를 읽고 승인했을 때만 `/v1/confirm`:

```json
{
  "request_id": "4f34cc85-c7d0-4d12-ac9d-b205178c1b79",
  "expected_revision": 1,
  "proposal_id": "서버가-생성한-제안-ID",
  "accept": true
}
```

`accept:false`는 진행 상태를 변경하지 않고 해당 제안을 취소합니다. `proposal_id`만 보내며 클라이언트 명령 JSON은 보내지 않습니다. 서버는 확인 순간에도 현재 상태·센서 연결·신선도(5초)·기준 범위를 다시 검사합니다.

## UI 처리 기준

| `kind` | 앱이 할 일 |
|---|---|
| `confirmation_required` | 동작·대상 단계 표시, 명시적 확인/취소 버튼. 자동 승인 금지 |
| `executed` | 서버 state로 화면 갱신. 로컬에서 임의로 단계 +1 하지 않기 |
| `clarification` | 한국어 message 표시, 새 완전한 명령 입력 또는 수동 선택 |
| `no_op` | 진행하지 않음. 차단/부정 이유 표시 |
| `blocked` | 상태·센서·지원 범위 문제 표시. 강제 완료 버튼 제공 금지 |
| `recovery_required` | 모델 오류/잘못된 JSON. 재시도 또는 수동 선택 |
| `information` | 안내/센서 조회만 표시. 진행 변경 금지 |
| `cancelled` | 확인 요청 취소 표시 |
| `demo_updated` | 가짜 센서 변경 결과 갱신 |

수동 `action`: `start`, `complete`, `repeat`, `undo_complete`, `pause`, `resume`, `end`. 조회성 `repeat` 이외에는 확인 카드가 필요합니다. 수동 취소는 마지막 완료 **한 단계만** 되돌리고 일시정지합니다. 이전 완료 이벤트를 삭제하지 않습니다.

일시정지 중 완료 요청은 `kind:blocked`, `code:RESUME_REQUIRED`와 친절한 재개 안내를 반환합니다. `recovery_action`에는 `action:resume`, `label:재개 요청`, `requires_confirmation:true`, 안내 `message`가 포함됩니다. GET state에도 일시정지 상태에서는 같은 복구 정보가 포함되며, 다른 상태에서는 null입니다. UI의 ‘재개 요청’은 기존 `/v1/manual`의 `action:resume`을 호출해 확인 카드만 생성합니다. 확인 후에도 이전 완료 요청을 자동 실행하지 않으며, 사용자가 완료를 다시 요청해야 합니다. 재개 제안·확인 시 센서 검증은 그대로 적용됩니다.

LLM 출력은 기존 strict 5-field 계약을 사용합니다. LED 제어 및 관찰 기록 기능은 스키마상 유효해도 앱 정책으로 거부합니다. read_sensor는 `temperature`, `voltage`, `all`만 허용합니다. help/previous는 조회만 수행합니다. 단일 사용자·단일 고정 데모 절차만 구현돼 있습니다.

## 중복·경쟁·통신 장애

- 같은 `request_id` + **완전히 같은 요청 본문/경로**: 저장된 처리 영수증을 반환하고 다시 실행하지 않습니다. `replayed:true`이고 `state`는 현재 최신 상태입니다.
- 같은 ID로 본문/경로를 바꾸면 HTTP 409 `ID_REUSED`.
- 오래된 `expected_revision`이면 HTTP 409 `STALE_REVISION`. GET state 후 사용자가 상태를 다시 확인하고 새 ID로 새 요청을 만드세요. 자동으로 revision만 바꿔 재실행하지 마세요.
- 같은 수동/음성 요청을 여러 클라이언트가 동시에 보내도 서버 상태 버전이 충돌하는 요청은 거부합니다. 추론 대기 중 수동 복구가 발생하면 뒤늦은 AI 결과를 거부합니다.
- 진행 변경과 이벤트·중복 방지 영수증은 동일 SQLite 트랜잭션으로 저장됩니다.
- 통신 오류에는 먼저 GET state/events로 결과를 확인하세요. **실패한 POST를 새 ID로 자동 재전송하지 마세요.** 정말 재시도가 필요하면 동일 본문/ID로 영수증을 조회할 수 있습니다.
- 새로운 POST는 이전 확인 제안을 무효화합니다. 확인 카드는 60초 유효하며, 서버 재시작 시 모두 폐기됩니다. 재시작 시 running/held 작업은 paused로 복구됩니다.
- 단순 통신 끊김은 서버의 자동 정지 신호가 아닙니다. 이 버전은 자율 단계 이동이나 실물 출력이 없으므로 이후 실행은 확인 요청 없이는 발생하지 않습니다. 실물 연동 전에는 heartbeat/lease와 장치 측 안전 정지 정책을 별도 구현해야 합니다.

## 센서·절차 계약

1~2단계 작업자 확인 → 3단계 전압 4.8~5.2 V → 4단계 LED 실제 점등을 작업자 확인 → 5단계 온도 18~30 °C → 6~7단계 작업자 확인. **수치는 개발용 fixture이며 공학적 안전 기준으로 사용하면 안 됩니다.**

`mode`: `normal`, `voltage_high`, `temperature_high`, `disconnected`, `stale`.

시작 시 전체 센서 이상만으로 작업을 막지는 않습니다. 센서가 필요한 단계에 진입하거나 완료/재개하려 할 때 해당 센서를 검사하고 보류합니다. 센서 정상화만으로 재개/완료하지 않습니다. 실물 출력의 선행 조건이 요구되는 실제 절차에는 별도 시작 게이트가 필요합니다.

완료 이벤트: 단계, 시각, `operator_confirmed:true`, `source:rule|v2|manual`(과거 기록은 ai 가능), `interpretation`, `sensor_evidence`(없으면 null), 절차 버전을 기록합니다. 센서 근거는 항상 `source:mock`으로 표시합니다. 확정된 데모 절차 버전은 실행 중 변경하는 API가 없습니다.

## 중요한 제한

이 API는 개발/시연용이며 안전 인증, 모델 의미 정확성 또는 산업용 제어를 보장하지 않습니다. 위험 표현 규칙이 모두를 잡지는 못하므로 확인 카드를 생략하지 마세요. 현재 한 PC의 한 작업 세션에 공유 키 하나를 사용합니다. 팀별 다중 사용자·실물 장치·운영 네트워크로 확장하기 전에 인증, 권한, TLS, 감사/보관, 연결 상실 시 제어 정책을 설계해야 합니다.
