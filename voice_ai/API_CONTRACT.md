# 앱 연결용 입출력 계약

이 문서는 팀 자체 모의 서버의 계약이다. 마음AI의 공식 SDK나 API 명세가 아니다.

기본 주소: http://127.0.0.1:8765

| 경로 | 입력 | 반환 |
|---|---|---|
| GET /health | 없음 | 모의 모드, NLU 출처, STT·TTS 미설정 상태 |
| POST /v1/command/interpret | text, context | prediction, backend, actual_ai, text_backend_ms |
| POST /v1/session/commands | text, request_id, recording_id 선택 | prediction, reply_text, session, outcome |
| GET /v1/session | 없음 | 현재 단계, 상태, 모의 센서, 이력 |
| POST /v1/mock/sensors | mode | 변경 후 모의 상태 |
| POST /v1/audio/recordings | 브라우저 오디오 바이트 | recording_id, audio_url, transcript=null |
| GET /v1/audio/recordings/{id} | ID | 저장된 원본 녹음 파일 |
| POST /v1/stt | 실제 모델 미설정 | 501 not_configured, actual_inference=false |
| POST /v1/tts | 실제 모델 미설정 | 501 not_configured, actual_inference=false |
| GET /v1/evaluation/cases | 없음 | 고정 평가 67건 |

## 텍스트 명령

    {"text": "완료했어", "request_id": "client-generated-unique-id"}

request_id는 앱이 새 사용자 입력마다 생성한다. 응답을 못 받았을 때 새 ID로 같은 완료를 자동 재전송하지 않는다. 서버 상태를 다시 조회해서 실제 완료 반영 여부를 확인한다. 같은 ID 요청은 중복 완료로 기록하지 않는다.

반환의 prediction은 다음 계약을 따른다.

    {"type": "command", "function": "step_control", "arguments": {"action": "complete"}, "reason": null, "question": null}

clarification은 확인 질문을, no_op은 상태 유지 이유를 반환한다. 존재하지 않는 함수·인자는 실행 계층에서 거부한다. 함수 정의는 제출 데이터셋의 JSON 계약과 같다.

reply_text는 모의 세션의 안내 문장이다. 실제 마음AI TTS로 생성한 오디오가 아니다. session.sensors의 origin은 항상 mock이다.

## 음성 단계의 연결 지점

목표 흐름은 녹음 → VAD·STT → 텍스트 명령 해석 → 상태·규칙 검사 → 안내 문장 → TTS이다.

현재는 브라우저 원본 녹음 파일을 저장한 뒤 사용자가 직접 텍스트를 입력한다. WebM·M4A 등 브라우저 컨테이너를 저장할 수 있지만 STT에 그대로 넣을 수 있다고 가정하지 않는다. 실제 STT 연동 시 배포 모델의 입력 샘플레이트·채널 수·PCM 형식·리샘플링 방식을 확인한다.

후속 표준화 후보는 mono, 16 kHz, PCM16 WAV이다. 이는 팀 연결 계약 후보이며 배포 모델의 요구사항 확인 후 확정한다.

STT 반환에 필요한 필드는 text, sample_rate, audio_duration_ms, inference_ms, model_id이다. TTS 반환에는 audio 또는 audio_url, sample_rate, inference_ms, model_id가 필요하다. 현재 이 필드의 실제 측정값은 없다.

## 실제 LLM 어댑터

배포 코드 또는 PC 모델 서버가 확보되면 해당 출력에서 팀 prediction JSON으로 변환하는 어댑터를 연결한다.

    python3 hands_on_voice_ai/server.py --adapter-url http://127.0.0.1:9000/your-command-adapter

위 주소와 경로는 예시이며 마음AI의 실제 엔드포인트가 아니다. 어댑터 입력은 text와 context, 반환은 prediction이다. maum 계열 토큰 매핑·종료 토큰은 멘토에게 확인한 뒤 이 어댑터에서 변환한다.

인증이 필요한 개인 어댑터는 HANDSON_MAUM_API_KEY 환경변수를 읽는다. 값은 코드나 결과 파일에 저장하지 않는다.
