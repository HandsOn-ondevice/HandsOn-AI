# HandsOn 음성·AI 준비

윤혜성 담당 작업용 개발 준비 패키지다. 현재 PC는 macOS ARM64이며 마음AI 배포 코드·모델을 아직 받지 못했다. 실제 마음AI STT·LLM·TTS 추론은 수행하지 않았다.

현재 가능한 작업은 고정 평가 문장 작성, 입력·출력 계약 확인, 규칙 기반 명령 해석 비교군 시험, 녹음 파일 저장, 수동 텍스트 입력과 모의 응답의 연결이다.

전체 완료·미완료 상태는 [준비 결과](PREPARATION_STATUS.md), 사람이 읽을 평가 문장은 [평가 문장집](data/EVALUATION_CASEBOOK.md), 멘토에게 보낼 질문은 [질문 초안](MENTOR_QUESTIONS.md)을 먼저 확인한다.

## 실행

Python 3.9 이상과 브라우저만 필요하다. 추가 패키지를 설치하지 않는다. 프로젝트 폴더에서 실행한다.

    python3 hands_on_voice_ai/server.py

브라우저에서 <http://127.0.0.1:8765>를 연다.

첫 시연은 다음 순서로 진행한다.

1. 시작을 누르고 준비물 확인·배선 확인에서 각각 완료를 누른다.
2. 입력 전압 측정 단계에서 센서 상황을 전압 기준 초과로 바꾼다.
3. 완료를 누르면 해당 단계가 보류되고 다음으로 넘어가지 않는지 확인한다.
4. 센서 상황을 정상값으로 바꾼 뒤 기준 다시 확인을 누른다. 아직 완료되지는 않는다.
5. 새로운 완료 입력으로 다음 단계로 진행한다.
6. 직전 완료 취소, 일시정지, 재개를 확인한다.

녹음은 사용자가 녹음 시작을 눌렀을 때만 시작한다. 저장한 파일은 runtime/recordings에 남는다. 실제 STT는 실행하지 않으므로 발화 내용을 직접 입력한다. 브라우저 음성 읽기는 선택 사항이며 마음AI TTS가 아니다. 실제 마이크 녹음과 사람 음성의 STT 시험은 아직 수행하지 않았다.

진행 상태는 runtime/session.json에 저장한다. 서버를 다시 실행해도 위치와 이력을 유지한다. 연결 오류가 생기면 서버 상태 다시 동기화로 확인하며, 실패한 완료 입력을 자동 재전송하지 않는다.

## 평가 문장

기존 제출 데이터의 고정 평가에서만 67건을 가져왔다. 학습 문장을 평가로 옮기지 않았다.

| 분류 | 건수 |
|---|---:|
| 시작 | 5 |
| 완료 | 4 |
| 반복 | 4 |
| 직전 완료 취소 | 4 |
| 일시정지 | 5 |
| 재개 | 5 |
| 모호한 발화 | 20 |
| 부정·미완료·무관 발화 | 20 |

data/evaluation_cases.json은 발화·맥락·정답을, data/recording_sheet.csv는 실제 녹음과 STT 결과를 적을 빈 칸을 제공한다. 이 문장과 정답을 모델 학습·프롬프트 튜닝 예시로 사용하지 않는다.

기존 데이터에서 평가 파일을 다시 만들 때:

    python3 hands_on_voice_ai/prepare_eval.py

원본 데이터셋이 없는 팀원은 이미 포함된 JSON·CSV를 그대로 사용하면 된다.

## PC 시험

    python3 hands_on_voice_ai/doctor.py
    python3 hands_on_voice_ai/evaluate.py --backend baseline
    python3 hands_on_voice_ai/test_preparation.py

results/environment_report.json은 현재 사용한 Python과 모델 확보 상태의 기록이다. results/baseline_text는 규칙 비교군의 결과다. 규칙 비교군은 실제 LLM이 아니며 평가 정답을 조회하지 않는다. 실패 사례도 그대로 남긴다. 여기서 측정한 텍스트 처리 시간은 STT·LLM·TTS 전체 응답 지연이 아니다.

서버 입출력까지 포함한 같은 텍스트 평가:

    python3 hands_on_voice_ai/evaluate.py --backend http --output hands_on_voice_ai/results/local_http

브라우저 아래쪽 평가 영역은 작업 상태를 바꾸지 않고 문장 해석만 시험한다.

## 마음AI 자료를 받으면

1. MENTOR_QUESTIONS.md의 배포 경로·모델·실행 환경·토큰 형식을 확인한다.
2. STT는 배포 샘플 WAV 한 개로 실제 text·지연시간을 기록한다.
3. LLM은 고정 평가의 text와 context만 입력하고 실제 prediction을 저장한다.
4. TTS는 안내 문장 한 개로 오디오 파일·샘플레이트·지연시간을 기록한다.
5. 세 구성요소를 연결한 후 실제 발화 평가와 보드 평가를 별도로 수행한다.

어댑터의 JSON 입출력은 API_CONTRACT.md에 정의했다. 서버의 --adapter-url로 실제 모델 어댑터를 교체할 수 있다. 공식 마음AI API라고 가정한 엔드포인트나 함수 토큰을 임의로 만들지 않았다.

## 참고 근거

- 제공 특강3: 18쪽 Sherpa-ONNX, 21~22쪽 SenseVoice STT, 23~24쪽 VITS TTS, 3~7쪽 QCS6490·QNN·GENIE.
- 2026-09-17 녹취: 00:52 Orange Pi·RKLLM 안내, 1:05:56 RKLLM API 서버와 Sherpa-ONNX 예제 제공 예정.
- [Rockchip 공식 RKLLM 저장소](https://github.com/airockchip/rknn-llm): PC 변환 도구와 보드 추론 Runtime의 구분.
- [Sherpa-ONNX 공식 Python 설치 문서](https://k2-fsa.github.io/sherpa/onnx/python/install.html): 실제 모델 확보 후 사용할 음성 런타임 설치 안내.

공식 문서 확인일: 2026-10-15. 실제 배포 모델과 마음AI 코드의 호환 여부는 아직 확인 전이다.
