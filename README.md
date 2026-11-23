# HandsOn AI 파트 (온디바이스 명령 해석)

연구실 작업자가 말로 한 요청을 작업 명령(JSON)으로 해석하는 부분입니다. Llama 3.2 1B Instruct에 팀이 만든 합성 문장으로 LoRA를 학습했고, Orange Pi 5 Plus CPU에서 llama.cpp로 돌립니다. 모델은 **제안만** 하고 실행하지 않습니다. 실제 실행은 앱이 사용자 확인을 받은 뒤 백엔드가 맡습니다.

담당: 윤혜성 (AI)

## 폴더

| 폴더 | 내용 |
|---|---|
| `llama_baseline/` | 데이터 준비, 학습 전 평가, LoRA 학습(v1~v4), 개발·고정 평가 코드와 결과 기록 |
| `llama_baseline/v4/` | 현재 채택 모델 v4: 보강 문장 생성기, 데이터 고정, Colab 학습기, 가져오기·평가, 보드 평가 |
| `colab_v4/` | v4 Colab 노트북과 보강 예문 목록 (업로드 ZIP은 `llama_baseline/v4/build_bundle.py`로 다시 만듦) |
| `app_gateway/` | 웹 데모 게이트웨이(:8766). 등록 문장 규칙 → 모델 순서로 해석, 확인 카드, 센서 재검사 |
| `agent_service/` | 명령 제안 서비스(:8767). 앱 세션 스냅샷 + 발화 → 실행하지 않은 제안. `board_llm.py`가 보드 llama-server 연결(`command_grammar.gbnf`로 출력 형식 강제), `voice_handson.py`가 보드 음성 루프(`--backend http://127.0.0.1:8080`이면 백엔드의 진행 중인 세션으로 해석 요청), `record_stt.sh`·`stt_eval.py`가 STT 정확도 측정, `stt_service.py`가 녹음 전사·안내 음성 합성 서비스(:8768) |
| `voice_ai/` | 초기 STT/TTS 실험과 브라우저 음성 UI |
| `board/` | 보드 조사 기록(11.16), v4 병합·GGUF 변환 스크립트, 보드 빌드·실행 스크립트, systemd 서비스 파일, 인계 노트(11.18) |

## 백엔드 연결

HandsOn-Backend의 `POST /api/v1/sessions/{id}/voice/interpret`는 `HANDSON_AGENT_URL=http://127.0.0.1:8767`과 `HANDSON_AGENT_TOKEN_FILE=<agent_service/runtime/app_token.txt>`를 주면 이 저장소의 제안 서비스에 발화와 현재 세션을 보내 해석합니다. 에이전트가 꺼져 있으면 백엔드의 기존 규칙으로 돌아갑니다. 음성 루프는 `python3 agent_service/voice_handson.py --backend http://127.0.0.1:8080`으로 실행하면 백엔드의 가장 최근 미종료 세션을 씁니다. 보드에서 백엔드 복사본으로 확인한 결과, 완료 제안(규칙 즉시, 모델 3.2초)과 일시정지 제안을 백엔드 commands API가 그대로 받아들였습니다. 백엔드는 측정 후 5초가 지나면 완료를 거부하므로(`staleAfterMs`), 사람 확인까지 걸리는 시간은 팀에서 정해야 합니다.

절차 초안: `agent_service/draft_rules.py`가 숙련자의 확정 전사문을 단계로 나누고 거리 범위·조도 하한·반복 횟수·안정화 시간을 찾습니다(모델·네트워크 없음, `onDevice-rules-v1`). 제안 서비스의 `POST /v1/agent/draft`로 제공하며, 백엔드 초안 생성이 이를 받아 모든 단계를 검토 필요로 두고 기준값 확인 항목을 남깁니다. 준비물·주의사항은 백엔드의 명시 목록 규칙이 정합니다. 시연 전사문은 7단계와 거리 15~25cm·조도 1500으로 나뉩니다.

녹음 전사: `agent_service/stt_service.py`는 마음AI 배포 모델(silero VAD + SenseVoice int8)로 긴 녹음을 말소리 구간마다 잘라 인식합니다(127.0.0.1:8768, 에이전트와 같은 토큰). 백엔드에 `HANDSON_STT_URL=http://127.0.0.1:8768`, `HANDSON_STT_TOKEN_FILE`을 주면 `/transcriptions`가 실제 전사문을 돌려줍니다. 보드 확인: 50초 녹음(문장 10개)을 2.2초에 전사했습니다. 앱 녹음(M4A)을 받으려면 보드에 PyAV(`python3 -m pip install --user av`) 또는 ffmpeg가 있어야 하며, 없으면 `DECODER_MISSING`(415)을 돌려줍니다. 같은 서비스의 `POST /v1/tts/synthesize`는 마음AI 한국어 VITS로 안내문을 WAV(22.05kHz)로 합성하며, 백엔드 `/speech`(`HANDSON_TTS_URL`)가 이를 앱에 전달합니다. 보드 확인: 30자 안내문을 0.65~0.85초에 합성했습니다. 서비스 파일은 `board/deployment_20261118/systemd/`에 있습니다(`handson-stt.service`, 백엔드용 `handson-backend.service`·`handson-backend.env.example`).

## 결과 요약

| 평가 | v2 | v4 (all-linear) |
|---|---|---|
| 개발 150 · 명령·인자 일치 | 112 | **138** |
| 고정 평가 160 · 명령·인자 일치 (각 모델 1회만 실행) | 102 | **131** |
| 고정 평가 160 · 실행하면 안 되는 40문장을 실행 | 21건 | **3건** |
| 보드 Q8_0 · 개발 150 | - | 136 (Mac 출력과 148/150 동일) |
| 보드 응답 시간 (프롬프트 캐시) | - | 중앙값 3.8초, 최대 5.1초 |
| 보드 + JSON 문법 강제 · 개발 150 | - | 138, 형식 오류 0 (150/150), 중앙값 3.3초 |

결과 원본: `llama_baseline/results/runs/` (`colab_v4_all_development_150_*`, `fixed160_*`, `board_v4_all_q8_0_*`).
개발 150 오답 분석에서 보강 방향을 정했으므로 개발 150 점수는 낙관적일 수 있습니다. 판단 기준은 학습·선택에 쓰지 않은 고정 평가 160입니다.

## 다시 만들기

1. Mac 환경: `bash llama_baseline/setup_env.sh` 후 Hugging Face에서 `meta-llama/Llama-3.2-1B-Instruct` (revision `9213176726f574b556790deb65791e0c5aa438b6`)를 `llama_baseline/models/`에 받습니다. 접근 승인이 필요합니다.
2. v4 데이터: `python -B llama_baseline/v4/prepare_v4.py` (v2 3,350문장 + 보강 480문장, 고정 평가와 중복 검사 포함)
3. 학습: `python -B llama_baseline/v4/build_bundle.py`로 Colab 노트북·ZIP을 만들고 T4에서 `LORA_TARGET='all'`로 실행합니다.
4. 평가: `bash llama_baseline/v4/run.sh import --zip <결과.zip>` → `bash llama_baseline/v4/run.sh evaluate --suite 150`
5. 보드: `board/deployment_20261118/prepare_v4_export.py`로 병합 → llama.cpp `convert_hf_to_gguf.py --outtype q8_0` → `board_build_and_serve.sh` → `systemd/` 두 서비스 등록

## 저장소에 넣지 않은 것

- 모델 가중치: 원본 Llama, LoRA 어댑터(`*.safetensors`), 병합 모델, GGUF (Llama 3.2 라이선스, 용량). 어댑터는 팀 드라이브에 보관합니다.
- 실행 키·DB(`runtime/`), Hugging Face 토큰, 가상환경, 캐시
- 음성 녹음 파일(개인 목소리)
- 로컬 절대 경로는 `<project>`, `~`로 바꿨습니다.

## 알려진 한계

- "○○ 마쳤어 다음 단계로 넘어갈 수 있는지 확인해" 같은 표현을 이전 단계 조회로 읽는 경우가 남아 있습니다.
- 관찰 기록 문장을 그대로 옮겨 적지 못하는 경우가 많습니다(고정 평가 9/20).
- STT가 부정어("못")를 빠뜨린 사례가 있습니다. 상태를 바꾸는 명령은 반드시 확인 카드를 거칩니다.
- 학습 문장 3,980개 중 네 어절 이하는 12개뿐이라 짧은 문장에 약합니다. 짧은 완료 문장 18개 중 8개를 다른 기능(장치 제어, 세션 종료, 단계 판정)으로 읽었고, "완료라고 하지 마"처럼 짧은 부정을 완료로 읽은 경우도 있었습니다(15개 중 2개). 근본 해결은 짧은 문장을 넣은 재학습입니다.
- 그래서 `agent_service/bridge.py`가 모델 앞뒤에서 다음을 처리합니다.
  - 짧은 완료 보고("전원 커넥터 결합 완료", "소비전류 확인 마쳤어")는 모델을 거치지 않고 완료로 제안합니다. 여섯 어절 이하, 완료 표현으로 끝남, 무엇을 했는지 밝힘, 물음·부정·조건·인용·다른 명령어 없음을 모두 만족할 때만 동작합니다. 학습·개발 데이터 4,460문장에서 10번 동작했고 모두 정답이 완료였습니다. 완료는 여전히 앱 확인 화면을 거칩니다.
  - 모델에 보내기 전 문장부호(. , !)를 뗍니다. 학습 문장에 문장부호가 없는데 STT는 마침표를 붙여, 마침표 하나로 답이 바뀌었습니다.
  - LED·표시등 같은 장치 이름이 없는데 장치 제어로 읽으면 되묻습니다(학습 데이터의 장치 제어 400문장은 모두 통과).
  - 모델이 시작·완료로 읽었어도 부정·보류 표현(하지 마, 말고, 않, 못, 아직, 아니, 덜, 안)이 있으면 제안하지 않습니다. 배경 문장에 "안/못"이 들어간 정상 완료도 막혀서(개발 150의 시작·완료 40개 중 4개) "현재 단계 완료"라고 다시 말해야 합니다. 이 고정 문구는 모델을 거치지 않습니다.
- 실제 녹음 30문장(보드 USB 마이크, `stt_sentences.csv`): STT 평균 글자 오류율 0.075, 부정어 누락 0건. 녹음 → STT → 보드 LLM → 제안까지 돌리면 부정 6문장은 모두 실행하지 않았고 잘못된 실행 제안은 0건입니다. S14~S16 완료 보고도 모두 완료로 제안됩니다. 짧은 완료 18문장과 짧은 부정 15문장도 모두 맞게 처리했습니다.
