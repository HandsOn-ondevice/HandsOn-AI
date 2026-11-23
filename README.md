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
| `agent_service/` | 명령 제안 서비스(:8767). 앱 세션 스냅샷 + 발화 → 실행하지 않은 제안. `board_llm.py`가 보드 llama-server 연결(`command_grammar.gbnf`로 출력 형식 강제), `voice_handson.py`가 보드 음성 루프, `record_stt.sh`·`stt_eval.py`가 STT 정확도 측정 |
| `voice_ai/` | 초기 STT/TTS 실험과 브라우저 음성 UI |
| `board/` | 보드 조사 기록(11.16), v4 병합·GGUF 변환 스크립트, 보드 빌드·실행 스크립트, systemd 서비스 파일, 인계 노트(11.18) |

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
- 학습·평가 문장은 모두 합성 문장입니다. 실제 녹음으로 잰 정확도는 아직 없습니다.
