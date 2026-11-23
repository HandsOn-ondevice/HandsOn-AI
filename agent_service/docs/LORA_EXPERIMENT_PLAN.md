# v2 all-linear 대조 실험 준비 계획

작성일: 2026-11-09 · 실험 ID: `v2_all_linear_r1` · 상태: **설계만 준비, 학습 미시작**

이번 우선순위는 서버 연결이 없는 앱에 AI의 **명령 제안만 반환하는 서비스(proposal-only)**를 붙일 준비입니다. 이 문서와 [실험 계획 JSON](<<project>/hands_on_agent_service/experiments/v2_all_linear_r1.json>)은 그다음에 수행할 LoRA 비교 실험의 조건을 남깁니다. **실행 가능한 학습 노트북이나 학습 실행기가 아니며, Colab 노트북·업로드 ZIP·새 어댑터는 이번 작업에서 만들지 않습니다.** GPU 학습·생성 평가도 시작하지 않았습니다.

## 1. 먼저 앱과 AI 사이의 계약을 정리합니다

앱이 발화와 작업 문맥을 보내면 서비스는 `command`, `clarification`, `no_op` 중 하나를 제안합니다. 단계 이동, 작업 완료 확정, 센서값 판정, 장치 제어는 AI 제안과 분리된 앱·실행 계층에서 확인해야 합니다. 이 비교 실험이 모델의 직접 실행 권한을 추가하지는 않습니다.

1. 실제 앱이 전달할 필드와 허용 명령을 목록으로 정리합니다. 특히 작업·단계 식별자, 현재 상태, 센서 종류, 이전 안내와 완료 기록이 기존 모델 문맥과 어떻게 대응하는지 확인합니다.
2. 기존 모델의 출력 `type/function/arguments/reason/question`을 서비스 제안으로 옮기는 규칙을 정합니다. 앱에서 지원하지 않는 기능과 필수 정보가 빠진 요청의 응답도 정합니다.
3. 시작·일시정지·재개·완료 요청·안내 반복, 부정·미완료·모호 요청의 대표 예로 계약을 확인합니다. 계약 확인용 예문은 새 파일로 별도 관리하며 이번 동결 학습 데이터에 넣지 않습니다.
4. 앱 요청 → 제안 응답 → 사용자 확인 → 실행 계층 검증 순서를 연결합니다. 실제 앱 연결과 실행 검증이 완료되기 전까지 연결 준비 상태로 표시합니다.

이 단계에서 명령 계약이나 데이터의 수정이 필요해지면 별도 변경으로 기록합니다. 아래 실험은 기존 v2 계약·데이터를 고정한 비교이므로, 앱에 맞춘 새 학습 데이터를 동시에 섞지 않습니다.

## 2. 비교 질문과 유지할 조건

질문은 **같은 v2 데이터와 학습 조건에서 LoRA 적용 대상을 q/v projection에서 all-linear로 넓히면 명령 해석 결과가 어떻게 달라지는가**입니다. 결과가 좋아질 것이라고 미리 결론내리지 않습니다. 적용 대상 확장에 따라 학습 파라미터 수와 메모리·시간도 변하므로 같은 파라미터 예산 비교로 해석하지 않습니다.

| 항목 | 기존 v2 기준선 | 새 대조 실험 |
|---|---|---|
| 데이터 revision | `v2-reviewed-r1` | 동일 |
| LoRA 대상 | `["q_proj", "v_proj"]` | 문자열 `"all-linear"` |
| rank / alpha / dropout | 8 / 16 / 0.05 | 동일 |
| LoRA bias / 초기화 | `none` / 기본 초기화 | 동일 |
| 고유 학습 문장 | 3,350 | 동일 |
| 총 학습 노출 / update | 5,160 / 645 | 동일 |
| 노출 비율 | command 2,580 / no_op 1,290 / clarification 1,290 | 동일 |
| micro-batch / accumulation | 1 / 8 | 동일 |
| 학습률 / optimizer | 1e-4 / AdamW, weight_decay 0.01 | 동일 |
| 학습률 스케줄 | 기존 645-update warmup·감쇠 계산 | 동일 |
| seed / padding | 20261024 / 640, truncation 없음 | 동일 |
| loss / attention | assistant-only CE / eager | 동일 |
| gradient checkpointing | non-reentrant | 동일 |
| 양자화 / 베이스 가중치 | 양자화 없음 / 동결 | 동일 |
| 시작점 | 공식 원본에서 새 LoRA | 동일; 기존 adapter 이어 학습 금지 |
| 저장 간격 | 5 update | 동일 |

베이스는 `meta-llama/Llama-3.2-1B-Instruct`, revision은 `9213176726f574b556790deb65791e0c5aa438b6`으로 고정합니다. system prompt와 tokenizer도 기준선의 해시를 유지합니다. 학습 설정상 바꿀 변수는 `target_modules` 하나이며, 실험 이름·검증 코드·저장 경로의 변경은 결과 구분과 무결성 검사를 위한 준비입니다.

기존 [Colab requirements](<<project>/hands_on_llama_baseline/colab/requirements.txt>)의 `transformers==4.57.6`, `peft==0.17.1`, `accelerate==1.10.1`, `huggingface_hub==0.36.2`, `safetensors==0.8.0`을 유지합니다. requirements는 CUDA torch를 별도로 고정 설치하지 않습니다. 실제 v2 완료 기록은 Tesla T4·FP16·`torch 2.11.0+cu130`이며, 새 실행 환경을 기록해 차이가 있으면 비교의 제한으로 밝혀야 합니다. 환경 차이를 조용히 같은 조건으로 취급하지 않습니다.

## 3. 현재 합성 데이터가 다루는 범위

사용할 자료는 [v2 검수본 r1 manifest](<<project>/hands_on_llama_baseline/v2/data_reviewed_r1/manifest.json>)가 가리키는 데이터입니다. `v2/data`는 검수 전 초안이므로 사용하지 않습니다.

- 고유 3,350건은 기존 합성 학습 2,450건과 검수한 보강 900건입니다. 보강은 180개 문장틀 × 5개 합성 상황이며, 실제 사용자 900명이나 녹음 900개를 뜻하지 않습니다.
- 입력은 텍스트 `utterance`와 합성 `context`입니다. 기존 출력 계약은 `session_control`, `step_control`, `read_sensor`, `validate_current_step`, `set_actuator`, `record_observation`의 6개 함수와 확인 질문·무동작을 다룹니다. 실제 앱의 지원 명령과 문맥 필드가 모두 같은지는 먼저 확인해야 합니다.
- 음성 파일, STT 오류·잡음, TTS 이해도, 실제 장치 통신, Orange Pi 성능을 이 데이터로 검증한 것은 아닙니다. 절차 생성 학습 400건도 포함하지 않습니다.
- v3는 v2에 보강 240건을 더한 고유 3,590건·노출 5,512회·689 update입니다. 이 데이터를 사용하면 대상 모듈 외 조건까지 달라지므로 이번 실험에는 포함하지 않습니다.

5,160은 반복을 포함한 노출 수입니다. 동결한 `training_plan.json`의 인덱스를 그대로 사용해 원본 3,350건을 모두 최소 한 번 포함하고, 새 샘플링이나 데이터 재생성을 하지 않습니다.

| 보존할 자료 | SHA-256 |
|---|---|
| 검수본 manifest | `5371668c83f8614028cb66cb994d9da3e09cc4c12ed97837c5676b075fd6bfa0` |
| train.jsonl | `3e53ed56abcc4ff7f916329944182bcc3d587f9235c693228a68332674e880f2` |
| training_plan.json | `4df6add31139dbae650a159869cf6bdcca01c897a7266ad9f4d75fe0b77d652b` |
| validation.jsonl | `ca2f0900bd6d0b3e3e02056d3b13fb4f44980053908eafab802ace001d97774d` |
| system_prompt.txt | `a7db1f3698c37f28351a0f0102d39edb3853567241daa48e4e3059f1ed84c46c` |

개발150은 학습 노출·역전파에서 계속 제외합니다. 기존과 같이 학습 완료 뒤 `no_grad` 검증 loss와 이후 동결 개발 평가에만 사용하며, 이번 준비 작업에서는 이 평가도 실행하지 않습니다. 개발24는 150의 부분집합이므로 점수를 합산하지 않습니다. 고정평가180건은 학습과 비교 실험 튜닝에서 계속 제외하고 최종 후보가 정해질 때까지 보류합니다. 그 안에 포함된 기존 고정67건도 별도 새 표본처럼 재사용하지 않습니다.

## 4. all-linear의 예상 구조와 확인 방법

[공식 최신 LoRA 문서의 현재 경로](https://huggingface.co/docs/peft/main/package_reference/lora)는 `target_modules="all-linear"`를 안내합니다. 구현 판단은 실험에서 고정할 [PEFT v0.17.1 공식 소스](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/tuners/tuners_utils.py)를 기준으로 합니다. 이 버전은 `PreTrainedModel`의 출력층을 대상에서 제외합니다. `all-linear`를 선택하는 것만으로 양자화 학습이 되는 것은 아닙니다.

현재 모델 설정을 기준으로 한 **계산 기대값**은 다음과 같습니다. 새 모델을 로드해 실측한 값이 아니며 실제 대상 이름·shape·개수 검사가 필요합니다.

| 항목 | q/v 기준선 | all-linear 계산 기대값 |
|---|---|---|
| 층당 대상 | q_proj, v_proj | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| 전체 대상 module 수 | 32 | 112 = 16층 × 7 |
| LoRA A/B tensor 수 | 64 | 224 = 112 × 2 |
| 학습 파라미터 수 | 851,968 | 5,636,096 |

계산은 각 선형층의 `rank × (입력 차원 + 출력 차원)`을 합한 것입니다. hidden_size 2,048, intermediate_size 8,192, KV 출력 차원 512, rank 8에서 층당 352,256개, 16층 합계 5,636,096개입니다. 입력 embedding과 출력 `lm_head`는 이 기대값에 포함하지 않습니다.

현재 trainer의 851,968개 검사를 그대로 두면 all-linear는 중단됩니다. 새 trainer와 importer에서 실제 expanded module 경로, tensor별 shape, LoRA-only·finite 조건을 검사하고 기대값과 다르면 중단해야 합니다. 저장된 `target_modules`가 문자열 대신 확장된 실제 경로 집합일 수도 있으므로 단순 문자열 비교만 하지 않습니다.

## 5. 실험을 시작하기 전에 통과할 조건

| 게이트 | 통과 조건 | 현재 상태 |
|---|---|---|
| 앱 명령 계약 | 실제 앱 필드·허용 명령·제안 응답·실행 책임의 대응표와 대표 요청 확인 | 정리 필요 |
| v2 보존 | 원본 모델·검수 데이터·기준 어댑터·기존 결과·노트북·ZIP의 사전/사후 SHA 확인, 별도 실험 경로 선택 | 읽기 검토 완료; 실행 직전 재확인 필요 |
| 실험 코드·import 분리 | 새 trainer·bundle·전용 all-linear importer의 구조/shape/해시·완료 조건 검사와 별도 latest pointer | 미구현 |
| checkpoint 재현 | 같은 bundle·환경·seed에서 저장/재로드한 optimizer·GradScaler·CPU/CUDA RNG·cursor 확인; 기존 q/v checkpoint 거부 | 새 실험 검증 필요 |
| GPU 30-update 검사 | 새 all-linear 모델로 30 update, OOM·non-finite 없음, 기존 메모리 기준 통과 | 미실행 |

기존 코드를 바탕으로 새 실험 전용 파일을 준비할 때는 [v2 trainer](<<project>/hands_on_llama_baseline/v2/train_cuda.py>), [v2 bundle 검사](<<project>/hands_on_llama_baseline/v2/bundle_checks.py>), [v2 로컬 import 코드](<<project>/hands_on_llama_baseline/v2/local.py>)를 읽기 기준으로 사용합니다. 원본 파일을 수정하지 않고 새 실험 디렉터리에서 준비합니다. importer의 기존 q/v·64 tensors·851,968 검사도 새 구조용으로 별도 구현해야 합니다.

새 코드·Colab·Drive·imports·평가 결과에는 모두 `v2_all_linear_r1` 식별자를 사용하고 v2/v3의 `latest_completed.json`을 바꾸지 않습니다. 같은 파일명으로 덮어쓰는 builder를 실행하지 않으며, 새 bundle의 해시와 노트북에 기록된 ZIP 해시를 함께 생성·검증해야 합니다.

GPU 검사는 기존 기준을 유지합니다. NVIDIA CUDA GPU, 최소 10 GiB, 실제 패키지·정밀도 기록 후 첫 30 update를 확인합니다. `peak_allocated`가 GPU 전체의 90%를 넘거나 마지막 10 update의 live memory 증가 범위가 `max(0.25 GiB, 전체 메모리의 5%)`를 넘으면 전체 학습으로 넘어가지 않습니다. 기존 v2의 메모리 결과로 새 모델의 통과를 대신하지 않습니다. 이 30 update는 전체 645의 앞부분이며 통과한 checkpoint에서 나머지를 이어갑니다. 별도 30회를 더해 675 update로 만들지 않습니다.

## 6. 이후 진행 순서

사용 가능한 시간이나 GPU가 아직 정해지지 않았으므로 날짜와 소요 시간을 가정하지 않습니다. 앞 단계가 끝나야 다음 단계로 진행합니다.

1. **1차 계약·연결 준비:** 실제 앱 요청과 기존 명령 계약을 맞추고, proposal-only 응답과 사용자 확인·실행 검증 경계를 확인합니다. 완료물은 필드/명령 대응표와 앱 연결 확인 기록입니다.
2. **다음 비교 실험 준비:** v2 보존 목록과 동결 해시를 확인하고 별도 trainer·all-linear importer·노트북/ZIP을 준비합니다. 현재 문서와 JSON만으로 학습을 시작하지 않습니다.
3. **실제 GPU 사전검사:** module/tensor/파라미터 수를 실측하고 checkpoint 저장·재로드 및 첫 30 update를 확인합니다. 실패하면 원인을 기록하고 중단합니다. 조건을 바꾸어 재시도하면 새 revision으로 남깁니다.
4. **나머지 학습:** 통과한 같은 run에서 총 5,160회·645 update까지만 이어갑니다. 5 update마다 저장하고 개발150은 역전파 없이 검증 loss만 계산합니다. 완료 상태와 해시를 확인한 adapter만 내보냅니다.
5. **학습 후 평가:** 전용 importer로 분리 보관한 뒤 기존과 같은 동결 개발24/150, 간결한 zero-shot prompt, Mac MPS·FP16·greedy·최대 192토큰 조건에서 비교합니다. 전체 명령·인자/계약 일치, 미완료·부정의 잘못된 실행 제안, 모호 요청의 확인 질문, 기본 명령 유지, 지연과 메모리를 함께 기록합니다. 같은 개발 세트를 사용한 선택 결과를 최종 일반화 성능으로 부르지 않습니다.
6. **앱 적용 판단:** 개선과 회귀를 확인한 후보를 proposal-only 서비스에서 검토합니다. 고정180/67, 실제 앱·음성·센서 검증은 해당 단계의 별도 계획으로 남깁니다.

## 공식 참고 자료

- [공식 최신 LoRA 문서](https://huggingface.co/docs/peft/main/package_reference/lora): 현재 안내 경로 확인용. main의 새 옵션을 고정 버전 실험에 그대로 추가하지 않습니다.
- [PEFT v0.17.1 LoRA 가이드](https://github.com/huggingface/peft/blob/v0.17.1/docs/source/developer_guides/lora.md): 고정 버전의 대상 선택과 초기화 설명.
- [PEFT v0.17.1 LoraConfig](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/tuners/lora/config.py): 고정 버전 설정 정의.
- [PEFT v0.17.1 대상 확장 구현](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/tuners/tuners_utils.py): all-linear 확장과 출력층 제외 구현.

공식 자료 확인일: 2026-11-09. 이번 산출물은 계획 문서와 선언형 JSON 두 파일이며, 기존 모델·데이터·결과의 변경이나 새 학습 완료를 뜻하지 않습니다.
