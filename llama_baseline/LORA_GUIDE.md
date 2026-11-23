# HandsOn · 맥북에서 Llama 3.2 1B LoRA 추가 학습

이 문서는 **명령 해석 모델의 첫 추가 학습** 안내다. 사용자의 한국어 발화와 현재 작업 맥락을 받아 `시작/완료/반복/직전 완료 취소/일시정지/재개` 등을 구조화된 JSON으로 출력하도록 학습한다. 센서 조회·관찰 기록·확인 질문·무동작도 기존 계약에 맞춰 학습한다.

기존 **현재 프로젝트 폴더**에서 작업한다. GitHub의 `HandsOn-ai` 폴더로 옮기지 않는다. 모델 다운로드와 Hugging Face 로그인은 이미 끝났으므로 다시 할 필요 없다. 클라우드 학습·과금·모델 업로드는 하지 않는다.

## 1. 무엇이 학습되고 무엇이 보존되는가

| 구분 | 건수 | 이번 용도 |
|---|---:|---|
| 원본 명령 학습 2,600건 중 잔여 데이터 | **2,450** | 가중치 업데이트에 사용 |
| 원본 학습에서 문장 틀 단위로 분리한 개발 데이터 | **150** | 검증 전용. 역전파·학습에는 사용하지 않음 |
| 기존 고정 명령 평가 | 160 | 이번 학습·모델 선택에서 제외. 기존 67건은 이 안의 부분집합 |
| 기존 고정 절차 생성 평가 | 20 | 제외 |
| 별도 절차 초안 생성 학습 | 400 | 출력 구조가 달라 이번 명령 LoRA에는 섞지 않음 |

따라서 제출용 전체 학습 3,000건에서 무조건 150건만 빼는 방식이 아니다. **명령 해석과 절차 초안 생성을 분리**하여, 이번에는 명령 모델만 학습한다. STT·TTS 및 오디오 학습도 아니다. 마음AI SUDA의 비공개 모델을 학습하는 것이 아니라, 공식 Meta Llama에 우리 팀 명령 데이터를 추가 학습하는 실험이다.

원본 데이터·기존 67문장 결과·개발용 분할·기존 Llama 가중치는 바꾸지 않는다. 학습 시작과 종료에 해시를 확인한다. 준비 과정에서 고정 평가의 ID·문장과 중복 여부만 감사하며, 그 정답은 학습 JSONL로 변환하지 않는다. 정확히 같은 문장·ID와 개발용 문장 틀의 혼입을 차단하지만, 합성 문장의 의미상 유사성까지 완전히 없앴다는 뜻은 아니다.

`lora_data/`에는 학습 2,450건과 검증 150건을 **서로 다른 JSONL**로 저장했다. 각 항목은 system → user(맥락·발화) → assistant(정답 JSON)이다. 모델의 공식 chat template을 사용하고, **assistant 응답과 응답 종료 토큰에만 loss를 계산**한다. system/user는 `-100`으로 가려 손실 계산에서 제외한다. 입력을 조용히 자르거나 긴 행을 버리지 않는다.

## 2. 맥북용 기본 설정

| 항목 | 첫 실험 설정 |
|---|---|
| 장치 | Apple M4 / 통합 메모리 16 GiB / PyTorch MPS |
| 원본 | 이미 다운로드한 Llama 3.2 1B Instruct, 기존 revision 고정 |
| 학습 방식 | 일반 LoRA. 전체 미세조정·CUDA·bitsandbytes·4비트 QLoRA 사용 안 함 |
| 추가 학습 대상 | 16개 층의 `q_proj`, `v_proj` |
| rank / alpha / dropout | 8 / 16 / 0.05 |
| 학습 파라미터 | 851,968개. 원본 가중치는 고정 |
| 정밀도 | 원본 연산 BF16, 학습 어댑터 FP32 |
| 최대 길이 | 1,024토큰. 실제 학습 544~636, 검증 566~615토큰 |
| micro-batch / gradient accumulation | 1 / 8 → 기본 유효 배치 8 |
| 첫 학습 | **1 epoch**, 총 307 optimizer update. 마지막 배치는 2건 |
| learning rate | 1e-4, 앞 5% warmup 후 선형 감소, 하한 10% |
| 메모리 절감 | gradient checkpointing, KV cache 끄기, 응답 부분만 손실 |
| 저장 | 시작 지점·25 update마다·매 epoch 끝. 어댑터/optimizer만 저장 |

LoRA는 원본을 고정하고 작은 추가 행렬을 학습하는 방식이다. [Hugging Face PEFT LoRA 문서](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/lora)를 따른다. 어댑터 파일만으로는 실행할 수 없고 **같은 원본 모델이 함께 필요**하다. [PEFT 저장 형식](https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/checkpoint)

학습은 수치 안정성을 위해 BF16으로, 학습 후 생성 평가는 **기존 학습 전 평가와 같은 FP16 MPS·greedy·최대 192토큰**으로 실행한다. 저장 모델을 4비트로 바꾸거나 Orange Pi 포팅까지 하는 단계는 아니다. 메모리 안전 제한을 해제하지 않으며, 자동으로 CPU로 바꿔 결과를 숨기지 않는다.

## 3. 지금 직접 실행할 순서

모든 명령은 **현재 프로젝트 최상위 폴더의 터미널**에서 실행한다. 전원 어댑터를 연결하고 무거운 앱·다른 모델 서버를 닫는다. 학습과 다른 모델 평가를 동시에 돌리지 않는다.

### A. 준비 확인 — 설치·데이터 생성은 이미 완료

```bash
bash hands_on_llama_baseline/run.sh lora-prepare
```

`Frozen LoRA data verified`면 정상이다. 이미 만들어진 분할을 새로 섞거나 덮어쓰지 않는다. 다른 PC에 환경을 처음 구성할 때만 아래 추가 설치가 필요하다.

```bash
bash hands_on_llama_baseline/setup_lora.sh
```

기존 torch/transformers 버전을 유지하고 PEFT 0.17.1, accelerate 1.10.1, psutil 7.1.0을 추가한다. 현재 맥북에서는 이 설치와 `pip check`를 이미 완료했다.

### B. 선택: 짧은 실제 학습 점검

```bash
bash hands_on_llama_baseline/run.sh lora-smoke
```

가장 긴 학습 문장 4건만으로 2번 업데이트한다. 개발용 4건은 역전파 없이 손실만 확인한다. 어댑터가 실제 바뀌는지, 저장 후 같은 값으로 불러오는지 확인한다. **이미 이 맥북에서 통과했으므로 필수 재실행은 아니다.** smoke 결과는 전체 학습이나 모델 성능 개선으로 보고하지 않는다. 이후 전체 학습은 이 smoke 어댑터를 이어 쓰지 않고 원본에서 새로 시작한다.

### C. 전체 2,450건으로 첫 학습 시작

```bash
bash hands_on_llama_baseline/run.sh lora-train --epochs 1
```

출력의 `Training run:` 뒤에 있는 폴더를 메모한다. `[1/307] ... loss=...`부터 진행된다. 기본 8개 문장의 기울기를 모은 뒤 한 번 업데이트하므로, 첫 업데이트 로그가 나올 때까지 기다린다. 전체 학습은 아직 대신 시작하지 않았다.

loss는 정답을 앞부분부터 보여주며 계산한 학습 오차다. loss가 낮아지는 것과, 정답 없이 JSON을 제대로 생성하는 것은 다르다. 첫 학습은 무작정 epoch를 늘리기보다 아래 개발 평가와 오답 검토까지 수행한다.

짧은 시험에서는 2문장 묶음의 업데이트가 약 4~7초였다. 실제 학습은 8문장 묶음이므로 이 시간을 307에 그대로 곱하면 안 된다. 시작 후 여러 업데이트의 시간을 보고 남은 시간을 가늠한다. 발열·시스템 부하에 따라 달라지고, 최종 검증 150건의 처리 시간도 추가된다.

### D. 학습 후 동일 개발용 24문장 생성 평가

```bash
bash hands_on_llama_baseline/run.sh lora-evaluate --suite 24
```

자동으로 **가장 최근 완료한 전체 학습**의 어댑터를 선택한다. smoke 어댑터는 자동 선택 대상이 아니다. 명확히 지정하려면 `--run` 뒤에 실제 학습 폴더명을 넣는다.

이번 결과는 기존 개발 실험의 **`concise`(예시 0개)** 결과와 비교한다. 입력 문장·간결한 지시문·생성 설정이 같기 때문이다. 기존 67문장 결과나 `concise_8shot` 결과와 직접 비교하면 데이터/프롬프트가 달라 학습 효과를 분리할 수 없다. 기존 concise 개발 24건의 명령·인자 일치는 0/24였으며, 원본 결과는 그대로 남는다.

```bash
# 필요할 때 개발용 예약 150건 전체를 추가 확인
bash hands_on_llama_baseline/run.sh lora-evaluate --suite 150

# 단일 문장 수동 확인 — 채점 및 실제 앱/센서 제어는 하지 않음
bash hands_on_llama_baseline/run.sh lora-evaluate --text '아직 안 끝났으니까 완료 처리하지 마'
```

개발 150건은 주요 6명령과 `ambiguous_action/negated/not_done`에 치우쳐 있다. 센서·기록을 포함한 전체 기능 정확도나 최종 일반화 성능으로 해석하지 않는다. 고정 67/160건은 이후 프롬프트·학습 설정을 결정한 다음 별도 새 결과 폴더에서 최종 평가할 때 사용하며, 이 명령들로는 재실행하지 않는다.

## 4. 중단·재개

`Ctrl+C`로 중단할 수 있다. 출력된 **해당 학습 폴더명**으로 재개한다. 예시의 `train_실제시간_ID`를 실제 이름으로 바꾼다.

```bash
bash hands_on_llama_baseline/run.sh lora-train --resume train_실제시간_ID
```

원래 epoch·rank·학습률 설정을 재사용한다. 재개 명령에 새 옵션을 붙여 변경하지 않는다. 어댑터뿐 아니라 optimizer와 CPU/MPS 난수 상태도 복원하고, epoch의 정해진 문장 순서에서 이어 간다. Metal 연산의 비결정성 때문에 다른 실행과 비트 단위 동일한 결과까지 보장하지 않는다.

재개 기준은 `latest_checkpoint.json`이 가리키는 **완전히 저장된** 지점이다. 저장 뒤 진행한 최대 24 update와 진행 중인 기울기는 다시 계산한다. 저장 중 강제 종료된 불완전 폴더는 자동으로 선택하지 않는다. 최초 모델 로드가 끝나기 전에 종료하면 체크포인트가 없으므로 새로 시작한다. 완료된 전체 학습이나 smoke를 전체 학습으로 전환해 재개하는 것은 거부한다.

메모리 부족/OOM 또는 non-finite 오류가 나면 로그를 보존하고 중단한다. 안전 제한을 해제하거나 오류를 무시하지 않는다. 우선 다른 모델 프로세스를 종료한다. 데이터·패키지 버전이 바뀌면 재개를 거부한다.

## 5. 결과 파일과 오답 검토

```text
hands_on_llama_baseline/
  LORA_GUIDE.md
  lora.py / lora_data.py / test_lora.py
  lora_data/
    train.jsonl                 # 학습 2,450건
    validation.jsonl            # 개발 전용 150건
    system_prompt.txt
    manifest.json               # 분할·길이·원본 모델·입력 해시
  lora_runs/
    latest_completed.json       # 완료한 전체 학습만 가리킴
    train_시간_ID/
      run_config.json
      training_log.jsonl        # 학습 loss·문장 ID·시간·관측 메모리
      validation_epoch_1.json   # 개발 loss, 정확도 아님
      latest_checkpoint.json
      status.json
      checkpoint-.../
        adapter_model.safetensors
        adapter_config.json
        optimizer.pt
        state.json
        checkpoint_manifest.json
  results/runs/lora_development_24_시간_ID/
    run_config.json / summary.json / details.csv / details.jsonl
```

검토할 것은 ① JSON 형식 ② 명령·인자 일치 ③ reason 포함 일치 ④ 잘못된 완료/취소 ⑤ 모호한 발화에 대한 확인 질문 ⑥ 출력 상한 도달 여부다. 특히 **“아직 안 했어”가 완료로 해석되면 안 된다.** 모델 출력은 안전한 규칙 기반 실행 계층을 통과해야 하며, 이 실험 코드는 기기를 제어하지 않는다.

합성 템플릿 데이터라 실제 발화·말버릇·STT 오류에 대한 일반화가 제한된다. 특히 예외 라벨별 학습 수가 적고 기능별 불균형이 크다. 처음에는 기존 2,450건을 그대로 한 번 학습해 기준을 만들고, 오답을 보고 **학습 쪽 새 문장**을 보강한다. 개발/평가 정답을 복사해 학습에 넣지 않는다. 개발 24건은 이미 프롬프트 선택에 사용했으므로 새로운 최종 시험으로 취급하지 않는다.

어댑터는 수 MB이며 원본 가중치 전체를 병합·복제하지 않는다. `lora_runs/`, `.venv/`, `models/`, `.cache/`는 Git 제외다. 특히 `.cache/huggingface/`에는 토큰이 있으므로 폴더 전체를 압축해 공유하지 않는다. Hugging Face 업로드 기능은 넣지 않았다.

## 6. 자체 검증 명령

```bash
hands_on_llama_baseline/.venv/bin/python -m unittest discover -s hands_on_llama_baseline -p 'test_*.py' -v
```

분할·누출 차단, 전체 2,600건의 assistant 손실 마스크, 종료 토큰, 길이 초과 거부, LoRA만 업데이트, 작은 실제 모델의 역전파·저장·재로드·optimizer 복원을 검사한다. MPS 실기기 검증은 `lora-smoke`로 따로 확인한다. 이 테스트는 고정 평가 모델 추론을 실행하지 않는다.
