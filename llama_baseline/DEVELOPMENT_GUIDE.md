# 학습 데이터에서 분리한 개발용 지시문 비교

첫 실제 실행 완료: [세 조건 비교표](results/runs/llama_development_compare_20261024T073312Z_7aafaa/comparison.md), [오답과 해석](results/runs/llama_development_compare_20261024T073312Z_7aafaa/FINDINGS.md).

## 무엇을 비교하는가

모델 가중치를 학습시키는 단계가 아니다. 다운로드한 동일한 Llama 3.2 1B Instruct에 지시문과 예시를 다르게 넣어 추론한다. 모델의 공식 chat template과 기존 엄격한 JSON 채점기를 그대로 사용한다.

기존 67문장 평가 결과를 수정하거나 다시 평가하지 않는다. 새로운 실험은 **원본 학습 분할에서만 분리한 개발 문장**을 사용한다.

| 조건 | 지시문 | JSON 입출력 예시 |
|---|---|---:|
| `original` | 기존 한국어 지시문 | 0개 |
| `concise` | 간결한 영어 지시문 | 0개 |
| `concise_8shot` | 같은 간결한 영어 지시문 | 잔여 학습 데이터에서 8개 |

모든 조건에서 사용자의 발화와 맥락은 한국어 원문 그대로다. 두 번째 조건은 기존 지시문과 언어·표현·길이가 함께 달라지므로, 결과 차이를 영어만의 효과라고 단정하지 않는다. 두 번째와 세 번째 조건은 동일한 지시문을 사용하므로 예시 추가 효과를 비교한다.

출력 상한은 세 조건 모두 기본 192토큰이다. 예시는 모델 입력을 늘리므로 지연시간과 메모리에 영향을 줄 수 있다. 이번 설정의 입력 길이는 기존 644~684토큰, 간결한 지시문 545~585토큰, 예시 포함 2,030~2,070토큰이다. 입력을 조용히 잘라내지 않도록 4,096토큰 한도를 사전 검사했다.

## 데이터 분리

- 원본 명령 학습 데이터: 2,600건. 기존 절차 생성 학습 400건과는 별개다.
- 개발용 예약 데이터: **150건**. 같은 `template_group`의 문장을 전부 함께 분리했다.
- 잔여 명령 학습 데이터: **2,450건**. 향후 명령 모델 추가 학습에는 개발용 150건을 제외한 이 파일을 사용한다.
- 이번 실제 비교: 예약 데이터 중 **24건**, 8개 분류별 3건이다.
- 프롬프트 예시: 잔여 학습 데이터에서 **8건**. 개발용 문장과 ID·문장 틀이 겹치지 않는다.

시작·완료·반복·직전 완료 취소·일시정지·재개에서 각각 문장 틀 두 개를 예약했다. 예외는 학습 쪽에도 같은 라벨의 다른 문장 틀이 남는 not_done·negated·ambiguous_action만 예약했다. 따라서 이번 24건은 모든 센서 조회·장치 제어·모호한 취소를 대표하는 평가가 아니다.

원본 CSV와 제출 데이터셋은 수정하지 않는다. `development_reserved_150.csv`의 `split=train`은 원래 학습 분할에서 왔다는 출처다. 새 사용 목적은 **개발 전용**이므로 이후 학습 입력에 다시 포함하면 안 된다. 실제 개발 JSON에도 `source_split=train`, `usage=development_only`로 출처와 용도를 구분했다.

고정 seed는 20261024다. `development/manifest.json`은 원본 학습 파일 해시, 분리한 문장 틀, 새 파일 해시, 기존 67문장 결과 파일 해시를 기록한다. 실험 전후 해시를 검증하며 기존 평가 결과를 보존한다. `dev-prepare`를 다시 실행해도 기존 개발 분할을 덮어쓰지 않고 검증만 한다.

## 실행 명령

모델 다운로드와 로그인을 끝낸 **이전 프로젝트 최상위 폴더**의 터미널에서 실행한다. `HandsOn-ai` 새 폴더로는 아직 옮기지 않았으므로, 그 폴더에서 그대로 실행하면 파일을 찾지 못한다. 패키지 재설치나 모델 재다운로드는 필요 없다.

### 1. 이미 만든 개발 분할 확인

```bash
bash hands_on_llama_baseline/run.sh dev-prepare
```

첫 실행에는 데이터를 만들고, 이후에는 고정된 분할을 검증한다.

### 2. 모델 실행 없이 입력 길이·조건 점검

```bash
bash hands_on_llama_baseline/run.sh dev-compare --check-only
```

모델 토크나이저만 로컬에서 읽는다. `status: verified`, 조건별 `case_count: 24`가 나오면 준비됐다. 이 단계는 성능 평가가 아니다.

### 3. 24문장 × 세 조건 비교

```bash
bash hands_on_llama_baseline/run.sh dev-compare
```

`PROFILE: original` → `PROFILE: concise` → `PROFILE: concise_8shot` 순서로 진행한다. 모델을 한 번만 로드하고, 조건 사이에 가중치를 바꾸지 않는다. 총 72번의 추론이므로 시간이 걸릴 수 있다. 매 문장의 결과를 즉시 기록한다. 이미 내가 전체 비교를 실행한 상태라면 재현하고 싶을 때만 다시 실행하면 된다.

### 선택: 예시 8개 조건만 실행

```bash
bash hands_on_llama_baseline/run.sh dev-compare --profiles concise_8shot
```

### 선택: 빠른 실행 확인

```bash
bash hands_on_llama_baseline/run.sh dev-compare --limit 8
```

분류별 한 문장씩만 사용한다. 이 8건 결과를 전체 24건 결과나 최종 평가 성능으로 보고하지 않는다.

## 결과 파일

매번 다음 형태의 새 폴더가 만들어진다.

```text
hands_on_llama_baseline/results/runs/llama_development_compare_시간_ID/
  experiment_config.json
  comparison.json
  comparison.md
  original/
  concise/
  concise_8shot/
```

`comparison.md`에 동일 개발 문장의 세 조건 결과가 정리된다. 각 조건 폴더에는 지시문, 실제 예시와 출처 ID, 모델 출력 원문, 문장별 채점, 요약 결과가 남는다.

- `schema_valid`: JSON 형식과 허용된 함수·인자가 맞는가.
- `action_match`: `type/function/arguments`가 정답과 같은가.
- `contract_match`: 여기에 `reason` 코드도 같은가.
- 질문 문장은 표현 완전 일치로 채점하지 않는다. 적절한 질문인지 사람의 검토가 별도로 필요하다.
- Markdown 제거·잘린 JSON 복구·재질문·규칙 엔진 대체 없이 첫 생성 결과 그대로 채점한다.
- `complete=false`이거나 일부 조건만 실행된 결과는 세 조건 전체 비교라고 보고하지 않는다.

같은 개발 문장에 대한 조건별 결과끼리 비교해야 한다. 기존 **0/67**과 새 **N/24**를 곧바로 성능 상승 폭으로 계산하면 안 된다. 개발 문장을 보며 프롬프트를 선택한 결과도 최종 일반화 성능은 아니다.

## 다음 학습 단계와 구분

예시를 넣어 좋아졌다면 현재 모델이 입력·출력 형식을 예시로 이해하는 데 도움을 받은 것이다. 가중치 추가 학습 효과를 입증한 것은 아니다. 효과가 작더라도 기존 결과를 덮거나 유리한 문장만 남기지 않는다.

향후 추가 학습에는 `development/train_commands_remaining.csv`를 사용하고, 예약한 개발 150건은 학습·양자화 보정에서 제외한다. 프롬프트를 확정한 다음 고정 평가를 별도로 진행한다. 이미 공개된 기존 평가의 한계도 있으므로 별도의 자연 발화·맹검 사례를 추가하는 것이 좋다.

분리·입력 누출 방지 테스트를 다시 실행하려면:

```bash
hands_on_llama_baseline/.venv/bin/python hands_on_llama_baseline/test_development.py
```

공식 참고: [Transformers chat template과 user/assistant 메시지 구성](https://huggingface.co/docs/transformers/v4.57.1/chat_templating).
