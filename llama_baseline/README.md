# HandsOn · 실제 Llama 3.2 1B 학습 전 명령 해석 평가

2026-10-26: 장기 MPS 학습에서 OOM을 확인했다. 추가 학습은 [Colab T4 실행 안내](COLAB_GUIDE.md)를 권장한다. 프로젝트 최상위 `HandsOn_Colab/`의 노트북을 먼저 열고, 노트북 3번 셀에서 같은 폴더의 ZIP을 올린다. 기존 분할·원본 모델·평가 결과는 유지한다. Colab GPU 실행 완료를 주장하는 것은 아니며 첫 30 update 사전 검증이 필요하다.

현재 단계(2026-10-24): 공식 모델 다운로드, 기존 67문장 평가, 개발용 지시문 비교를 완료했다. **추가 학습은 [LoRA 실행 안내](LORA_GUIDE.md)를 따른다.** 현재 폴더에서 명령 학습 2,450건 / 개발 전용 150건을 분리한 학습 환경을 준비했으며, 전체 학습 전 소규모 MPS 역전파·저장 시험을 통과했다. 전체 2,450건 학습은 아직 시작하지 않았다.

후속 작업: 기존 평가를 보존한 채 학습 분할의 개발 문장으로 지시문·JSON 예시를 비교하려면 [개발용 비교 안내](DEVELOPMENT_GUIDE.md)를 확인한다. 아래의 설치·승인 상태 설명은 최초 환경 준비 시점의 기록이다.

기존 모의 데모와 별개인 실행 환경이다. Meta의 공식 `meta-llama/Llama-3.2-1B-Instruct`를 사용한다. 마음AI가 추가 학습한 모델이나 SUDA 자체를 실행하는 것은 아니다. 여기서 ‘학습 전’은 이미 사전학습·지시학습된 모델에 **우리 팀의 추가 학습을 하기 전**이라는 의미다.

이하 최초 준비 이력: 처음에는 전용 환경·MPS·무작위 작은 Llama 시험만 완료했고, 접근 검사에서 프로젝트 전용 로그인 부재로 HTTP 401이 반환됐다. 이후 사용자가 접근 승인·토큰 로그인·모델 다운로드와 실제 평가까지 완료했다. 아래 승인·다운로드 절차는 처음 설정할 때의 참고용이며, 현재 맥북에서 반복할 필요 없다.

## 1. 확인한 맥북과 설치 결과

| 항목 | 확인 결과 |
|---|---|
| 칩 / CPU | Apple M4 / 10코어 |
| 메모리 | 16 GiB |
| macOS | 27.0.1 / arm64 |
| 저장 공간 | 최초 약 30 GiB, 최종 재확인 약 26.8 GiB 여유 |
| 전용 Python | 기존 Anaconda의 Python 3.13.5로 만든 `.venv` |
| 핵심 패키지 | PyTorch 2.14.1 / Transformers 4.57.6 / huggingface_hub 0.36.2 |
| Apple GPU | MPS 사용 가능, 실제 텐서 연산 통과 |
| Llama 실행 경로 | 작은 무작위 모델의 forward 시험 통과; 공식 1B 가중치 시험과는 다름 |

시스템 Python·기존 Anaconda 패키지·모의 앱 코드는 변경하지 않았다. 새 가상환경은 이 폴더의 `.venv`에 약 894 MiB를 사용한다. 모델은 승인 후 이 폴더의 `models/`에 저장하며 원본 PTH와 safetensors를 중복 다운로드하지 않는다. 여유 디스크 최소 6 GiB를 확인한 뒤 다운로드한다. 실행 메모리는 입력 길이 등에 따라 달라지므로 다른 무거운 앱을 닫고 시작한다.

## 2. 직접 해야 하는 순서

### A. 브라우저에서 모델 접근 요청

1. [공식 Llama 3.2 1B 모델 페이지](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)를 열고 본인 계정으로 로그인한다.
2. 약관 상자 아래 **Expand to review and access**를 누른다. 오른쪽 **Use this model** 메뉴는 접근 신청 버튼이 아니다.
3. 필수 정보를 사실대로 입력하고 라이선스·정보 공유 내용을 직접 확인한 뒤 동의/접근 요청을 제출한다. 도구가 대신 동의하지 않는다.
4. 접근 허용인지 승인 대기인지 페이지 안내를 확인한다. 대기라면 승인 후 다음 단계로 진행한다. 접근 권한은 개인 계정 단위다.

### B. 다운로드용 인증 토큰 만들기

1. 접근 승인받은 **동일한 계정**의 [Access Tokens 설정](https://huggingface.co/settings/tokens)으로 이동한다.
2. 새 토큰을 만든다. 모델 다운로드에 필요한 **읽기 권한만** 부여한다. Fine-grained를 사용한다면 승인된 이 모델을 읽을 수 있도록 설정한다. 쓰기·결제·배포 권한은 필요 없다.
3. 토큰을 복사하되 **채팅·소스 코드·GitHub·스크린샷에 붙이지 않는다.** 다음 단계의 터미널 비밀번호형 입력창에서만 입력한다.

### C. 프로젝트 터미널에서 로그인

아래 명령은 모두 `모바일시스템응용프로젝트 gpt` **프로젝트 최상위 폴더**에서 실행한다. 설치는 이미 끝났으므로 setup을 다시 할 필요 없다.

```bash
bash hands_on_llama_baseline/run.sh login
```

터미널이 토큰을 요청하면 붙여넣고 Enter를 누른다. 보안 입력이라 화면에 보이지 않아도 정상이다. Git credential에 추가할지 물으면 `n`을 선택한다. `--token hf_...`처럼 토큰을 명령 자체에 적지 않는다.

로그인은 프로젝트의 `.cache/huggingface/`에 저장한다. 이 폴더는 Git 제외 대상이지만 로컬에는 인증 정보가 있으므로 **폴더 전체를 그대로 공유하지 않는다.** 토큰이 유출됐다면 Hugging Face 설정에서 폐기한다.

### D. 접근 검사

```bash
bash hands_on_llama_baseline/run.sh check-access
```

`access_granted: true`이면 다운로드할 수 있다. `401/403`이면 브라우저 승인, 토큰 계정, 토큰의 gated 모델 읽기 권한을 확인한다. 브라우저 접근 승인만 받고 터미널 로그인을 하지 않은 상태도 실패할 수 있다. 네트워크 오류와 권한 오류는 `status`로 구분한다.

### E. 공식 모델 다운로드

```bash
bash hands_on_llama_baseline/run.sh download
```

접근 동의를 대신 제출하거나 우회 다운로드하지 않는다. 공식 저장소의 commit revision을 고정하고 safetensors·토크나이저·설정만 받는다. 중단 후 같은 명령으로 다시 시도할 수 있다. `models/Llama-3.2-1B-Instruct/download_manifest.json`이 생성되면 다운로드 완료다.

### F. 평가가 아닌 단일 문장 실행 확인

```bash
bash hands_on_llama_baseline/run.sh try --text '작업 시작해'
```

가중치를 불러온 뒤 모델이 생성한 원문 JSON이 출력된다. 준비 상태의 별도 데모 맥락을 사용한다. 결과는 `results/runs/manual_not_scored_.../response.json`에 남으며 정확도 평가에 합산하지 않는다. 이 문장이 실행돼도 앱이나 센서의 실제 상태는 바뀌지 않는다.

### G. 고정 67문장 평가

```bash
bash hands_on_llama_baseline/run.sh evaluate --suite 67
```

추가 학습 없이 고정 시스템 지시와 각 사례의 상태 맥락·발화를 모델에 입력한다. 첫 단계에서는 점수가 낮아도 임의로 답을 고치지 않는다. 예상 정답은 모델에 보내지 않고 출력 후 채점에만 사용한다. 기존 모의 규칙 엔진으로 결과를 대체하지 않는다.

이후 전체 명령 160건으로 범위를 넓힐 수 있다. 기존 180개 평가 중 절차 초안 생성 20건은 이 명령 평가에 포함하지 않는다. 67건은 160건의 부분집합이므로 두 점수를 독립 데이터처럼 합산하지 않는다.

```bash
bash hands_on_llama_baseline/run.sh evaluate --suite 160
```

## 3. 결과 확인

실행할 때마다 `results/runs/llama_before_training_.../`를 새로 만들어 이전 결과를 보존한다.

- `run_config.json`: 모델 revision, 장치·정밀도·생성 설정, 프롬프트·평가 파일 해시.
- `system_prompt.txt`: 실제 사용한 고정 지시문.
- `details.jsonl`: 원문 출력·정답·채점·오류·문장별 지연시간. 매 문장 즉시 저장한다.
- `details.csv`: 사람이 읽을 결과. CSV 수식 실행을 막기 위해 위험한 시작 문자는 보호하며, 정확한 원문은 JSONL에 보존한다.
- `summary.json`: 형식 유효 건수, 명령 일치율, 세부 코드 포함 일치율, 분류별 결과, 텍스트 지연시간 중앙값·95백분위.

`action_match`는 `type/function/arguments`, `contract_match`는 여기에 `reason` 코드까지 비교한다. 질문 문장의 표현 자체를 정답 문자열과 완전 일치시키지는 않는다. 확인 질문이 적절한지는 별도로 사람이 검토한다. Markdown 코드 블록이나 설명이 붙은 출력은 JSON 오류로 기록하며, 보정·재질문·규칙 엔진으로 답을 바꾸지 않는다.

`complete: true`이고 요청한 전체 문장이 평가됐는지 먼저 확인한다. 런타임 오류가 나면 그 자리에서 중단하고 부분 결과로 표시한다. `--limit 3` 등으로 실행 확인만 한 결과는 전체 평가 성능으로 보고하지 않는다. Ctrl+C도 이미 끝난 문장과 부분 집계는 보존한다.

첫 문장 지연시간도 집계에 포함한다. 모델 로딩 시간은 별도로 기록한다. STT·TTS·음성 전체 응답 시간·Orange Pi 성능은 이 평가로 검증되지 않는다. 학습 전후 비교에서는 모델 revision·입력 형식·프롬프트·생성 길이·장치 조건을 맞춘다.

## 4. 실행 설정과 문제 해결

- 기본 장치: MPS가 가능하면 `mps`, 그렇지 않으면 `cpu`. MPS 오류 후 CPU나 가짜 응답으로 몰래 대체하지 않는다.
- 기본 정밀도: MPS FP16 / CPU FP32. 양자화는 아직 적용하지 않는다.
- 기본 출력 길이: 192토큰. `hit_max_new_tokens`와 잘린 출력 수를 기록한다. 기준을 바꾸면 별도 실험으로 전체를 다시 평가한다.
- 입력: 4,096토큰을 넘으면 오류로 남긴다. 상태 맥락을 조용히 잘라내지 않는다.
- 생성: greedy, `do_sample=false`, seed 42. 동일 설정이라도 장치·라이브러리 차이로 결과가 달라질 수 있다.
- ‘Frozen evaluation/prompt changed’: 입력 파일이 바뀌었다. 기존 실험 조건과 달라졌으므로 원본과 대조한 뒤 별도 버전으로 관리한다.
- MPS 메모리 오류: 무거운 앱을 닫은 뒤 다시 시도한다. 필요하면 아래처럼 CPU를 명시한다. CPU 결과는 MPS 지연시간과 섞지 않는다.

```bash
bash hands_on_llama_baseline/run.sh evaluate --suite 67 --device cpu
```

GPU·환경을 다시 확인하려면:

```bash
bash hands_on_llama_baseline/run.sh doctor --smoke-model
hands_on_llama_baseline/.venv/bin/python hands_on_llama_baseline/test_baseline.py
```

`--smoke-model`은 작은 무작위 Llama 구조 실행 시험이다. 이것이 통과했다고 공식 사전학습 모델의 성능을 측정한 것은 아니다. `results/environment_report.json`, `results/infrastructure_tests.json`에 확인 범위를 명시한다.

## 5. 다른 PC에서 환경을 다시 만들 때만

Python 3.12 또는 3.13이 필요하다. 현재 맥북에서는 기존 Anaconda Python 3.13.5가 사용됐으며 별도 Python 설치를 하지 않았다. 고정 의존성은 `requirements.lock.txt`에 있다.

```bash
bash hands_on_llama_baseline/setup_env.sh
```

다른 Python을 선택하려면 `HANDSON_PYTHON`에 원하는 Python 실행 경로를 지정해 setup을 실행한다. setup은 프로젝트 `.venv`만 사용하며 시스템 환경에 패키지를 설치하지 않는다. `prepare_data.py`는 원본 데이터에서 고정 입력을 다시 만드는 개발 도구다. 이미 평가 파일이 포함돼 있으므로 팀원이 다시 실행할 필요 없다.

## 6. 평가 데이터와 한계

`data/system_prompt.txt`는 기존 학습용 기능 정의와 **학습 분할**의 reason 코드에서 만들었다. 평가 예시를 few-shot으로 넣지 않는다. `data/manifest.json`은 파일 해시와 출처를 기록한다. 고정 평가는 학습·프롬프트 튜닝·양자화 보정에 사용하지 않는다. 이미 공개된 67건 결과만으로 과도한 일반화 주장을 하지 말고, 이후 별도의 자연 발화 평가도 추가한다.

현재 데이터는 합성 텍스트이며 실제 음성 인식·현장 사용자·실측 센서 자료가 아니다. 모델 출력은 평가용으로만 저장하고 실제 하드웨어 동작으로 실행하지 않는다. 마음AI 특강 토큰을 새로 등록하거나 팀 모델을 학습한 단계가 아니다.

## 공식 참고

- [Meta 모델·라이선스·접근 신청](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
- [Hugging Face gated 모델 접근](https://huggingface.co/docs/hub/models-gated)
- [토큰 최소 권한과 보안](https://huggingface.co/docs/hub/security-tokens)
- [사용 중인 Hub 0.36 CLI](https://huggingface.co/docs/huggingface_hub/v0.36.0/guides/cli)
- [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html)

공식 문서 대조 및 준비: 2026-10-23~24. 계정의 약관 동의·개인정보 제출·승인은 사용자가 직접 진행한다.
