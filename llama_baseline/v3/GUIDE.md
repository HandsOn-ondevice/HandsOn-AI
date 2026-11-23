# HandsOn v3 Colab 학습 순서

## 준비된 내용

- 학습 3,590건: 기존 v2 3,350건 그대로 + 새 보강 240건.
- 보강은 60개 대조 문장틀 쌍을 두 상황에 적용한 합성 텍스트다. 독립된 문장틀 240개 또는 실제 녹음 데이터가 아니다.
- 개발 150건은 검증 전용이며 학습·샘플링·역전파에서 제외된다. 기존 고정 평가 180건과 별도 67/160 평가도 검사했으며 ZIP에 고정 평가 예문을 넣지 않았다.
- 기존 간결한 프롬프트를 그대로 사용한다. 지난 실험의 긴 프롬프트는 쓰지 않는다.
- 공식 Llama 3.2 1B Instruct의 같은 revision에서 새 LoRA를 학습한다. v2를 이어 학습하지 않는다.
- v2와 동일한 rank8, alpha16, dropout0.05, q_proj/v_proj, 학습률1e-4, 누적8, 마이크로배치1, 50:25:25 노출 정책이다.
- 총 노출5,512회, 689 update. 고유문장3,590개와 구분한다. 데이터 증가에 따라 노출·업데이트 수와 학습률 스케줄 길이도 달라지므로 순수 데이터 효과만을 분리한 실험은 아니다.
- Codex의 문장·문맥·정답 검수와 자동 검사를 마친 자료다. 사람이 독립적으로 검수한 자료나 실제 GPU 학습 성공·성능 개선 결과는 아니다.

## 파일 선택 순서

1. Colab을 열고 **파일 → 노트북 업로드**에서 `HandsOn_Llama_LoRA_v3_Colab.ipynb`를 먼저 올린다.
2. **런타임 → 런타임 유형 변경 → 하드웨어 가속기 → T4 GPU**를 선택한다. T4가 제공되지 않으면 사용 가능한 NVIDIA GPU를 선택하고 1번 셀에서 확인한다. GPU 제공은 계정·시점에 따라 다를 수 있다.
3. 노트북의 각 셀 왼쪽 ▶를 순서대로 누른다. 처음부터 **모두 실행**하지 않는다.
4. **3번 셀**의 파일 선택창에서 같은 폴더의 `HandsOn_Colab_v3_Upload.zip` 하나만 올린다. v1/v2 ZIP, 결과 ZIP, 프로젝트 전체, 모델 원본, 토큰 파일은 올리지 않는다.

## 셀별 실행

1. **GPU 확인:** NVIDIA GPU와 메모리가 출력되는지 확인. GPU가 없으면 중단하고 런타임 설정을 변경한다.
2. **Drive 연결:** 본인이 접근을 허용한다. 저장 경로는 `내 드라이브/HandsOn_Training_v3_reviewed_r1`. v1/v2 폴더와 분리된다.
3. **v3 ZIP 업로드:** 체크섬·허용 파일 목록을 검증한다. ZIP 불일치면 같은 v3 폴더의 노트북과 ZIP인지 확인한다. 검사를 끄지 않는다.
4. **라이브러리 설치:** 고정된 Transformers·PEFT 등을 설치한다. Colab CUDA PyTorch는 유지한다. 재시작을 요구하면 세션을 재시작하고 1~4번을 다시 실행한다.
5. **Hugging Face 토큰:** 기존에 승인받은 계정의 read 토큰을 Colab Secrets `HF_TOKEN`에 저장하고 노트북 액세스를 켠다. 없으면 숨김 입력창에 넣는다. 코드·출력·채팅에 토큰을 붙이지 않는다.
6. **모델·데이터 준비:** `train_count=3590`, `validation_count=150`, `padding_length=640`, `truncation=false`를 확인한다. 원본 모델은 Colab 임시 디스크에 내려받는다.
7. **학습 폴더 선택:** 첫 실행은 `RESUME_RUN = ''` 그대로 둔다. 출력되는 `train_...` 폴더명을 메모한다. 같은 세션에서 이 셀을 다시 누르면 새 폴더가 생길 수 있다.
8. **30 update 사전 검증:** 통과 메시지와 `preflight_pass.json` 생성을 확인한다. OOM, non-finite, 메모리 여유 경고가 있으면 9번으로 넘어가지 않는다. 메모리 안전 제한을 해제하지 않는다.
9. **나머지 학습:** 같은 폴더에서 689 update까지 이어간다. 5 update마다 저장한다. 마지막에는 개발150의 loss만 계산한다. `status: complete`, `global_step: 689`, `examples_seen: 5512`를 확인한다. loss가 낮아도 명령 정확도가 개선됐다는 뜻은 아니다.
10. **결과 다운로드:** `HandsOn_Llama_LoRA_v3_result.zip`을 받는다. 원본 모델·optimizer·토큰은 내보내지 않으며 LoRA 어댑터와 검증 메타데이터만 포함한다. Drive에도 원본 내보내기 ZIP이 남는다.
11. **Mac에서 가져오기·개발 평가:** 아래 명령을 현재 프로젝트 루트에서 실행한다.

```bash
bash hands_on_llama_baseline/v3/run.sh import --zip "~/Downloads/HandsOn_Llama_LoRA_v3_result.zip"
bash hands_on_llama_baseline/v3/run.sh evaluate --suite 24
bash hands_on_llama_baseline/v3/run.sh evaluate --suite 150
```

다운로드 파일에 `(1)` 같은 접미사가 생겼으면 실제 파일명으로 바꾼다. v3 가져오기는 `hands_on_llama_baseline/v3/imports`에 저장하며 v1/v2 최신 어댑터 포인터는 바꾸지 않는다. 평가는 매번 새 결과 폴더를 만든다.

기존 v2 개발150 기준은 명령·인자112/150, 사유포함96/150, 규격140/150이다. 모호함·미완료·기본명령을 따로 비교하고, 질문 문장의 적절성도 읽어 본다. 24는150의 부분집합이다. 고정 평가를 반복 사용해 튜닝하지 않는다.

## 끊겼을 때

- 런타임 재접속 후 1~6번을 실행한다.
- 7번 `RESUME_RUN`에 **v3 Drive에 있는 본인의 실제 `train_...` 폴더명**을 넣는다. v1/v2 폴더는 사용하지 않는다.
- 8번으로 기존 사전 검증 통과 여부를 확인한 후 9번을 실행한다. 마지막 저장 지점부터 이어간다.
- GPU 종류·정밀도·패키지·입력 묶음이 달라지면 재개를 거부한다. 기존 기록을 보존하고 오류를 확인한다.
- 학습 완료 후 Drive 체크포인트와 내려받은 ZIP을 확인하고 런타임을 연결 해제한다.

공식 안내: [Colab FAQ](https://research.google.com/colaboratory/faq.html), [Hugging Face 토큰](https://huggingface.co/docs/hub/en/security-tokens).
