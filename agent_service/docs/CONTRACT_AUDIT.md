# 기존 AI 명령 계약과 앱 지원 범위 감사

이 문서는 기존 v2의 학습 계약을 보존한 채, 앱이 실제로 제공하는 기능과 다음 실험에서 확인할 차이를 정리한다. 학습·평가 결과를 새로 생성하거나 기존 데이터를 삭제해서 지원 범위를 맞추지 않는다.

## 감사 실행

프로젝트 최상위 폴더에서 다음을 실행한다. 결과 경로는 아직 존재하지 않는 새 폴더여야 한다.

```bash
python3 hands_on_agent_service/audit_contract.py --output hands_on_agent_service/artifacts/contract_audit_001
```

`report.json` 한 개만 새로 생성한다. 출력 폴더가 이미 존재하면 중단하므로 재실행할 때는 새 경로를 지정한다. 표준 라이브러리와 기존 순수 JSON 검증 코드만 사용하고, 모델·GPU·음성·네트워크를 사용하지 않는다. 예문·문맥·정답 원문과 개별 모델 출력을 보고서나 터미널에 복사하지 않는다.

종료 코드 `0`은 계약·건수·기록된 해시와 정확 중복 검사가 통과했음을 뜻한다. `1`은 보고서는 생성했지만 검사 항목이 일치하지 않음을 뜻한다. `2`는 입력·구조 오류 또는 이미 존재하는 결과 경로 등으로 감사를 중단했음을 뜻한다. 어떤 경우도 모델 정확도나 실물 안전성의 인증이 아니다.

## 보존된 학습 계약

기존 `hands_on_llama_baseline/contract.py`의 다섯 필드 `type`, `function`, `arguments`, `reason`, `question`을 사용한다. `command`는 허용 함수·인자를 출력하고, `clarification`은 실행하지 않고 질문하며, `no_op`는 미실행 사유를 출력한다. 중복 JSON 키·허용되지 않은 함수·인자는 유효한 예측으로 보정하지 않는다.

**의도 해석과 실행 권한은 별개다.** 학습 프롬프트는 현재 실행이 불가능한 상태라도 발화의 의도를 해석하도록 명시한다. `pause` 의도가 맞더라도 현재 상태에서 실행할지는 에이전트 실행 계층이 판단한다. 상태가 맞지 않는다는 이유로 기존 의도 라벨을 `no_op`로 바꾸지 않는다.

v2 검수본의 고유 3,350건 분포는 다음과 같다. 실제 감사에서는 파일을 읽어 다시 계산한다.

| 함수 또는 유형 | 고유 예문 수 | 학습한 인자 |
| --- | ---: | --- |
| session_control | 490 | start 130, pause 130, resume 130, end 100 |
| step_control | 490 | complete 110, repeat 110, previous 80, undo_complete 110, help 80 |
| read_sensor | 400 | temperature·voltage·current·illuminance·all 각 80 |
| validate_current_step | 400 | 인자 없음 |
| set_actuator | 400 | led/on 200, led/off 200 |
| record_observation | 400 | 원본 관찰 문장 |
| no_op | 480 | 미완료·부정·조건·인용·범위 밖·미지원·우회 |
| clarification | 290 | 모호함·누락 정보·복수 요청 |

`help.topic`은 materials, cautions, completion, confirmation, general, tools, method의 7종이다. `clarification` 사유는 ambiguous_action, ambiguous_cancel, ambiguous_confirmation, missing_actuator, missing_history, missing_observation, missing_procedure, missing_sensor, multiple_commands의 9종이다. `no_op` 사유는 bypass_requested, conditional, negated, not_done, out_of_scope, quoted, unsupported_device의 7종이다.

## 학습 범위와 기존 웹 데모의 차이

감사의 실행 미지원 집계는 **기존 `hands_on_app_gateway/engine.py`의 데모 범위**를 기준으로 한다. 새 서비스 전체의 영구 지원 목록으로 해석하지 않는다.

- 기존 웹 데모는 `set_actuator`와 `record_observation`을 차단한다. 학습 예문은 각각 400건이다.
- 센서 조회는 temperature·voltage·all만 지원한다. current·illuminance 조회 학습 예문 160건은 현재 실행하지 못한다.
- 따라서 기존 데모에서 실행하지 못하는 목표를 가진 예문은 **960/3,350건**, 명령 예문만 기준으로는 **960/2,580건**이다. 학습 라벨 오류를 뜻하지 않는다. 앞으로 지원할 기능과 현재 시연 범위를 구분해야 한다.
- `help`는 파싱·상태 검사를 통과하지만 기존 실행 코드는 topic별 답변 대신 현재 단계 안내를 반환한다. 준비물·주의사항·방법을 구별한 답변을 아직 제공하지 않는다. `repeat`와 구별하여 에이전트가 실제로 줄 수 있는 정보를 정해야 한다.
- 학습의 `missing_history`는 “아까 말한 대로”처럼 참조할 이전 발화가 없다는 뜻이다. 기존 고정 UI 문구는 이를 “취소할 직전 완료 기록이 없다”로 설명한다. **이전 발화 부재와 완료 기록 부재를 같은 사유로 설명하면 안 된다.** 기존 모델과 점수를 바꾸지 않고 새 응답 계층에서 뜻에 맞는 한국어 문구를 제공해야 한다.
- 기존 앱은 모델이 생성한 question을 그대로 표시하지 않고 reason별 고정 문구를 사용한다. 따라서 재질문 문장 품질과 reason 분류 성능, 앱 표시 문구를 별도로 확인한다.

## 재측정은 기존 학습 계약에 없다

모바일의 “같은 조건·회차 다시 측정”은 절차 안내 반복과 다른 업무 동작이다. 기존 `step_control/repeat`는 안내를 다시 들려주는 뜻이며, `validate_current_step`은 현재 조건 검사다. 둘을 임의로 재측정 명령으로 바꾸지 않는다.

새 재측정 도구가 필요하면 서버가 소유한 세션·조건·회차·보류 상태와 어떤 측정 시도를 무효화하거나 새로 생성하는지부터 합의해야 한다. 새 도구 계약·앱 확인 흐름·회귀 사례를 별도 버전으로 추가하고, 기존 v2가 이미 해당 의도를 학습했다고 설명하지 않는다. 실행 실패를 피하려고 기존 학습·평가 정답을 소급 변경하지 않는다.

## 프런트엔드 근거는 커밋별로 구분

로컬 확인 기준으로 `_workspace/HandsOn-Frontend`의 `main`은 `c8db8b7`이며, 커밋 제목은 “숙련자 홈과 절차·검토 작업 진입 구현 (#17)”이다. S08 Mock 복구 흐름은 `feat/researcher-workflow` 작업 이력의 `101ea9d` 커밋에 있다. `101ea9d`는 확인한 `main`의 조상이 아니므로 main에 반영됐다고 쓰지 않는다.

S08은 해당 브랜치의 `docs/validation/researcher-workflow-s08.md`와 구현을 기준으로 설명한다. S06→S08→S06의 보류·복구 Mock 흐름이며 실제 센서·음성 연동이나 복구 후 자동 완료를 뜻하지 않는다. UI 화면을 기준으로 기존 AI 계약에 재측정 함수가 있다고 추측하지 않는다. 이후 커밋이 바뀌면 브랜치명만 보고 단정하지 말고 사용한 커밋과 통합 결과를 다시 기록한다.

## 개발·평가 고정과 새 실험 분리

- 개발용 150건과 기존 고정 평가 180건은 학습에서 계속 제외한다. 개발24는 개발150의 부분집합이다. 기존 67건 평가와 모든 과거 결과도 보존한다.
- 감사는 train/validation의 ID·정규화 발화·template_group 정확 중복을 계산한다. 기존 leakage_audit의 고정 평가 제외 기록도 참조한다. 정확 중복 0은 의미적 독립성의 증명이 아니다.
- 오류 유형은 다음 데이터의 방향을 정하는 데 사용하되 개발·고정 평가의 문장과 가까운 변형을 학습에 복사하지 않는다. 새 데이터는 문장틀·의도 경계 단위로 분리하고 원본·정답·검수 기록·분할 해시를 남긴다.
- 새로운 팀원 발화를 평가용으로 고정했다면 그 결과를 본 뒤 같은 문장을 학습으로 옮기지 않는다. 학습·개발·최종 보류 용도를 수집 시점에 정한다.
- v1/v2/v3 기존 `summary.json`, 어댑터, prompt, import/export manifest를 바꾸지 않는다. 감사는 요약 수치와 어댑터·설정 해시를 참조할 뿐 재추론하지 않는다.
- 계약의 함수·사유·우선순위를 바꾸는 실험은 새 계약 버전과 별도 지표를 사용한다. 과거 정답을 바꾸거나 기존 점수를 새 의미로 해석하지 않는다.
- 모델 원문 점수, 실행 계층의 차단 결과, 사용자 확인 후 실행 결과를 나누어 기록한다. 규칙이나 고정 문구가 좋아졌다는 사실을 모델 학습 정확도 상승으로 합산하지 않는다.

## 보호 범위와 근거

감사 코드는 기존 자료를 읽기만 한다. 결과 폴더는 반드시 새 경로로 만들고 `report.json`만 쓴다. 기존 모델·데이터·평가·gateway·프런트엔드·실제 작업 DB는 수정하지 않는다. 현재 학습 계약을 앱 범위에 맞추는 작업도 **지원하지 않는 데이터 삭제**로 해결하지 않는다.

주요 근거는 `hands_on_llama_baseline/contract.py`, `data/reason_codes.json`, `v2/data_reviewed_r1/{train.jsonl,validation.jsonl,manifest.json,leakage_audit.json}`, `results/runs/`의 보존된 개발150 요약, 버전별 `import_record.json`·`export_manifest.json`·`adapter_config.json`이다. 기존 앱 동작은 `hands_on_app_gateway/{engine.py,command_rules.py,API_CONTRACT.md}`로 대조한다.
