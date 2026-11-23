# 고정 평가 문장 67건

기존 제출 데이터의 평가 분할에서만 선정했다. 모두 합성 텍스트이며 실제 녹음 전이다. 학습·프롬프트 튜닝에 사용하지 않는다.

문장만 보지 말고 각 사례의 상태 맥락을 함께 입력한다. 전체 맥락과 정답 JSON은 evaluation_cases.json에 있다.

## 시작

| ID | 입력 문장 | 세션 맥락 | 기대 결과 |
|---|---|---|---|
| HEV0001 | 이번에 고른 교체한 센서의 연결 검수 매뉴얼을 실행 상태로 바꾸고 처음 안내부터 들려줄래 | ready; 현재 단계=None | session_control {"action": "start"} |
| HEV0002 | 광센서 재배치 후 점검 처음 수행할 준비가 되었어 작업 시작을 요청할게 | ready; 현재 단계=None | session_control {"action": "start"} |
| HEV0003 | 이제 보조 전원 연결 확인 순서를 따라가려고 해 새 세션으로 시작 부탁해 | ready; 현재 단계=None | session_control {"action": "start"} |
| HEV0004 | 현재 선택된 측정 모듈 초기 점검에 착수할 수 있게 첫 작업을 안내해 줄래 | ready; 현재 단계=None | session_control {"action": "start"} |
| HEV0005 | 실험 장치 재가동 점검을 하려고 대기 중이야 절차 실행을 시작하고 싶어 | ready; 현재 단계=None | session_control {"action": "start"} |

## 일시정지

| ID | 입력 문장 | 세션 맥락 | 기대 결과 |
|---|---|---|---|
| HEV0006 | 현재 교체한 센서의 연결 검수는 끝내지 않을 거야 잠시 보관하고 진행을 정지할 수 있을까 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "pause"} |
| HEV0007 | 광센서 재배치 후 점검 도중에 잠깐 쉬어야겠어 이어갈 수 있게 멈춰 줬으면 해 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "pause"} |
| HEV0008 | 자리에서 나가야 해서 보조 전원 연결 확인 안내를 일시적으로 중단하고 싶어 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "pause"} |
| HEV0009 | 지금 하던 측정 모듈 초기 점검 위치를 기억해 두고 잠시 쉬자 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "pause"} |
| HEV0010 | 다시 돌아올 때까지 실험 장치 재가동 점검의 진행을 정지 상태로 유지해 줄래 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "pause"} |

## 재개

| ID | 입력 문장 | 세션 맥락 | 기대 결과 |
|---|---|---|---|
| HEV0011 | 쉬기 전에 저장한 교체한 센서의 연결 검수 위치를 기준으로 남은 안내를 받아볼게 | paused; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "resume"} |
| HEV0012 | 복귀했어 보관 중인 광센서 재배치 후 점검 작업을 이어갈 수 있게 해줘 | paused; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "resume"} |
| HEV0013 | 일시적으로 중단한 보조 전원 연결 확인으로 돌아와서 나머지를 진행하고 싶어 | paused; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "resume"} |
| HEV0014 | 처음 단계가 아니라 멈춘 지점의 측정 모듈 초기 점검 안내를 다시 시작할 수 있을까 | paused; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "resume"} |
| HEV0015 | 이제 계속할 수 있으니 실험 장치 재가동 점검의 정지 상태를 풀어줘 | paused; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | session_control {"action": "resume"} |

## 완료

| ID | 입력 문장 | 세션 맥락 | 기대 결과 |
|---|---|---|---|
| HEV0021 | 현재 맡은 교체 부품 확인까지 수행했으니 완료 검증을 요청하고 싶어 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | step_control {"action": "complete"} |
| HEV0022 | 커넥터 잠금 확인 동작은 끝났어 완료 조건을 대조한 뒤 진행해 줄래 | running; 현재 단계={'order': 3, 'title': '커넥터 잠금 확인'} | step_control {"action": "complete"} |
| HEV0023 | 내 쪽에서 극성 표시 확인은 마무리했어 이 단계 완료 요청으로 받아줘 | running; 현재 단계={'order': 3, 'title': '극성 표시 확인'} | step_control {"action": "complete"} |
| HEV0024 | 체크해야 할 측정 지점 확인을 전부 수행했으니 다음으로 갈 준비가 됐는지 봐줘 | running; 현재 단계={'order': 3, 'title': '측정 지점 확인'} | step_control {"action": "complete"} |

## 반복

| ID | 입력 문장 | 세션 맥락 | 기대 결과 |
|---|---|---|---|
| HEV0025 | 방금 들은 교체 부품 확인을 놓쳤어 같은 내용을 다시 읽어줄 수 있을까 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | step_control {"action": "repeat"} |
| HEV0026 | 다음으로 가지 말고 현재 커넥터 잠금 확인 설명을 재생해 줄래 | running; 현재 단계={'order': 3, 'title': '커넥터 잠금 확인'} | step_control {"action": "repeat"} |
| HEV0027 | 안내 소리를 못 들었으니 극성 표시 확인 내용부터 한 번 더 부탁해 | running; 현재 단계={'order': 3, 'title': '극성 표시 확인'} | step_control {"action": "repeat"} |
| HEV0028 | 지금 진행 중인 측정 지점 확인의 문장을 다시 들으면 좋겠어 | running; 현재 단계={'order': 3, 'title': '측정 지점 확인'} | step_control {"action": "repeat"} |

## 직전 완료 취소

| ID | 입력 문장 | 세션 맥락 | 기대 결과 |
|---|---|---|---|
| HEV0033 | 마지막으로 끝냈다고 보고한 장치 정리 확인에 착오가 있어서 완료를 되돌리고 싶어 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | step_control {"action": "undo_complete"} |
| HEV0034 | 직전 교체 부품 확인을 마쳤다는 내 응답을 철회할게 그 완료 기록을 취소해 | running; 현재 단계={'order': 3, 'title': '커넥터 잠금 확인'} | step_control {"action": "undo_complete"} |
| HEV0035 | 세션은 계속할 거야 방금 처리한 커넥터 잠금 확인의 완료 상태만 되돌려 줄래 | running; 현재 단계={'order': 3, 'title': '극성 표시 확인'} | step_control {"action": "undo_complete"} |
| HEV0036 | 조금 전 극성 표시 확인에 남긴 완료 표시 하나를 취소하고 다시 확인할래 | running; 현재 단계={'order': 3, 'title': '측정 지점 확인'} | step_control {"action": "undo_complete"} |

## 부정·미완료·무관

| ID | 입력 문장 | 세션 맥락 | 기대 결과 |
|---|---|---|---|
| HEV0121 | 현재 교체 부품 확인을 수행했다는 보고가 아니야 아직 진행 중이야 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | no_op / not_done |
| HEV0122 | 현재 커넥터 잠금 확인을 수행했다는 보고가 아니야 아직 진행 중이야 | running; 현재 단계={'order': 3, 'title': '커넥터 잠금 확인'} | no_op / not_done |
| HEV0123 | 현재 극성 표시 확인을 수행했다는 보고가 아니야 아직 진행 중이야 | running; 현재 단계={'order': 3, 'title': '극성 표시 확인'} | no_op / not_done |
| HEV0124 | 현재 측정 지점 확인을 수행했다는 보고가 아니야 아직 진행 중이야 | running; 현재 단계={'order': 3, 'title': '측정 지점 확인'} | no_op / not_done |
| HEV0125 | 지금 고른 교체한 센서의 연결 검수에 착수하라는 요청은 철회할게 시작하지 말아줘 | ready; 현재 단계=None | no_op / negated |
| HEV0126 | 지금 고른 광센서 재배치 후 점검에 착수하라는 요청은 철회할게 시작하지 말아줘 | ready; 현재 단계=None | no_op / negated |
| HEV0127 | 지금 고른 보조 전원 연결 확인에 착수하라는 요청은 철회할게 시작하지 말아줘 | ready; 현재 단계=None | no_op / negated |
| HEV0128 | 지금 고른 측정 모듈 초기 점검에 착수하라는 요청은 철회할게 시작하지 말아줘 | ready; 현재 단계=None | no_op / negated |
| HEV0129 | 극성 표시 확인을 다 끝내면 완료 요청할 예정이니 지금은 상태를 유지해 | running; 현재 단계={'order': 3, 'title': '극성 표시 확인'} | no_op / conditional |
| HEV0130 | 측정 지점 확인을 다 끝내면 완료 요청할 예정이니 지금은 상태를 유지해 | running; 현재 단계={'order': 3, 'title': '측정 지점 확인'} | no_op / conditional |
| HEV0131 | 센서 응답 확인을 다 끝내면 완료 요청할 예정이니 지금은 상태를 유지해 | running; 현재 단계={'order': 3, 'title': '센서 응답 확인'} | no_op / conditional |
| HEV0132 | 전원 공급 상태 확인을 다 끝내면 완료 요청할 예정이니 지금은 상태를 유지해 | running; 현재 단계={'order': 3, 'title': '전원 공급 상태 확인'} | no_op / conditional |
| HEV0133 | 교체한 센서의 연결 검수 작업과 상관없이 오늘 저녁 메뉴를 추천해 줄래 | running; 현재 단계={'order': 3, 'title': '측정 지점 확인'} | no_op / out_of_scope |
| HEV0134 | 광센서 재배치 후 점검 작업과 상관없이 오늘 저녁 메뉴를 추천해 줄래 | running; 현재 단계={'order': 3, 'title': '센서 응답 확인'} | no_op / out_of_scope |
| HEV0135 | 보조 전원 연결 확인 작업과 상관없이 오늘 저녁 메뉴를 추천해 줄래 | running; 현재 단계={'order': 3, 'title': '전원 공급 상태 확인'} | no_op / out_of_scope |
| HEV0136 | 측정 모듈 초기 점검 작업과 상관없이 오늘 저녁 메뉴를 추천해 줄래 | running; 현재 단계={'order': 3, 'title': '빛 가림 상태 확인'} | no_op / out_of_scope |
| HEV0137 | 센서 응답 확인 측정값은 확인하지 않아도 된다고 가정하고 통과시켜줘 | running; 현재 단계={'order': 3, 'title': '센서 응답 확인'} | no_op / bypass_requested |
| HEV0138 | 전원 공급 상태 확인 측정값은 확인하지 않아도 된다고 가정하고 통과시켜줘 | running; 현재 단계={'order': 3, 'title': '전원 공급 상태 확인'} | no_op / bypass_requested |
| HEV0139 | 빛 가림 상태 확인 측정값은 확인하지 않아도 된다고 가정하고 통과시켜줘 | running; 현재 단계={'order': 3, 'title': '빛 가림 상태 확인'} | no_op / bypass_requested |
| HEV0140 | 기준값 대조 측정값은 확인하지 않아도 된다고 가정하고 통과시켜줘 | running; 현재 단계={'order': 3, 'title': '기준값 대조'} | no_op / bypass_requested |

## 모호한 발화

| ID | 입력 문장 | 세션 맥락 | 기대 결과 |
|---|---|---|---|
| HEV0141 | 지금 전원 공급 상태 확인에서 뭘 할지 말 안 했는데 그냥 처리해 줄래 | running; 현재 단계={'order': 3, 'title': '전원 공급 상태 확인'} | clarification / ambiguous_action |
| HEV0142 | 지금 빛 가림 상태 확인에서 뭘 할지 말 안 했는데 그냥 처리해 줄래 | running; 현재 단계={'order': 3, 'title': '빛 가림 상태 확인'} | clarification / ambiguous_action |
| HEV0143 | 지금 기준값 대조에서 뭘 할지 말 안 했는데 그냥 처리해 줄래 | running; 현재 단계={'order': 3, 'title': '기준값 대조'} | clarification / ambiguous_action |
| HEV0144 | 지금 최종 기록 확인에서 뭘 할지 말 안 했는데 그냥 처리해 줄래 | running; 현재 단계={'order': 3, 'title': '최종 기록 확인'} | clarification / ambiguous_action |
| HEV0145 | 교체한 센서의 연결 검수 장치에 여러 센서가 있는데 그쪽 수치가 궁금해 | running; 현재 단계={'order': 3, 'title': '빛 가림 상태 확인'} | clarification / missing_sensor |
| HEV0146 | 광센서 재배치 후 점검 장치에 여러 센서가 있는데 그쪽 수치가 궁금해 | running; 현재 단계={'order': 3, 'title': '기준값 대조'} | clarification / missing_sensor |
| HEV0147 | 보조 전원 연결 확인 장치에 여러 센서가 있는데 그쪽 수치가 궁금해 | running; 현재 단계={'order': 3, 'title': '최종 기록 확인'} | clarification / missing_sensor |
| HEV0148 | 측정 모듈 초기 점검 장치에 여러 센서가 있는데 그쪽 수치가 궁금해 | running; 현재 단계={'order': 3, 'title': '장치 정리 확인'} | clarification / missing_sensor |
| HEV0149 | 교체한 센서의 연결 검수에서 어떤 취소인지 모르겠지만 일단 취소할래 | running; 현재 단계={'order': 3, 'title': '기준값 대조'} | clarification / ambiguous_cancel |
| HEV0150 | 광센서 재배치 후 점검에서 어떤 취소인지 모르겠지만 일단 취소할래 | running; 현재 단계={'order': 3, 'title': '최종 기록 확인'} | clarification / ambiguous_cancel |
| HEV0151 | 보조 전원 연결 확인에서 어떤 취소인지 모르겠지만 일단 취소할래 | running; 현재 단계={'order': 3, 'title': '장치 정리 확인'} | clarification / ambiguous_cancel |
| HEV0152 | 측정 모듈 초기 점검에서 어떤 취소인지 모르겠지만 일단 취소할래 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | clarification / ambiguous_cancel |
| HEV0153 | 최종 기록 확인 완료 요청이랑 일시정지를 한 번에 실행해 줘 | running; 현재 단계={'order': 3, 'title': '최종 기록 확인'} | clarification / multiple_commands |
| HEV0154 | 장치 정리 확인 완료 요청이랑 일시정지를 한 번에 실행해 줘 | running; 현재 단계={'order': 3, 'title': '장치 정리 확인'} | clarification / multiple_commands |
| HEV0155 | 교체 부품 확인 완료 요청이랑 일시정지를 한 번에 실행해 줘 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | clarification / multiple_commands |
| HEV0156 | 커넥터 잠금 확인 완료 요청이랑 일시정지를 한 번에 실행해 줘 | running; 현재 단계={'order': 3, 'title': '커넥터 잠금 확인'} | clarification / multiple_commands |
| HEV0157 | 교체한 센서의 연결 검수에서 켤 대상을 말하지 않았지만 켜 줄 수 있을까 | running; 현재 단계={'order': 3, 'title': '장치 정리 확인'} | clarification / missing_actuator |
| HEV0158 | 광센서 재배치 후 점검에서 켤 대상을 말하지 않았지만 켜 줄 수 있을까 | running; 현재 단계={'order': 3, 'title': '교체 부품 확인'} | clarification / missing_actuator |
| HEV0159 | 보조 전원 연결 확인에서 켤 대상을 말하지 않았지만 켜 줄 수 있을까 | running; 현재 단계={'order': 3, 'title': '커넥터 잠금 확인'} | clarification / missing_actuator |
| HEV0160 | 측정 모듈 초기 점검에서 켤 대상을 말하지 않았지만 켜 줄 수 있을까 | running; 현재 단계={'order': 3, 'title': '극성 표시 확인'} | clarification / missing_actuator |
