HandsOn v2 · Orange Pi 5 Plus 배포 설계 및 실제 설치 상태

조사일: 2026-11-16(사용자 시간대 Asia/Seoul). 대상은 SSH로 직접 확인한 orangepi@192.168.1.2이다. 이 문서는 현재 상태와 앞으로 구현할 배포를 구분한다. 보드 패키지 설치, OS/드라이버 변경, 모델 변환·추론, 마이크 녹음은 이번 조사에서 실행하지 않았다.

**1. 결론과 권장 순서**

보드는 NPU를 사용하는 기반 라이브러리까지 갖추고 있다. 현재 확인한 파일·패키지·서비스·컨테이너 범위에서는 마음AI의 실행 가능한 LLM/STT/TTS 모델과 통합 서버가 발견되지 않았다. 보드에 있는 NPU 라이브러리를 누가 넣었는지는 파일만으로 확정할 수 없다.

우리 v2는 Mac의 Llama 3.2 1B 본체에 별도의 LoRA를 적용하는 모델이다. 배포 목표는 이 조합을 유지하면서 보드가 직접 명령을 추론하는 것이다. 먼저 별도 merged-HF 모델을 만들고 GGUF CPU 경로로 동작을 검증한다. 다음으로 x86_64 Linux에서 RKLLM 모델을 만들어 보드 NPU 경로를 검증한다. 학교 제공 마음AI 코드가 없어도 이 순서로 우리 모델 배포를 진행할 수 있다.

**2. 직접 명령을 실행해서 확인한 상태**

| 항목 | 실제 확인 결과 |
|---|---|
| 보드 | /proc/device-tree/model: RK3588 OPi 5 Plus |
| OS·커널 | Ubuntu 22.04.5 LTS(Jammy), Linux 6.1.99-rockchip-rk3588, aarch64 |
| Python | /usr/bin/python3, 3.10.12 |
| RAM | free -h: 15Gi 총량, 조사 시 약 254Mi 사용 |
| 저장장치 | microSD 루트 29G, 사용 2.2G, 가용 27G |
| NPU 드라이버 | sudo cat /sys/kernel/debug/rknpu/version: v0.9.8 |
| RKLLM Runtime | /usr/lib/librkllmrt.so 존재. 바이너리 내 SDK 버전 문자열 1.1.4, build 2024-12-11 |
| RKNN Runtime | /usr/lib/librknnrt.so 존재. 버전 문자열 2.3.0 |
| 비전 예제 | /usr/share/rknn_demo/mobilenet_ssd.rknn, 약 31MiB와 labels/prior 파일 |
| LLM 파일 | .rkllm/.gguf/.safetensors 미발견 |
| 음성 모델 | .onnx/SenseVoice/마음AI 모델 미발견 |
| Python AI 패키지 | 현재 시스템 Python에서 torch/transformers/peft/sherpa/onnx 관련 배포판 미발견 |
| 실행 파일 | llama-server/llama-cli/llm_demo/sherpa-onnx 미발견 |
| 도구 | git/gcc/g++/curl/wget/docker 있음. cmake/pip3 없음 |
| Docker | 관리자 권한 docker images 및 docker ps -a 모두 빈 결과 |
| 현재 HandsOn 서버 | 127.0.0.1:8767/health 정상, mode=rules_only, actual_llm=false |
| USB 오디오 | GeneralPlus USB Audio Device: card 4, device 0, capture/playback 모두 열거됨 |
| 인터넷 | 보드에서 https://github.com HEAD 응답 200 |

버전 문자열은 파일 자체를 읽은 결과이며 RKLLM으로 모델을 실제 추론해 얻은 버전 로그는 아니다. SDK 라이브러리와 비전 데모 파일은 dpkg 소유 패키지 조회에 나오지 않았다. 일반 권한 스캔의 접근 불가 영역 중 /root, /opt/containerd, /var/lib/docker, /var/lib/containerd는 별도 관리자 권한 파일명 조사와 Docker 명령으로 보완했다. 이름이 변경된 임의 바이너리까지 모든 미설치를 수학적으로 증명한 것은 아니다.

근거 원본은 board_audit.json, board_privileged_audit.json, audit_board.py, audit_privileged.py에 남겼다. 스크립트는 stdout만 출력하며 조사 결과 파일은 Mac 작업 폴더에 저장했다. 비밀번호·API 키·쉘 history 내용은 읽거나 보고서에 넣지 않았다.

**3. 우리 모델의 정확한 배포 입력**

- Base: meta-llama/Llama-3.2-1B-Instruct.
- Revision: 9213176726f574b556790deb65791e0c5aa438b6.
- Base 파일: hands_on_llama_baseline/models/Llama-3.2-1B-Instruct/model.safetensors, 2,471,645,608 bytes(약 2.30GiB), 원본 tensor BF16.
- Adapter: hands_on_llama_baseline/v2/imports/import_20261028T042551Z_6594c1/adapter_model.safetensors, 3,416,264 bytes. LoRA r=8, alpha=16, q_proj/v_proj.
- Prompt: hands_on_llama_baseline/lora_data/system_prompt.txt, 1,725 bytes.
- Tokenizer: 같은 base 폴더의 tokenizer.json 및 tokenizer_config.json. 기존 chat template을 유지한다.
- 실제 SHA256, config·학습 완료 검증, 라이브러리 버전은 local_model_inspection.json에 기록했다. Base 해시는 이번 로컬 파일의 관찰값이며 제조사가 제공한 별도 golden hash와 비교한 것은 아니다. Adapter·prompt 해시는 기존 프로젝트 고정값과 일치한다.

Adapter 3.4MB만 보드에 복사하면 본체가 빠진다. 현재 Mac의 .venv도 보드 ARM64 실행 환경을 대신할 수 없다. 배포본에는 merged model 또는 변환된 model과 prompt·tokenizer/template 정보·release manifest가 함께 있어야 한다.

**4. 목표 구성과 책임 경계**

```mermaid
flowchart LR
    MIC[USB 마이크] --> STT[보드 로컬 STT]
    STT --> TEXT[인식문 확인]
    APP[모바일 앱 / Mac 점검 클라이언트] --> TEXT
    TEXT --> API[HandsOn 명령 제안 API]
    API --> RULE[명확한 등록 명령 규칙]
    API --> BACKEND[교체 가능한 v2 추론 어댑터]
    BACKEND --> CPU[GGUF / llama.cpp CPU]
    BACKEND --> NPU[RKLLM / RK3588 NPU]
    RULE --> VALIDATE[엄격한 JSON / 지원 명령 검증]
    CPU --> VALIDATE
    NPU --> VALIDATE
    VALIDATE --> PROPOSAL[실행하지 않은 제안 / 확인 질문]
    PROPOSAL --> OWNER[앱의 실제 워크플로 상태 소유자]
    OWNER --> CHECK[최신 상태·사용자 확인·실제 센서 조건 검증]
    CHECK --> RESULT[결과와 안내 문장]
    RESULT --> TTS[보드 로컬 한국어 TTS]
    TTS --> SPK[USB 스피커]
```

CPU와 NPU는 운영자가 선택한 하나의 추론 경로다. 실패했을 때 규칙·CPU·클라우드로 몰래 전환하지 않는다. 현재 명령 제안 서버는 클라이언트 스냅샷을 독립 인증하지 못하므로 실제 작업 상태 소유자의 재검증 책임을 유지한다. NPU 모델과 센서 제어를 직접 연결하지 않는다.

초기 규모는 보드 한 대·동시 추론 한 건이다. 작업자 한 명의 실습을 대상으로 하며 분산 서버나 외부 추론 서비스가 필요하지 않다. 모델이 준비된 뒤에는 정상 추론 경로에서 인터넷 접근이 필요하지 않도록 한다.

**5. CPU 우선 경로를 선택한 이유**

| 선택지 | 장점 | 추가 작업 / 판단 |
|---|---|---|
| PyTorch CPU + base/LoRA 직접 로딩 | 원본 조합 비교에 유용 | 보드에 큰 Python AI 환경이 필요하고 기존 코드 MPS 고정·FP32·시간 제한을 해결해야 함. 기본 배포로 선택하지 않음 |
| merged HF → GGUF → llama.cpp CPU | Mac에서 준비 가능. NPU 버전과 분리해 실제 로컬 동작 확인 | 새로운 형식·수치 조건에 대한 비교 평가와 ARM64 실행 파일 준비 필요. 첫 배포로 선택 |
| merged HF → RKLLM W8A8 → NPU | RK3588 가속을 사용하는 목표 경로 | x86_64 Linux 변환 환경과 동일 SDK의 model/header/Runtime 조합 필요. CPU 기준선 다음 단계 |

llama.cpp는 GGUF 형식과 ARM64 CPU 실행을 지원한다. GGUF는 우선 F16 기준본을 만들고 Q8_0을 비교한다. Q4_K_M은 별도 후속 실험으로 남긴다. 16GB 메모리가 있으므로 처음부터 가장 작은 양자화만 선택할 이유는 없다. 실제 파일 크기·최대 RAM·속도는 변환 후 측정한다. [모델 형식](https://github.com/ggml-org/llama.cpp/blob/master/docs/models.md), [빌드 문서](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)

LoRA 직접 적용도 가능한 경로가 존재한다. 여기서는 두 runtime에 전달할 공통 입력을 만들고 배포 파일을 단순화하기 위해 별도 merged-HF export를 선택한다. merge와 F16 변환이 기존 MPS 출력과 수치적으로 동일하다고 가정하지 않는다. [PEFT merge 설명](https://huggingface.co/docs/peft/en/developer_guides/lora), [llama.cpp LoRA 도구](https://github.com/ggml-org/llama.cpp/blob/master/tools/export-lora/README.md)

**6. 배포 디렉터리와 재현성**

제안하는 보드 구조는 다음과 같다. 아직 생성하지 않았다.

```text
~/handson/deploy/
  releases/
    v2-<release-id>/
      manifest.json
      system_prompt.txt
      tokenizer_config.json
      reason_codes.json
      gguf/handson-v2-f16.gguf
      gguf/handson-v2-q8_0.gguf
      rkllm/handson-v2-w8a8-rk3588.rkllm
      runtime/llama.cpp/bin/
      runtime/rkllm-1.3.0/lib/
  app/                     # 보드용 API/추론 어댑터
  runtime/                 # 보드에서 새로 만든 연결 키·실행 기록
  results/                 # 변환 비교와 보드 실측
  current                  # 검증 통과한 한 release 선택
```

Manifest에는 base revision, adapter/prompt/tokenizer/template SHA, converter commit, runtime version·SHA, ARM64 build 정보, 정밀도, generation 설정, calibration 입력 출처, 실제 검증 결과를 넣는다. 변환 전후 파일을 같은 이름으로 덮어쓰지 않는다. 전송 후 SHA256을 확인하고 검증 완료한 release만 current가 선택하도록 한다.

기존 /usr/lib/librkllmrt.so(1.1.4)는 이번 설계에서 교체하지 않는다. NPU 앱은 자체 디렉터리의 같은 SDK Runtime을 RUNPATH 또는 해당 프로세스의 LD_LIBRARY_PATH로 선택한다. 시스템 전체 ldconfig나 커널 교체를 첫 단계에 포함하지 않는다.

**7. 실제 실행 단계와 준비 코드**

다음 명령은 프로젝트 최상위에서 실행하는 Mac 명령이다. 조사 시 첫 명령만 실행했고 성공했다.

```bash
hands_on_llama_baseline/.venv/bin/python -B output/orangepi/deployment_20261116/prepare_v2_export.py
```

기본 동작은 source hash/config/학습 완료 확인뿐이다. 모델을 메모리에 올리거나 export하지 않는다. 향후 아래 명령으로 새 export 디렉터리를 지정해 병합한다. 이 --execute 경로는 이번에 실행·검증하지 않았다.

```bash
hands_on_llama_baseline/.venv/bin/python -B output/orangepi/deployment_20261116/prepare_v2_export.py --execute --output output/orangepi/releases/v2-hf-20261116-r1
```

구현한 준비 코드는 CPU FP32에서 base와 v2를 읽고 safe_merge를 수행한 뒤 F16 merged-HF와 tokenizer·prompt·manifest를 새 폴더에 저장한다. 출력 폴더가 이미 있으면 거부하고 원본 hash를 다시 확인한다. 완료되지 않은 export에는 READY가 없다. READY는 export 완료 표시이며 정확도·보드 동작 합격 표시는 아니다.

GGUF 단계는 공식 llama.cpp commit `9fba51d2c9a1b5cb5f0c47986c031334e2d7663a`를 기준으로 고정한다. 이 값은 조사 시 공식 저장소의 master ref를 git ls-remote로 읽은 값이다. source checkout·converter용 별도 Python 환경·필요 패키지를 준비하고 merged-HF를 입력으로 convert_hf_to_gguf.py를 실행한다. 실행 형태는 다음과 같다. converter 경로와 Python 환경은 이후 구축한다.

```text
convert_hf_to_gguf.py <새-export>/model --outfile handson-v2-f16.gguf --outtype f16
llama-quantize handson-v2-f16.gguf handson-v2-q8_0.gguf Q8_0
```

두 번째 줄은 첫 GGUF를 양자화하는 별도 단계다. 원본 Mac 모델 Python의 라이브러리를 converter requirements로 바꾸지 않고 별도 환경을 사용한다. 모델 가중치를 원격 변환 서비스로 자동 업로드하지 않는다. [공식 변환·양자화 절차](https://github.com/ggml-org/llama.cpp/blob/9fba51d2c9a1b5cb5f0c47986c031334e2d7663a/tools/quantize/README.md)

보드는 git/gcc/g++가 있지만 cmake가 없으므로 실행 단계에서 필요한 build 도구만 설치하고 같은 commit의 ARM64 CPU llama-server를 빌드한다. Mac에서 만든 실행 바이너리를 그대로 복사하지 않는다. 가중치는 형식 검증 후 scp/rsync로 전달한다. 현재 인터넷이 보드에서 확인되므로 다운로드가 필요하면 사용할 수 있으나 모델은 이미 있는 Mac 원본에서 준비할 수 있다.

모델 전송·빌드 후 서버 시작 인자 설계는 다음과 같다. 이 서버는 아직 설치되지 않았으며 아래 명령도 실행하지 않았다.

```bash
llama-server -m handson-v2-q8_0.gguf --host 127.0.0.1 --port 8770 --ctx-size 5120 --parallel 1 --n-predict 192 --temp 0 --jinja
```

llama-server는 추론 전용으로 사용한다. 기존 8767 서비스와 별도 포트 8770을 사용해 현재 rules-only 시험을 유지한 채 새 추론 어댑터를 검증한다. 서비스 통합에 필요한 --backend-url 등의 옵션은 현재 제공되는 기능이 아니므로 별도로 구현해야 한다.

**8. RKLLM NPU 단계의 버전 결정**

현재 1.1.4 Runtime에 최신 변환 모델을 바로 넣지 않는다. 제안하는 조합은 공식 release-v1.3.0의 full commit `878f9361fd3afa7e167b7079918918f78d2c1c2a`에 있는 Toolkit·Runtime·header·demo를 함께 사용하는 것이다. 새 구성은 기존 라이브러리와 별도 디렉터리에 둔다. 이 조합의 실제 모델 실행은 아직 미검증이다.

- 변환 장소: x86_64 Linux. 공식 1.3.0 Toolkit wheel이 linux_x86_64로 제공되는 것을 확인했다. Mac ARM64나 보드에 그 wheel을 그대로 설치하지 않는다. 기존 Colab 사용 경험을 활용하려면 해당 세션의 x86_64·Python·CUDA 호환 여부부터 확인한다. GPU는 필수로 단정하지 않으며 공식 exporter는 cpu/cuda device를 제시한다.
- 입력: 검증된 새 merged-HF 모델.
- 초기 변환 제안: target RK3588, W8A8, normal algorithm, NPU 3 cores. 초기 calibration에는 학습/전용 calibration 자료를 사용한다.
- max_context: 기존 입력 상한 4096 + 출력 192가 들어가야 하므로 최소 총 4288 이상이 필요하다. 우선 5120을 제안하고 고정 SDK에서 지원 여부·메모리를 확인한다. 4096 문맥만 선택한다면 입력 상한도 줄어드는 변경이므로 같은 조건이라고 보고하지 않는다.
- 출력: .rkllm, converter log·버전·SHA, calibration manifest, 같은 release의 aarch64 Runtime과 C/C++ wrapper.
- 보드: 확인된 driver 0.9.8을 유지하고 실제 init 및 작은 문장부터 검증한다. SDK의 요구사항이나 런타임 로그가 호환 문제를 가리킬 때만 해당 원인을 조사한다.

RKLLM은 LoRA joint inference 경로도 제공한다. 이 설계의 merge는 지원이 없어서 강제하는 조치가 아니다. C ABI가 버전에 따라 달라지므로 1.1.4를 대상으로 한 임의 ctypes 코드를 새 header와 섞지 않는다. [고정 Toolkit](https://github.com/airockchip/rknn-llm/tree/878f9361fd3afa7e167b7079918918f78d2c1c2a/rkllm-toolkit/packages), [고정 exporter](https://raw.githubusercontent.com/airockchip/rknn-llm/878f9361fd3afa7e167b7079918918f78d2c1c2a/examples/rkllm_api_demo/export/export_rkllm.py), [RKLLM 변경 이력](https://github.com/airockchip/rknn-llm/blob/main/CHANGELOG.md)

**9. 앱 연결 시 필요한 코드 변경**

현재 기존 파일을 수정하지 않았으며 아래는 구현 범위다.

- hands_on_llama_baseline/lora.py의 AdapterBackend는 MPS 고정이다. 보드용 독립 추론 어댑터를 두어 학습 준비 모듈과 torch를 앱 API 프로세스가 불필요하게 읽지 않게 한다.
- hands_on_app_gateway/backend.py의 hashlib.file_digest는 Python 3.11 이상 API다. 보드 Python 3.10 경로에서는 streaming SHA256 구현을 사용한다. prepare_v2_export.py의 digest는 3.10에서도 동작하는 방식이다.
- 기존 interpret(text, context) → raw_output/input_tokens/generated_tokens/지연 계약을 유지한다. metadata에 실제 모델 여부, runtime, release hash, CPU/NPU, precision을 넣는다. 규칙 성공과 실제 모델 호출을 계속 구분한다.
- 기존 서버 load_v2는 Mac backend를 직접 읽는다. 새 runtime을 선택할 명시적 설정과 같은 의미의 health metadata가 필요하다. 현재 mode=rules_only, actual_llm=false를 배포 성공으로 바꾸어 기록하지 않는다.
- 기존 backend의 20초 거부와 웹 UI의 약 15초 대기 제한은 보드 실측에 맞춰 검토한다. 단순히 시간을 크게 늘리기보다 초기 CLI 측정 → 일관된 deadline·취소/만료·늦은 응답 거부를 구현한다. 동시 추론 한 건과 busy 응답을 유지한다.
- 서버는 기본 localhost로 유지하고 Mac 점검은 SSH 터널을 사용한다. 실물 모바일 LAN 연결이 필요해지면 별도 바인딩·인증·허용 출처 설정을 구현한다. 현재 API가 LAN 접속을 지원한다고 가정하지 않는다.

**10. 변환 비교에서 반드시 맞출 조건**

기존 build_messages의 system prompt와 user JSON {context, utterance} 및 tokenizer chat template을 유지한다. 샘플링은 greedy, 출력 최대 192, 입력 최대 4096, EOS IDs 128001/128008/128009를 비교 기준으로 한다. 원본 generation_config.json은 do_sample=true지만 실제 Mac 코드는 이를 false로 바꾸므로, 파일 기본값을 그대로 쓰지 않는다.

Tokenizer template은 Today Date를 동적으로 삽입한다. 새 비교 run에서는 reference와 board의 date_string을 동일하게 고정하고 manifest에 기록한다. 과거 결과와 입력 byte가 다르면 동일 조건 비교로 표시하지 않는다. Jinja 렌더링을 reference와 대조하고, 차이가 있으면 정확한 렌더링 텍스트/토큰을 전달하는 어댑터를 사용한다. prompt를 두 번 wrapping하거나 BOS/EOS를 중복 삽입하지 않는다.

입력 4096과 출력 192를 허용하면서 runtime 전체 문맥을 4096으로 설정하면 부족하므로 CPU/NPU 모두 유효 문맥 예산을 별도로 확보한다. 요청마다 대화 이력이 자동 누적되지 않게 한다. 최초 비교는 JSON grammar 강제 없이 수행하고, 이후 제약 디코딩을 추가한다면 별도 실험으로 기록한다.

검증 단계는 Mac 원본 base+LoRA → 새 merged-HF → F16 GGUF → Q8_0 GGUF → RKLLM W8A8 순서다. 개발용 동일 사례에서 raw JSON, 명령 종류·인자·사유, 부정/미완료 오실행 제안, 모호 요청의 확인 질문, 첫 토큰·총 지연, 최고 RAM·온도를 비교한다. 고정 평가 67건은 calibration·튜닝에 사용하지 않고 최종 후보를 고른 뒤 평가한다. 토큰 수가 runtime별 tokenizer와 stop 처리에서 달라질 수 있으므로 지연 조건과 실제 출력도 함께 보존한다.

합격 판단 전에는 모델이 보드에서 빨라질 것이라거나 정확도가 유지될 것이라고 보장하지 않는다. 정확한 임계값은 동일 조건의 Mac reference와 프로젝트의 미완료/부정 오실행 허용 기준을 바탕으로 확정한다.

**11. 음성 연결과 현재 녹음 오류의 실제 원인**

현재 USB 사운드카드는 card 4, device 0이다. card 3은 내장 rockchip ES8388이며 그 장치도 device 0이다. 사용한 plughw:3,4는 card 3의 device 4를 요청하므로 현재 목록과 일치하지 않는다.

아래는 보드에서 사용할 수 있도록 확인된 장치 선택 명령이다. 이번 조사에서 녹음·재생을 실행하지는 않았다. 스피커를 연결카드에 꽂은 경우 입력·출력 모두 USB Device를 사용한다.

```bash
mkdir -p ~/handson/audio
arecord -D plughw:CARD=Device,DEV=0 -f S16_LE -r 16000 -c 1 -d 5 ~/handson/audio/mic-test.wav
aplay -D plughw:CARD=Device,DEV=0 ~/handson/audio/mic-test.wav
```

장치 이름 Device를 사용해 숫자 카드 순서가 바뀌는 경우에 대비한다. 같은 이름의 USB 카드가 추가되면 다시 목록으로 구분해야 한다. 현재 확인은 드라이버 열거이며 실제 마이크 발화·스피커 음질 검증은 별도다.

음성은 LLM 텍스트 추론이 준비된 다음 로컬 STT와 TTS를 각각 연결한다. STT 후보는 Sherpa-ONNX SenseVoice 한국어 지원 모델이다. TTS는 학교 제공 모델이 나중에 확보되면 그 조건을 확인하고, 없으면 공식 한국어 지원 모델에서 선택한다. 파일 입력 STT 한 건과 문장 TTS 한 건을 먼저 검증한 뒤 실제 마이크 파이프라인을 연결한다. 브라우저 STT/TTS를 완전 로컬 보드 음성의 검증으로 사용하지 않는다. [SenseVoice 공식 문서](https://k2-fsa.github.io/sherpa/onnx/sense-voice/index.html), [한국어 TTS 예제](https://k2-fsa.github.io/sherpa/onnx/tts/all/Korean/supertonic-3-ko.html)

**12. 현재 완료·미완료와 이후 재검토할 사항**

완료: 실제 SSH 조사, 관리자 권한 NPU 버전 확인, Runtime 파일 버전·SHA 확인, 모델/패키지/컨테이너 조사, 현재 API health 확인, USB 오디오 장치 확인, Mac 모델 source hash/config 검증, 배포 경로 결정, 실행 전 검증이 가능한 export 준비 코드 작성.

미완료: --execute 병합 경로의 실제 실행·수치 검증, GGUF 생성, ARM64 llama.cpp 설치·추론, RKLLM 변환, NPU 추론, 새 backend와 앱 통합, STT/TTS 모델 설치, 실제 음성 품질·완전 오프라인·실물 센서 통합 검증.

첫 구현 목표는 v2 텍스트 한 문장을 보드 CPU에서 실제 추론하고 JSON 검증까지 통과시키는 것이다. 이후 보드 지연·발열·메모리 측정값으로 CPU/NPU 채택을 결정한다. 사용자나 동시 장치가 늘면 현재 단일 추론 슬롯, 메모리 요청 ID 캐시, 상태 소유자 경계를 재검토한다.
