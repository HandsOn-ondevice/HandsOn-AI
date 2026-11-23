"""Generate an allowlisted upload ZIP and an unexecuted, hash-pinned Colab notebook."""
import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path

from baseline import ROOT, digest, now, write_json
from lora_data import PREPARED, verify_prepared
from prepare_development import verify_development

OUTPUT = ROOT.parent / "HandsOn_Colab"


def notebook(archive_sha, members):
    cells = []

    def markdown(value):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": value.splitlines(keepends=True)})

    def code(value):
        ast.parse(value)
        cells.append({"cell_type": "code", "metadata": {}, "source": value.splitlines(keepends=True),
                      "execution_count": None, "outputs": []})

    markdown("""# HandsOn · Llama 3.2 1B LoRA (Colab GPU)

학습 **2,450건**, 개발 검증 **150건**. 기존 분할과 간결한 zero-shot 지시문을 그대로 사용합니다.
고정 평가 67/160/180건, 별도 절차 생성 학습 400건, 토큰·Mac 가상환경·모델 원본은 업로드 ZIP에 없습니다.

**이 노트북은 아직 Colab GPU에서 실행되지 않았습니다.** 먼저 30 update를 실제 GPU에서 시험하고 이어 갑니다.
지금은 `모두 실행`을 누르지 말고 각 셀 왼쪽 ▶를 순서대로 누르세요.
런타임 → 런타임 유형 변경 → 하드웨어 가속기 GPU(T4 등 제공되는 NVIDIA GPU)를 선택하고 저장하세요.
무료 GPU는 보장되지 않습니다. 모델 이용 승인은 본인 계정에서 이미 받은 상태여야 합니다.
""")
    markdown("## 1. NVIDIA GPU 확인\nGPU 없음/CPU이면 여기서 멈추고 런타임을 변경하세요.")
    code("""import sys, subprocess, json, hashlib, pathlib, os
import torch
assert torch.cuda.is_available(), 'GPU가 없습니다. 런타임 → 런타임 유형 변경 → GPU를 선택하세요.'
print('Python:', sys.version.split()[0], '| torch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0))
print('GPU 메모리:', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), 'GiB')
task_native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
print('학습 정밀도:', 'BF16' if task_native_bf16 else 'FP16 + GradScaler')
""")
    markdown("## 2. 체크포인트 저장용 Google Drive 연결\nGoogle 로그인·Drive 접근 허용은 직접 확인하세요. 학습 결과는 내 드라이브의 `HandsOn_Training`에 저장됩니다. 이 노트북은 다른 Drive 파일을 읽거나 정리하지 않습니다.")
    code("""from google.colab import drive
drive.mount('/content/drive')
DRIVE_RUN_ROOT = pathlib.Path('/content/drive/MyDrive/HandsOn_Training')
DRIVE_RUN_ROOT.mkdir(parents=True, exist_ok=True)
print('저장 폴더:', DRIVE_RUN_ROOT)
""")
    markdown("## 3. 업로드 ZIP 선택\n맥북의 현재 프로젝트 → `HandsOn_Colab` → **HandsOn_Colab_Upload.zip 하나만** 선택하세요. 프로젝트 폴더 전체나 Hugging Face 토큰 파일을 올리지 마세요. 체크섬이 맞는 이 묶음만 압축 해제합니다.")
    code("""from google.colab import files
import tempfile, zipfile, shutil
uploaded = files.upload()
assert len(uploaded) == 1, 'HandsOn_Colab_Upload.zip 하나만 선택하세요.'
upload_name, upload_bytes = next(iter(uploaded.items()))
EXPECTED_ZIP_SHA256 = """ + repr(archive_sha) + """
assert hashlib.sha256(upload_bytes).hexdigest() == EXPECTED_ZIP_SHA256, 'ZIP 불일치. 같은 폴더의 최신 노트북과 ZIP을 함께 사용하세요.'
EXPECTED_MEMBERS = """ + repr(sorted(members)) + """
WORK = pathlib.Path(tempfile.mkdtemp(prefix='handson_colab_', dir='/content'))
upload_path = pathlib.Path('/content') / pathlib.Path(upload_name).name
with zipfile.ZipFile(upload_path) as archive:
    entries = archive.infolist()
    assert len(entries) == len(EXPECTED_MEMBERS) and sorted(x.filename for x in entries) == EXPECTED_MEMBERS
    assert sum(x.file_size for x in entries) < 32 * 2**20
    assert all(not x.is_dir() and ((x.external_attr >> 16) & 0o170000) != 0o120000 for x in entries)
    archive.extractall(WORK)
TASK = WORK / 'handson_colab'
saved_input = DRIVE_RUN_ROOT / ('input_bundle_' + EXPECTED_ZIP_SHA256[:12] + '.zip')
if not saved_input.exists():
    shutil.copy2(upload_path, saved_input)
else:
    assert hashlib.sha256(saved_input.read_bytes()).hexdigest() == EXPECTED_ZIP_SHA256
del uploaded, upload_bytes
print('입력 묶음 확인 완료:', TASK)
print('Drive 입력 백업:', saved_input.name)
""")
    markdown("## 4. 학습 라이브러리 설치\nColab에 기본 설치된 CUDA용 PyTorch를 유지합니다. Mac의 `requirements.lock.txt`는 사용하지 않습니다. 설치 후 커널 재시작을 요구하면 세션을 다시 시작한 뒤 1~3을 실행하고 이 셀도 다시 확인하세요.")
    code("""subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '-r', str(TASK / 'requirements.txt')], check=True)
from importlib.metadata import version
for package in ('torch', 'transformers', 'peft', 'accelerate', 'huggingface_hub'):
    print(package, version(package))
assert torch.cuda.is_available(), '설치 뒤 GPU를 다시 확인하세요.'
""")
    markdown("## 5. Hugging Face 읽기 토큰 입력\n왼쪽 열쇠 모양 **보안 비밀/Secrets**에 `HF_TOKEN`을 만들고 노트북 액세스를 켜면 사용합니다. 없으면 비밀번호형 입력창이 나옵니다. 승인받은 계정의 읽기 토큰을 넣으세요. **코드·주석·출력·채팅에 붙이지 마세요.** 토큰은 로그인 파일로 저장하거나 내보내지 않습니다.")
    code("""from getpass import getpass
from google.colab import userdata
try:
    task_token = userdata.get('HF_TOKEN')
except Exception:
    task_token = getpass('Hugging Face read token (화면에 표시되지 않음): ')
assert task_token and task_token.startswith('hf_'), '유효한 읽기 토큰이 필요합니다.'
os.environ['HF_TOKEN'] = task_token
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
del task_token
print('토큰을 메모리에 설정했습니다. 값은 출력하지 않습니다.')
""")
    markdown("## 6. 공식 모델 다운로드·데이터 검증\n이미 맥북에 받은 모델을 업로드하지 않고, 승인된 공식 저장소의 **동일 revision**을 Colab 임시 디스크에 받습니다. 원본 가중치 체크섬도 비교합니다. `train_count=2450`, `validation_count=150`, `padding_length=640`을 확인하세요. Drive에는 모델 원본을 복제하지 않습니다.")
    code("""MODEL_DIR = pathlib.Path('/content/handson_llama_3_2_1b')
subprocess.run([sys.executable, str(TASK / 'train_cuda.py'), 'prepare', '--model-dir', str(MODEL_DIR)], check=True)
""")
    markdown("## 7. 새 학습 또는 이전 학습 이어하기 선택\n처음에는 `RESUME_RUN`을 빈 문자열로 둡니다. 재접속이라면 Drive에 저장된 `train_...` 폴더명을 입력하세요. 기존 Mac의 MPS 실패 폴더는 넣지 않습니다. 이 셀을 다시 눌러 새 폴더를 만들지 말고, 동일 세션에서는 8/9번 셀만 재실행하세요.")
    code("""RESUME_RUN = ''  # 재접속 때만 예: 'train_20261026T020000Z_ab12cd'
import datetime, uuid
if RESUME_RUN:
    RUN_DIR = (DRIVE_RUN_ROOT / RESUME_RUN).resolve()
    assert RUN_DIR.parent == DRIVE_RUN_ROOT.resolve() and RUN_DIR.is_dir(), 'Drive의 실제 학습 폴더명을 확인하세요.'
else:
    task_label = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    RUN_DIR = DRIVE_RUN_ROOT / ('train_' + task_label + '_' + uuid.uuid4().hex[:6])
print('이 이름을 메모하세요:', RUN_DIR.name)
print('전체 경로:', RUN_DIR)
""")
    markdown("## 8. 먼저 실제 30 update 사전 검증\n전체 학습의 앞부분입니다. 통과하면 학습한 240건을 버리지 않고 저장한 지점부터 이어 갑니다. 30회 시험을 1 epoch 완료/성능 개선으로 보고하지 마세요. OOM, non-finite, 메모리 증가 경고가 나면 9번을 실행하지 말고 마지막 로그를 확인하세요. GPU 안전 제한을 해제하지 않습니다.")
    code("""subprocess.run([sys.executable, str(TASK / 'train_cuda.py'), 'train', '--model-dir', str(MODEL_DIR),
                '--run-dir', str(RUN_DIR), '--preflight'], check=True)
if (RUN_DIR / 'preflight_pass.json').exists():
    task_check = json.loads((RUN_DIR / 'preflight_pass.json').read_text())
    print('30회 사전 검증 통과:', task_check['tested_updates_this_invocation'], 'updates')
""")
    markdown("## 9. 확인 후 나머지 학습 이어가기\n8번이 통과한 뒤 직접 ▶를 누르세요. 합계 307 update / 2,450건 1회 학습이며, 마지막에 개발용 150건의 loss만 확인합니다. 개발용 문장으로 역전파하지 않습니다. 5 update마다 Drive에 저장합니다. 중간 중단 뒤 같은 폴더로 이 셀을 다시 실행하면 마지막 저장 지점에서 이어갑니다.")
    code("""assert (RUN_DIR / 'preflight_pass.json').exists(), '먼저 8번을 통과해야 합니다.'
subprocess.run([sys.executable, str(TASK / 'train_cuda.py'), 'train', '--model-dir', str(MODEL_DIR),
                '--run-dir', str(RUN_DIR), '--continue'], check=True)
task_status = json.loads((RUN_DIR / 'status.json').read_text())
print(json.dumps(task_status, ensure_ascii=False, indent=2))
assert task_status['status'] == 'complete'
""")
    markdown("## 10. 완료한 어댑터 ZIP 내려받기\n원본 모델·optimizer·토큰·데이터는 내보내지 않고 작은 LoRA 어댑터와 검증 메타데이터만 받습니다. 같은 내보내기 원본은 Drive 학습 폴더에도 남습니다. 다운로드한 파일 이름은 `HandsOn_Llama_LoRA_result.zip`입니다.")
    code("""subprocess.run([sys.executable, str(TASK / 'train_cuda.py'), 'export', '--run-dir', str(RUN_DIR)], check=True)
task_export = json.loads((RUN_DIR / 'latest_export.json').read_text())
drive_export = RUN_DIR / task_export['path']
assert hashlib.sha256(drive_export.read_bytes()).hexdigest() == task_export['sha256']
download_zip = pathlib.Path('/content/HandsOn_Llama_LoRA_result.zip')
shutil.copy2(drive_export, download_zip)
files.download(str(download_zip))
print('Drive에도 보관됨:', drive_export)
""")
    markdown("""## 11. 맥북에서 기존과 같은 조건으로 평가

현재 프로젝트 폴더 터미널에서:

```bash
bash hands_on_llama_baseline/run.sh colab-import --zip "~/Downloads/HandsOn_Llama_LoRA_result.zip"
bash hands_on_llama_baseline/run.sh colab-evaluate --suite 24
```

기존 `concise` zero-shot의 같은 개발 24문장과 비교합니다. 기존 67문장 결과를 덮어쓰거나 다시 평가하지 않습니다.
Colab 학습은 CUDA/BF16 또는 FP16이고, 비교용 생성 평가는 맥북의 기존 FP16 MPS 설정을 유지합니다.
학습·평가·앱 연동이 끝나도 Orange Pi 변환 및 실제 성능 검증은 별도 작업입니다.

**재접속**: 1~6 실행 → 7의 `RESUME_RUN`에 같은 Drive 폴더 입력 → 8(기존 통과 확인) → 9.
원래 GPU 종류·정밀도·패키지가 달라졌으면 안전을 위해 재개를 거부합니다. 오류를 무시하고 새 설정을 섞지 마세요.
세션이 끝나기 전 체크포인트/ZIP이 Drive에 있는지 확인하고, 끝나면 런타임을 연결 해제하세요.

자료: [Colab FAQ](https://research.google.com/colaboratory/faq.html),
[PEFT LoRA](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/lora),
[Hugging Face 토큰](https://huggingface.co/docs/hub/en/security-tokens),
[Llama logits_to_keep](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/llama).
""")
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "colab": {"name": "HandsOn_Llama_LoRA_Colab.ipynb", "provenance": []},
        "accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}}, "cells": [dict(cell, id=f"handson-{index:02d}") for index, cell in enumerate(cells)]}


def build():
    verify_prepared()
    manifest_before = digest(PREPARED / "manifest.json")
    sources = {"train_cuda.py": ROOT / "colab/train_cuda.py", "requirements.txt": ROOT / "colab/requirements.txt",
               "contract.py": ROOT / "contract.py", "data/train.jsonl": PREPARED / "train.jsonl",
               "data/validation.jsonl": PREPARED / "validation.jsonl", "data/system_prompt.txt": PREPARED / "system_prompt.txt",
               "data/original_lora_manifest.json": PREPARED / "manifest.json", "data/reason_codes.json": ROOT / "data/reason_codes.json"}
    values = {name: path.read_bytes() for name, path in sources.items()}
    for name, value in values.items():
        if re.search(rb"hf_[A-Za-z0-9]{20,}", value):
            raise ValueError("Possible token detected; refusing bundle: " + name)
    bundle_manifest = {"format": "hands-on-colab-upload-v1", "created_at": now(),
                       "local_data_manifest_sha256": manifest_before,
                       "files": {name: hashlib.sha256(value).hexdigest() for name, value in values.items()},
                       "train_count": 2450, "validation_count": 150, "fixed_evaluation_examples_included": 0,
                       "contains_credentials": False, "contains_base_weights": False,
                       "local_gpu_test_performed": False, "colab_gpu_test_performed": False}
    values["bundle_manifest.json"] = json.dumps(bundle_manifest, ensure_ascii=False, indent=2).encode()
    OUTPUT.mkdir(exist_ok=True)
    target = OUTPUT / "HandsOn_Colab_Upload.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in sorted(values.items()):
            archive.writestr("handson_colab/" + name, value)
    members = {"handson_colab/" + name for name in values}
    document = notebook(digest(target), members)
    write_json(OUTPUT / "HandsOn_Llama_LoRA_Colab.ipynb", document)
    if (ROOT / "COLAB_GUIDE.md").exists():
        (OUTPUT / "README_실행순서.md").write_bytes((ROOT / "COLAB_GUIDE.md").read_bytes())
    verify_prepared()
    verify_development()
    if digest(PREPARED / "manifest.json") != manifest_before:
        raise ValueError("Frozen dataset modified during packaging")
    report = {"created_at": now(), "archive": str(target), "bytes": target.stat().st_size,
              "sha256": digest(target), "members": sorted(members), "train_count": 2450, "development_count": 150,
              "protected_data_unchanged": True, "no_tokens_models_cache_venv_or_fixed_test_examples": True,
              "colab_gpu_training_executed": False}
    write_json(OUTPUT / "package_verification.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build()
