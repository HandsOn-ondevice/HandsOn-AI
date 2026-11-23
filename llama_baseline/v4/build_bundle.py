"""Build the v4 Colab notebook + upload ZIP from the proven v3 notebook. Never overwrites existing artifacts."""
import ast
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, digest, read_json
from lora_data import PREPARED, read_jsonl
from v4.prepare_v4 import DATA, V4, SUPPLEMENT, verify_v4

OUTPUT = ROOT.parent / "HandsOn_Colab_v4_reviewed"
V3_NOTEBOOK = ROOT.parent / "HandsOn_Colab_v3_reviewed/HandsOn_Llama_LoRA_v3_Colab.ipynb"


def new_file(path, content):
    value = content.encode() if isinstance(content, str) else content
    if path.exists():
        if path.read_bytes() != value: raise ValueError("Refusing to replace existing artifact: " + str(path))
        return
    path.write_bytes(value)


def sub(s, old, new, count=1):
    if s.count(old) != count: raise ValueError(f"Expected {count}x: {old[:60]!r}, found {s.count(old)}")
    return s.replace(old, new)


def make_notebook(manifest, zip_sha, members):
    doc = json.loads(V3_NOTEBOOK.read_text())
    n, e, u = manifest["unique_training_count"], manifest["training_exposures"], manifest["optimizer_updates"]
    for c in doc["cells"]:
        s = "".join(c["source"])
        if s.startswith("# HandsOn v3"):
            s = f"""# HandsOn v4 검수본 r1 · 핵심 동사 중심 보강 학습

간결한 프롬프트는 그대로다. 고유 학습 **{n:,}건 = 기존 v2 3,350 + 보강 {SUPPLEMENT}**.
보강 문장은 '확인·저장·기록·이전' 같은 방해 단어가 든 배경 문장에 요청 하나를 붙였다. 정답은 요청 동사로만 정한다.
v2가 적게 배운 시작·일시정지·완료·취소·반복·모호 요청을 늘렸다. 실제 녹음이나 사람 검수 자료는 아니다.
개발150은 검증 loss 전용이고 역전파하지 않는다. 고정 평가 예문은 ZIP에 없다.

50:25:25 노출 정책으로 **{e:,}회 / {u} update**. 공식 원본에서 새 LoRA를 시작한다.

**두 번 학습한다.** 7번 셀의 `LORA_TARGET`을
1. `'qv'`(v2와 같은 q/v 모듈)로 한 번,
2. `'all'`(모든 선형층)로 한 번 돌린다. 두 결과 ZIP 이름이 다르다.

**이 v4 노트북은 아직 실제 Colab GPU에서 실행되지 않았다.** T4 GPU를 고르고 노트북을 먼저 올린 뒤 3번 셀에서 v4 ZIP을 고른다.
셀은 ▶로 하나씩 순서대로 실행하고, 30 update 사전 검증을 통과하기 전에는 전체 학습으로 넘어가지 않는다.
"""
        elif s.startswith("## 11. 맥북에서"):
            s = """## 11. 맥북에서 같은 조건으로 평가

결과 ZIP 두 개(`HandsOn_Llama_LoRA_v4_qv_result.zip`, `HandsOn_Llama_LoRA_v4_all_result.zip`)를 받으면 Claude에게 알려 주세요.
Claude가 맥북에서 가져오기와 개발 24/150 평가를 실행합니다. 직접 할 때는 프로젝트 폴더 터미널에서:

```bash
bash hands_on_llama_baseline/v4/run.sh import --zip "$HOME/Downloads/HandsOn_Llama_LoRA_v4_qv_result.zip"
bash hands_on_llama_baseline/v4/run.sh evaluate --suite 150
```

v2 기준은 개발150 명령·인자 112/150, 사유 포함 96/150, 규격 140/150이다. 24는 150의 부분집합이다.
최종 후보를 정하기 전에는 고정 평가를 돌리지 않는다.

**재접속**: 1~6 실행 → 7에서 같은 `LORA_TARGET`과 Drive 폴더명을 `RESUME_RUN`에 입력 → 8(기존 통과 확인) → 9.
GPU 종류·정밀도·패키지·LoRA 대상이 달라지면 재개를 거부한다. 끝나면 런타임 연결을 해제한다.
"""
        else:
            for old, new in (("v3-reviewed-r1", "v4-reviewed-r1"), ("HandsOn_Colab_v3", "HandsOn_Colab_v4"),
                             ("HandsOn_Training_v3_reviewed_r1", "HandsOn_Training_v4_reviewed_r1"),
                             ("hands_on_llama_baseline/v3/", "hands_on_llama_baseline/v4/"),
                             ("3590", str(n)), ("5512", str(e)), ("689", str(u)), ("v3 ", "v4 "), ("v3 전용", "v4 전용"),
                             ("'v3 검수본:'", "'v4 검수본:'"), ("v3 데이터", "v4 데이터"), ("v3 ZIP", "v4 ZIP")):
                s = s.replace(old, new)
            s = re.sub(r"EXPECTED_ZIP_SHA256 = '[0-9a-f]{64}'", f"EXPECTED_ZIP_SHA256 = '{zip_sha}'", s)
            s = re.sub(r"EXPECTED_MEMBERS = \[[^\]]*\]", "EXPECTED_MEMBERS = " + repr(sorted(members)), s)
            if "RESUME_RUN = ''" in s:
                s = sub(s, "RESUME_RUN = ''", "LORA_TARGET = 'qv'  # 첫 번째 학습은 'qv', 두 번째 학습은 'all'\nassert LORA_TARGET in ('qv', 'all')\nprint('LoRA 대상:', LORA_TARGET)\nRESUME_RUN = ''")
                s = sub(s, "RUN_DIR = DRIVE_RUN_ROOT / ('train_' + task_label", "RUN_DIR = DRIVE_RUN_ROOT / ('train_' + LORA_TARGET + '_' + task_label")
            if "'--preflight', '--reviewed-supplement'" in s:
                s = sub(s, "'--preflight', '--reviewed-supplement']", "'--preflight', '--reviewed-supplement', '--lora-target', LORA_TARGET]")
            if "'--continue', '--reviewed-supplement'" in s:
                s = sub(s, "'--continue', '--reviewed-supplement']", "'--continue', '--reviewed-supplement', '--lora-target', LORA_TARGET]")
            s = s.replace("HandsOn_Llama_LoRA_v3_result.zip", "HandsOn_Llama_LoRA_v4_' + LORA_TARGET + '_result.zip"
                          if c["cell_type"] == "code" else "HandsOn_Llama_LoRA_v4_qv_result.zip`, `HandsOn_Llama_LoRA_v4_all_result.zip")
            if "train_" in s and "240회 노출" in s:
                s = s.replace("240회 노출이지만 반복 샘플링으로 240개 고유 문장을 뜻하지 않는다.", "30 update × 8 = 240회 노출이며 고유 문장 수를 뜻하지 않는다.")
            s = s.replace("240회 노출이지만 반복 샘플링으로 240개 고유 문장을 뜻하지 않는다.", "30 update × 8 = 240회 노출이며 고유 문장 수를 뜻하지 않는다.")
            if c["cell_type"] == "code": ast.parse(s)
        if "v3" in s: raise ValueError("Leftover v3 reference in notebook cell: " + s[:120])
        c["source"] = s.splitlines(keepends=True)
    doc["metadata"]["colab"]["name"] = "HandsOn_Llama_LoRA_v4_Colab.ipynb"
    doc["metadata"]["hands_on_data_revision"] = "v4-reviewed-r1"
    return doc


def main():
    manifest = verify_v4()
    OUTPUT.mkdir(exist_ok=True)
    values = {"train_cuda.py": (V4 / "train_cuda.py").read_bytes(), "bundle_checks.py": (V4 / "bundle_checks.py").read_bytes(),
              "contract.py": (ROOT / "contract.py").read_bytes(), "requirements.txt": (ROOT / "colab/requirements.txt").read_bytes(),
              "data/original_lora_manifest.json": (PREPARED / "manifest.json").read_bytes(),
              "data/reason_codes.json": (ROOT / "data/reason_codes.json").read_bytes()}
    for p in DATA.iterdir():
        if p.is_file(): values["data/" + p.name] = p.read_bytes()
    for name, value in values.items():
        if re.search(rb"hf_[A-Za-z0-9]{20,}", value): raise ValueError("Possible credential: " + name)
    bundle = {"format": "hands-on-colab-upload-v4", "created_at": manifest["created_at"],
              "local_data_manifest_sha256": digest(PREPARED / "manifest.json"),
              "v4_data_manifest_sha256": digest(DATA / "manifest.json"), "data_revision": "v4-reviewed-r1",
              "unique_training_count": manifest["unique_training_count"], "training_exposures": manifest["training_exposures"],
              "validation_count": 150, "fixed_evaluation_examples_included": 0, "gpu_training_executed": False,
              "files": {n: hashlib.sha256(v).hexdigest() for n, v in values.items()}}
    values["bundle_manifest.json"] = json.dumps(bundle, ensure_ascii=False, indent=2).encode()
    archive_path = OUTPUT / "HandsOn_Colab_v4_Upload.zip"
    if not archive_path.exists():
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for n, v in sorted(values.items()):
                info = zipfile.ZipInfo("handson_colab/" + n, date_time=(2026, 11, 18, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, v)
    with zipfile.ZipFile(archive_path) as z:
        if set(z.namelist()) != {"handson_colab/" + n for n in values}: raise ValueError("Existing ZIP has different members")
        for n, v in values.items():
            if z.read("handson_colab/" + n) != v: raise ValueError("Existing ZIP differs; use a new revision")
    doc = make_notebook(manifest, digest(archive_path), {"handson_colab/" + n for n in values})
    new_file(OUTPUT / "HandsOn_Llama_LoRA_v4_Colab.ipynb", json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    rows = read_jsonl(DATA / f"supplement_{SUPPLEMENT}.jsonl")
    lines = [f"# v4 보강 예문 {SUPPLEMENT}건", "", "Claude가 만든 합성 문장입니다. 독립된 사람 검수나 실제 음성 검증이 아닙니다.", ""]
    for r in rows:
        u = json.loads(r["messages"][1]["content"]); a = json.loads(r["messages"][2]["content"])
        lines += [f"- `{r['id']}` {u['utterance']} → `{a['function'] or a['type']}/{a['arguments'].get('action') or a['reason'] or ''}`"]
    new_file(OUTPUT / "보강예문_목록.md", "\n".join(lines) + "\n")
    new_file(OUTPUT / "package_verification.json", json.dumps({"archive_sha256": digest(archive_path),
        "archive_bytes": archive_path.stat().st_size, "notebook_sha256": digest(OUTPUT / "HandsOn_Llama_LoRA_v4_Colab.ipynb"),
        "train": manifest["unique_training_count"], "supplement": SUPPLEMENT, "validation_only": 150,
        "exposures": manifest["training_exposures"], "updates": manifest["optimizer_updates"],
        "lora_targets": ["qv", "all"], "fixed_evaluation_included": False, "gpu_training_executed": False}, indent=2) + "\n")
    print("Created:", OUTPUT)


if __name__ == "__main__": main()
