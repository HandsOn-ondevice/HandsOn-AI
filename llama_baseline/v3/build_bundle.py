"""Build v3-only notebook, portable ZIP and review documentation using proven v2 runtime."""
import ast
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, digest, now, write_json, read_json
from build_colab_bundle import notebook
from lora_data import PREPARED, read_jsonl
from v3.prepare_v3 import DATA, V3, verify_v3, verify_preserved

OUTPUT = ROOT.parent / "HandsOn_Colab_v3_reviewed"


def new_file(path, content):
    value = content.encode() if isinstance(content, str) else content
    if path.exists():
        if path.read_bytes() != value: raise ValueError("Refusing to replace existing artifact: " + str(path))
        return
    path.write_bytes(value)


def runtime_sources():
    trainer = (ROOT / "v2/train_cuda.py").read_text()
    local = (ROOT / "v2/local.py").read_text()
    for old, new in (("v2", "v3"), ("3350", "3590"), ("5160", "5512"), ("645", "689")):
        trainer = trainer.replace(old, new)
        local = local.replace(old, new)
    local = local.replace("bash hands_on_llama_baseline/run.sh v3-evaluate", "bash hands_on_llama_baseline/v3/run.sh evaluate")
    ast.parse(trainer); ast.parse(local)
    new_file(V3 / "train_cuda.py", trainer)
    new_file(V3 / "local.py", local)
    return trainer, local


def make_notebook(sha, members):
    doc = notebook(sha, members)
    for c in doc["cells"]:
        s = "".join(c["source"])
        for old, new in (("HandsOn_Colab_Upload.zip", "HandsOn_Colab_v3_Upload.zip"),
                         ("HandsOn_Colab`", "HandsOn_Colab_v3_reviewed`"),
                         ("HandsOn_Training", "HandsOn_Training_v3_reviewed_r1"),
                         ("HandsOn_Llama_LoRA_result.zip", "HandsOn_Llama_LoRA_v3_result.zip"),
                         ("bash hands_on_llama_baseline/run.sh colab-import", "bash hands_on_llama_baseline/v3/run.sh import"),
                         ("bash hands_on_llama_baseline/run.sh colab-evaluate", "bash hands_on_llama_baseline/v3/run.sh evaluate")):
            s = s.replace(old, new)
        if c["cell_type"] == "code":
            s = s.replace("'--preflight'", "'--preflight', '--reviewed-supplement'")
            s = s.replace("'--continue'", "'--continue', '--reviewed-supplement'")
            if "RESUME_RUN = ''" in s:
                s = "task_review = json.loads((TASK / 'data/review_report.json').read_text())\nassert task_review['revision'] == 'v3-reviewed-r1' and task_review['status'] == 'reviewed'\nprint('v3 검수본:', task_review['row_count'], '보강 문장')\n" + s
            ast.parse(s)
        if s.startswith("# HandsOn ·"):
            s = """# HandsOn v3 검수본 r1 · 혼동 명령 대조 학습

기존 간결한 프롬프트 유지. 고유 학습 **3,590건 = 기존 v2 3,350 + 보강 240**.
60개 대조 문장틀 쌍을 2개 상황에 적용했다. 240개의 독립 문장틀이나 실제 녹음 자료라는 뜻은 아니다.
개발150은 검증 loss 전용으로만 포함하고 역전파하지 않는다. 고정 평가 예문은 ZIP에 없다.

기존과 같은 50:25:25 노출 정책으로 **5,512회 / 689 update**. 공식 원본에서 새 LoRA를 시작한다.
v1/v2 어댑터를 업로드하거나 이어 학습하지 않는다. 기존 결과는 별도 보존한다.
데이터와 총 학습량이 함께 변하므로 데이터만의 독립 효과라고 주장하지 않는다.

**이 v3 노트북은 아직 실제 Colab GPU에서 실행되지 않았다.** 로컬 데이터·패키지 검사와 실제 GPU 학습은 다르다.
T4 등 NVIDIA GPU를 선택하고 노트북을 먼저 업로드한 뒤 3번 셀에서 v3 ZIP을 고른다.
각 셀의 ▶를 순서대로 누르고 30 update 사전 검증 통과 전에는 전체 학습으로 넘어가지 않는다.
"""
        if s.startswith("## 6."):
            s = "## 6. 공식 모델 및 v3 데이터 검증\n동일 revision을 Colab 임시 디스크에 다운로드한다. train_count=3590, validation_count=150, padding_length=640을 확인한다. 데이터·프롬프트·모델 해시를 검사하며 입력을 잘라서 통과시키지 않는다."
        if s.startswith("## 8."):
            s = "## 8. 실제 GPU에서 첫 30 update 사전 검증\n전체 689 update의 첫 구간이다. 240회 노출이지만 반복 샘플링으로 240개 고유 문장을 뜻하지 않는다. 통과하면 동일 체크포인트에서 이어간다. OOM·non-finite·메모리 경고가 있으면 9번을 실행하지 않는다."
        if s.startswith("## 9."):
            s = "## 9. 나머지 학습 이어가기\n8번 통과 후 실행. 총 5512회 노출 / 689 update까지 진행하고 5 update마다 v3 전용 Drive 폴더에 저장한다. 마지막 개발150은 loss만 계산하며 역전파하지 않는다. 성능 개선은 이후 생성 평가로 확인한다."
        if s.startswith("## 11."):
            s = s.replace("--suite 24\n", "--suite 24\nbash hands_on_llama_baseline/v3/run.sh evaluate --suite 150\n")
            s += "\n반드시 v3의 같은 개발24/150을 기존 v2 결과와 비교한다. 24는150의 부분집합이다. 최종 후보 확정 전에는 고정 평가를 반복하지 않는다.\n"
        c["source"] = s.splitlines(keepends=True)
    doc["metadata"]["colab"]["name"] = "HandsOn_Llama_LoRA_v3_Colab.ipynb"
    doc["metadata"]["hands_on_data_revision"] = "v3-reviewed-r1"
    return doc


def main():
    manifest = verify_v3()
    runtime_sources()
    OUTPUT.mkdir(exist_ok=True)
    values = {"train_cuda.py": (V3 / "train_cuda.py").read_bytes(), "bundle_checks.py": (V3 / "bundle_checks.py").read_bytes(),
              "contract.py": (ROOT / "contract.py").read_bytes(), "requirements.txt": (ROOT / "colab/requirements.txt").read_bytes(),
              "data/original_lora_manifest.json": (PREPARED / "manifest.json").read_bytes(),
              "data/reason_codes.json": (ROOT / "data/reason_codes.json").read_bytes()}
    for p in DATA.iterdir():
        if p.is_file(): values["data/" + p.name] = p.read_bytes()
    for name, value in values.items():
        if re.search(rb"hf_[A-Za-z0-9]{20,}", value): raise ValueError("Possible credential: " + name)
    bundle = {"format": "hands-on-colab-upload-v3", "created_at": manifest["created_at"],
              "local_data_manifest_sha256": digest(PREPARED / "manifest.json"),
              "v3_data_manifest_sha256": digest(DATA / "manifest.json"), "data_revision": "v3-reviewed-r1",
              "unique_training_count": 3590, "training_exposures": 5512, "validation_count": 150,
              "fixed_evaluation_examples_included": 0, "gpu_training_executed": False,
              "files": {n: hashlib.sha256(v).hexdigest() for n, v in values.items()}}
    values["bundle_manifest.json"] = json.dumps(bundle, ensure_ascii=False, indent=2).encode()
    archive_path = OUTPUT / "HandsOn_Colab_v3_Upload.zip"
    # Reproducible ZIP contents; use exclusive creation to protect any existing release.
    if not archive_path.exists():
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for n, v in sorted(values.items()):
                info = zipfile.ZipInfo("handson_colab/" + n, date_time=(2026, 10, 28, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, v)
    with zipfile.ZipFile(archive_path) as z:
        if set(z.namelist()) != {"handson_colab/"+n for n in values}: raise ValueError("Existing ZIP has different members")
        for n, v in values.items():
            if z.read("handson_colab/"+n) != v: raise ValueError("Existing ZIP differs; use a new revision")
    doc = make_notebook(digest(archive_path), {"handson_colab/"+n for n in values})
    new_file(OUTPUT / "HandsOn_Llama_LoRA_v3_Colab.ipynb", json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    new_file(OUTPUT / "보강데이터_240.jsonl", (DATA / "supplement_240.jsonl").read_bytes())
    rows = read_jsonl(DATA / "supplement_240.jsonl")
    lines = ["# v3 보강 예문 검수", "", "Codex가 240개 발화·문맥·정답 조합을 검토했습니다. 독립된 사람의 검수나 실제 음성 검증은 아닙니다.",
             "60개 문장틀 쌍 × 2개 상황 × 2개 정답 측면입니다. 모든 기존 3350건을 다시 사람처럼 재라벨링한 것은 아닙니다.", ""]
    for r in rows:
        u = json.loads(r["messages"][1]["content"]); a = json.loads(r["messages"][2]["content"])
        lines += ["## " + r["id"], "", u["utterance"], "", "정답: `" + json.dumps(a, ensure_ascii=False) + "`", "",
                  "문맥: `" + json.dumps(u["context"], ensure_ascii=False) + "`", "", "판단: " + r["review_rationale"], ""]
    new_file(OUTPUT / "보강예문_검수.md", "\n".join(lines))
    new_file(OUTPUT / "README_실행순서.md", (V3 / "GUIDE.md").read_bytes())
    verify_preserved()
    new_file(OUTPUT / "package_verification.json", json.dumps({"archive_sha256": digest(archive_path),
        "archive_bytes": archive_path.stat().st_size, "notebook_sha256": digest(OUTPUT / "HandsOn_Llama_LoRA_v3_Colab.ipynb"),
        "train": 3590, "supplement": 240, "validation_only": 150, "exposures": 5512, "updates": 689,
        "fixed_evaluation_included": False, "gpu_training_executed": False}, indent=2) + "\n")
    print("Created:", OUTPUT)


if __name__ == "__main__": main()
