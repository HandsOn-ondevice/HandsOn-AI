"""Build separate v2 data/review files, upload ZIP and unexecuted Colab notebook."""
import ast
import collections
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import ROOT, digest, now, read_json, write_json
from build_colab_bundle import notebook as v1_notebook
from lora_data import PREPARED
from v2.prepare_v2 import DATA, verify_v2
from v2.diagnose_trainfit import V2, verify_preserved

OUTPUT = ROOT.parent / "HandsOn_Colab_v2_reviewed"


def diagnosis_markdown():
    pointer = read_json(V2 / "diagnostic_result.json")
    source = ROOT / pointer["path"]
    if digest(source / "summary.json") != pointer["summary_sha256"]:
        raise ValueError("Diagnostic summary changed")
    summary = read_json(source / "summary.json")
    cases = [json.loads(line) for line in (source / "details.jsonl").read_text(encoding="utf-8").splitlines()]
    core = [row for row in cases if row["category"].startswith(("session_control/", "step_control/"))]
    exceptions = [row for row in cases if row["expected"]["type"] != "command"]
    def counts(values):
        return f"명령·인자 {sum(row['action_match'] for row in values)}/{len(values)}, reason 포함 {sum(row['contract_match'] for row in values)}/{len(values)}"
    lines = ["# v1 학습 예문 적합도 진단과 v2 구성", "",
        "실제 v1 어댑터로 기존 학습에 사용된 90건을 생성 평가했다. 이것은 학습 적합도 진단이며 일반화 정확도/개발 평가/최종 성능이 아니다.", "",
        f"- 전체: {counts(cases)}. JSON 계약 유효 {summary['schema_valid_count']}/90.",
        f"- 기본 6명령: {counts(core)}.", f"- 부정·미완료·모호한 요청: {counts(exceptions)}.",
        "", "| 학습 예문 유형 | 개수 | 명령·인자 | reason 포함 |", "|---|---:|---:|---:|"]
    for category, row in summary["categories"].items():
        lines.append(f"| {category} | {row['count']} | {row['action_matched']} | {row['contract_matched']} |")
    lines += ["", "## 관찰과 해석", "",
        "- ‘선택한 … 작업은 시작하지 마’처럼 학습한 부정 문장도 시작 명령으로 해석했다.",
        "- ‘… 그거 해줘’ 학습 예문 10건은 확인 질문을 생성하지 못했다.",
        "- 무동작을 맞혀도 not_done/negated/unsupported_device 사유를 혼동한 사례가 있었다.",
        "- 따라서 새 표현 일반화만의 문제는 아니다. 예외 분류의 학습 적합도 자체가 약하다. 학습 비중·데이터 다양성 보완의 근거지만, 특정 원인 하나를 확정한 실험은 아니다.",
        "- 이 90건은 미리 고정한 층화 표본이다. 전체 2450건을 진단한 것은 아니다. 예외는 not_done/negated/ambiguous_action만 포함한다.",
        "", "## v2 실험 설계", "",
        "- 기존 학습 2450건은 그대로 포함하고 신규 900건을 추가해 고유 학습 문장은 3350건이다.",
        "- 추가: 미완료 200, 부정 200, 모호 요청 200, 기본 6명령 대조 예문 각 50건(총300).",
        "- 신규 문장틀 180개 × 상황 5개다. Codex가 문장·상황·정답을 검토하고 60개 문장을 수정한 검수본 r1이다. 실제 작업자 음성 데이터는 아니다.",
        "- 새 보강에는 부정 표현이 들어가도 최종 요청은 명령인 반례도 포함해 ‘안/말고가 있으면 무조건 무동작’으로 외우지 않게 했다.",
        "- 무동작/확인 질문을 반복 노출해 command 2580회, no_op 1290회, clarification 1290회로 구성했다. 총5160회/645update이며 5160개의 고유 문장이 아니다.",
        "- 원본3350건을 모두 최소 한 번 포함한다. 평가·개발 예문을 샘플링으로 끌어오지 않는다.",
        "- 공식 원본에서 새 LoRA로 학습한다. v1 어댑터를 이어 학습하거나 원본 가중치를 덮어쓰지 않는다.",
        "- v1과 비교할 때 데이터와 노출 비율/학습량이 함께 바뀐 실험임을 명시한다. 개선된다면 데이터만의 독립 효과라고 주장하지 않는다.",
        "- 개발150·고정평가180은 계속 학습에서 제외하며 기존 결과는 보존한다. 같은 개발24/150으로 비교하되 최종 일반화 성능으로 보고하지 않는다.",
        "", "## 보존·누출 검사", "",
        "- v1 기존 모델/데이터/평가결과/업로드파일의 사전 SHA-256 목록을 생성했고, 생성 후 다시 비교했다.",
        "- ID·정규화 문장·개발 문장틀 그룹 겹침이 없어야 한다. 신규 문장은 개발 문장틀의 공통 종결구 재사용도 검사했다.",
        "- 위 검사는 의미상 독립성을 완전히 증명하지 않는다. 고정 평가의 정답/문장 원문은 v2 ZIP에 넣지 않는다.",
        "", f"진단 원문: `{source.relative_to(ROOT.parent)}`", ""]
    return "\n".join(lines)


def make_notebook(archive_sha, members):
    notebook = v1_notebook(archive_sha, members)
    replacements = [
        ("HandsOn_Colab_Upload.zip", "HandsOn_Colab_v2_Upload.zip"),
        ("`HandsOn_Colab`", "`HandsOn_Colab_v2_reviewed`"),
        ("HandsOn_Training", "HandsOn_Training_v2_reviewed_r1"),
        ("HandsOn_Llama_LoRA_result.zip", "HandsOn_Llama_LoRA_v2_result.zip"),
        ("colab-import", "v2-import"), ("colab-evaluate", "v2-evaluate"),
        ("307 update", "645 update"),
    ]
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        for old, new in replacements:
            source = source.replace(old, new)
        if cell["cell_type"] == "code":
            source = source.replace("'--preflight'", "'--preflight', '--reviewed-supplement'")
            source = source.replace("'--continue'", "'--continue', '--reviewed-supplement'")
            if "RESUME_RUN = ''" in source:
                source = ("task_review = json.loads((TASK / 'data/review_report.json').read_text())\n"
                          "assert task_review['status'] == 'reviewed' and task_review['revision'] == 'v2-reviewed-r1'\n"
                          "print('검수본 확인:', task_review['revision'], '| 문장 수정:', task_review['changed_utterances'], '건')\n" + source)
            ast.parse(source)
        if source.startswith("# HandsOn ·"):
            source = """# HandsOn v2 검수본 r1 · 예외 발화 보강 + 균형 노출 LoRA

v1 학습 예문 90건을 실제 진단했다. 기본 6명령은44/48건, 예외30건은 명령·인자4/30건(reason포함2/30건)이었다.
이는 **학습 적합도 진단**이지 일반화 정확도가 아니다. 진단 상세는 같은 폴더의 `DIAGNOSIS_AND_V2_PLAN.md`를 참고한다.

- 고유 학습3350건 = 기존2450 + 새900. 개발150은 검증 전용, 고정평가는 업로드에 포함하지 않는다.
- 일반 명령/무동작/확인 질문 노출50:25:25. 반복 포함5160회, 645update. 5160개 고유 발화가 아니다.
- 공식 원본에서 새 LoRA로 시작하며 v1 어댑터는 업로드하거나 이어 학습하지 않는다.
- Codex가 보강 900건의 문장틀·상황·정답을 검토하고 60개 문장을 수정했다. 7번 셀에서 검수본 r1을 자동 확인한다.
- 실제 작업자 음성 검증은 별도다. 수정 내역은 같은 폴더의 `검수결과.md`에 있다.
- v2는 아직 Colab GPU에서 실행하지 않았다. T4를 선택하고 30회 사전 검증부터 실행한다.
- **노트북 먼저 업로드 → 3번 셀에서 같은 폴더의 v2 ZIP 업로드. 모두 실행을 누르지 않는다.**
"""
        if source.startswith("## 6."):
            source = "## 6. 동일 revision 다운로드·v2 데이터 검증\n공식 모델과 토크나이저는 기존 것과 동일하다. 고유학습3350, 검증150, padding640을 확인한다. 학습 계획은 반복 포함5160회이며 별도 training_plan.json으로 검증한다. Mac 가상환경이나 모델 원본을 업로드하지 않는다."
        if source.startswith("## 7."):
            source = "## 7. 검수본 r1 확인·학습 폴더 선택\n검수 결과를 자동 확인하므로 확인 변수를 수동 변경할 필요가 없다. 첫 학습에서는 RESUME_RUN = ''를 그대로 둔다. 표시되는 train_... 폴더명을 메모한다. 재접속할 때만 같은 검수본으로 시작한 폴더명을 넣는다. 같은 세션에서 이 셀을 다시 실행하면 새 폴더가 생길 수 있으므로 8/9번만 재실행한다."
        if source.startswith("## 8."):
            source = "## 8. v2 첫 30 update 사전 검증\n전체5160회 노출 중 첫 구간이다. 통과 후 동일 저장 지점에서 이어간다. 반복 샘플링이므로 첫240회 노출이 240개 고유 문장이라는 뜻은 아니다. OOM/non-finite/메모리 여유 부족이면 9번으로 넘어가지 않는다."
        if source.startswith("## 9."):
            source = "## 9. 나머지 v2 학습 이어가기\n30회 통과 확인 후 직접 실행한다. 고유3350건의 균형 노출 계획5160회/645update를 끝낸다. 5회마다 별도 v2 Drive 폴더에 저장한다. 마지막 개발150건은 역전파 없이 loss만 계산한다. 완료 후에도 개발 평가로 실제 개선 여부를 확인해야 한다."
        if source.startswith("## 11."):
            source = source.replace("bash hands_on_llama_baseline/run.sh v2-evaluate --suite 24\n", "bash hands_on_llama_baseline/run.sh v2-evaluate --suite 24\nbash hands_on_llama_baseline/run.sh v2-evaluate --suite 150\n")
            source += "\n\nv2 결과는 v1의 같은 개발24/150 결과와 비교한다. 24와150 점수를 서로 독립 시험처럼 합산하지 않는다. 고정평가는 계속 남겨둔다. v2 개선은 아직 확인되지 않았으며 데이터 보강과 노출 비율이 함께 바뀐 실험이다.\n"
        cell["source"] = source.splitlines(keepends=True)
    notebook["metadata"]["colab"]["name"] = "HandsOn_Llama_LoRA_v2_Colab.ipynb"
    notebook["metadata"]["hands_on_data_revision"] = "v2-reviewed-r1"
    return notebook


def build():
    manifest = verify_v2()
    values = {"train_cuda.py": (V2 / "train_cuda.py").read_bytes(),
              "bundle_checks.py": (V2 / "bundle_checks.py").read_bytes(),
              "requirements.txt": (ROOT / "colab/requirements.txt").read_bytes(),
              "contract.py": (ROOT / "contract.py").read_bytes(),
              "data/original_lora_manifest.json": (PREPARED / "manifest.json").read_bytes(),
              "data/reason_codes.json": (ROOT / "data/reason_codes.json").read_bytes()}
    for path in DATA.iterdir():
        if path.is_file():
            values["data/" + path.name] = path.read_bytes()
    for name, value in values.items():
        if re.search(rb"hf_[A-Za-z0-9]{20,}", value):
            raise ValueError("Possible credential in bundle: " + name)
    bundle = {"format": "hands-on-colab-upload-v2", "created_at": now(),
              "data_revision": manifest["revision"], "semantic_review_status": "reviewed",
              "local_data_manifest_sha256": digest(PREPARED / "manifest.json"),
              "v2_data_manifest_sha256": digest(DATA / "manifest.json"),
              "files": {name: hashlib.sha256(value).hexdigest() for name, value in values.items()},
              "unique_training_count": 3350, "training_exposures": 5160, "validation_count": 150,
              "fixed_evaluation_examples_included": 0, "v2_gpu_training_executed": False}
    values["bundle_manifest.json"] = json.dumps(bundle, ensure_ascii=False, indent=2).encode()
    OUTPUT.mkdir(exist_ok=True)
    target = OUTPUT / "HandsOn_Colab_v2_Upload.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in sorted(values.items()):
            archive.writestr("handson_colab/" + name, value)
    members = {"handson_colab/" + name for name in values}
    document = make_notebook(digest(target), members)
    write_json(OUTPUT / "HandsOn_Llama_LoRA_v2_Colab.ipynb", document)
    (OUTPUT / "supplement_review.csv").write_bytes((DATA / "supplement_review.csv").read_bytes())
    (OUTPUT / "DIAGNOSIS_AND_V2_PLAN.md").write_text(diagnosis_markdown(), encoding="utf-8")
    report = read_json(DATA / "review_report.json")
    lines = ["# HandsOn v2 검수 결과 · r1", "", "검토: Codex. 보강 900건(180개 문장틀 × 5개 상황)의 문장·맥락·정답을 확인했습니다.",
             "60개 문장을 수정했고 정답 JSON은 유지했습니다. 기존 학습 2,450건과 개발 150건은 바이트 단위로 같습니다.",
             "개발 150건은 검증 전용이며 학습 샘플링에서 제외됩니다. 고정 평가 180건은 학습 및 업로드 ZIP에서 제외됩니다.",
             "합성 텍스트 검수 결과이며 실제 음성·현장 사용자 평가 결과는 아닙니다.", "", "## 수정 유형", ""]
    lines += [f"- {key}: {value}건" for key, value in report["categories"].items()]
    lines += ["", "## 판단 기준", "", "- 완료 기록 취소를 부정하는 문장은 실제 직전 완료 단계명을 사용합니다.",
              "- 단순 미완료 보고에는 과거 완료 보고 철회 표현을 섞지 않습니다.",
              "- 완료 접수 요청은 complete, 조건 검증만 요청하는 발화는 validate_current_step으로 구분합니다. 실제 완료 확정은 실행 계층의 기준 검증을 거칩니다.",
              "- 부정어가 있어도 마지막 명시적 요청이 재개·반복 등이면 해당 명령을 유지합니다.",
              "- 이전 대화에서 동작을 특정할 수 없는 모호한 요청은 확인 질문을 반환합니다.",
              "", "## 전체 수정 내역", "", "| ID | 수정 전 | 수정 후 |", "|---|---|---|"]
    lines += [f"| {row['id']} | {row['before']} | {row['after']} |" for row in report["changes"]]
    (OUTPUT / "검수결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if (V2 / "GUIDE.md").exists():
        (OUTPUT / "README_실행순서.md").write_bytes((V2 / "GUIDE.md").read_bytes())
    verify_preserved()
    write_json(OUTPUT / "package_verification.json", {"created_at": now(), "sha256": digest(target),
               "bytes": target.stat().st_size, "members": sorted(members), "unique_training": 3350,
               "exposures": 5160, "development_excluded_from_training": 150, "fixed_evaluation_excluded": 180,
               "v1_preserved": True, "v2_gpu_training_executed": False})
    print("v2 notebook + ZIP:", OUTPUT)


if __name__ == "__main__":
    build()
