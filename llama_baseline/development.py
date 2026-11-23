"""Compare frozen prompts on training-derived development inputs, not the 67-case test."""
import argparse
import json
import sys
from pathlib import Path

from baseline import LlamaBackend, ROOT, RESULTS, build_messages, digest, evaluate_cases, make_run_folder, now, read_json, safe_error, write_json
from prepare_development import DEV, NAMES, verify_development

PROFILES = ("original", "concise", "concise_8shot")


def examples_messages(examples):
    messages = []
    for example in examples:
        messages.extend([
            {"role": "user", "content": json.dumps({"context": example["context"], "utterance": example["text"]}, ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(example["expected"], ensure_ascii=False, separators=(",", ":"))},
        ])
    return messages


class WithExamples:
    """Insert training examples only; the current development gold never reaches the backend."""
    def __init__(self, backend, examples):
        self.backend = backend
        self.messages = examples_messages(examples)

    def generate(self, messages):
        assert len(messages) == 2 and messages[0]["role"] == "system" and messages[1]["role"] == "user"
        return self.backend.generate([messages[0], *self.messages, messages[1]])


def profile_inputs(profile, examples):
    path = DEV / ("original_system_prompt.txt" if profile == "original" else "concise_system_prompt.txt")
    return path.read_text(encoding="utf-8"), examples if profile == "concise_8shot" else []


def summary_row(profile, summary):
    return {"profile": profile, "complete": summary["complete"], "count": summary["evaluated_count"],
            "schema_valid": summary["schema_valid_count"], "action_matches": summary["action_match_count"],
            "contract_matches": summary["contract_match_count"], "output_limit_hits": summary["truncated_output_count"],
            "median_ms": summary["text_inference_median_ms"], "p95_ms": summary["text_inference_p95_ms"]}


def write_comparison(output, metadata, comparisons):
    write_json(output / "comparison.json", {**metadata, "results": comparisons})
    lines = ["# Llama 3.2 1B · 개발용 지시문 비교", "", "학습 분할에서 분리한 개발용 결과다. 기존 67문장 평가 점수와 직접 비교하지 않는다. 모델 추가 학습은 하지 않았다.", "",
             "| 조건 | 처리 | 형식 유효 | 명령·인자 일치 | reason 포함 일치 | 출력 상한 도달 | 중앙값 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in comparisons:
        latency = f"{row['median_ms']/1000:.2f}초" if row["median_ms"] is not None else "-"
        lines.append(f"| {row['profile']} | {row['count']} | {row['schema_valid']} | {row['action_matches']} | {row['contract_matches']} | {row['output_limit_hits']} | {latency} |")
    lines += ["", "- original: 기존 한국어 지시문, 예시 없음. 동일 개발 문장에 대한 비교용 대조군.",
              "- concise: 간결한 영어 지시문, 예시 없음. 입력 발화는 한국어 그대로.",
              "- concise_8shot: 같은 간결한 지시문 + 잔여 학습 데이터의 JSON 입출력 예시 8개.",
              "- 세 조건의 모델·개발 문장·192토큰 기본 출력 상한·정밀도·생성 방식은 동일하다. 단, 예시는 입력 길이와 처리 비용을 늘린다.",
              "- 예시 기반 추론은 모델 가중치를 바꾸는 추가 학습과 다르다. 예시 8개는 시험 문장·문장 틀과 분리돼 있다.",
              "- 초기 24건은 시작·완료·반복·직전 완료 취소·일시정지·재개 각 3건, 부정·미완료 3건, 모호한 발화 3건이다.",
              "- 예외 범위는 not_done·negated·ambiguous_action이다. 모든 모호한 취소나 전체 기능의 성능을 나타내지 않는다.",
              "- 채점은 기존과 동일한 엄격한 JSON 검사다. 잘못된 출력은 수정·재질문·규칙 대체하지 않는다.",
              "- 첫 요청 지연시간을 포함하며 STT·TTS·실기기 센서 성능은 측정하지 않았다.",
              "- 모델 가중치·상태는 요청 사이에 변경하지 않는다. 하드웨어 캐시나 시스템 부하에 의한 순서 효과는 남을 수 있다.",
              "- complete=false인 조건은 전체 비교로 해석하지 않는다. 기존 67문장 입력·프롬프트·결과의 해시를 실행 전후 확인한다.", ""]
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--limit", type=int, help="Quick smoke only; the first 8 span all eight categories")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--check-only", action="store_true", help="Verify separation and count model tokens without inference")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 24:
        parser.error("limit must be 1~24")
    if not 1 <= args.max_new_tokens <= 1024:
        parser.error("max-new-tokens must be 1~1024")
    if len(set(args.profiles)) != len(args.profiles):
        parser.error("duplicate profiles")
    try:
        manifest = verify_development()
        cases = read_json(DEV / "development_24.json")["cases"]
        if args.limit:
            cases = cases[:args.limit]
        examples = read_json(DEV / "examples_8.json")["cases"]
        if {case["template_group"] for case in cases} & {case["template_group"] for case in examples}:
            raise ValueError("Few-shot/development template leakage")
        if args.check_only:
            from transformers import AutoTokenizer
            from baseline import MODEL_DIR
            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
            counts = {}
            for profile in args.profiles:
                system, shots = profile_inputs(profile, examples)
                adapter = WithExamples(None, shots)
                sizes = [len(tokenizer.apply_chat_template([
                    {"role": "system", "content": system}, *adapter.messages,
                    build_messages(case["text"], case["context"], system)[1]], add_generation_prompt=True)) for case in cases]
                counts[profile] = {"case_count": len(cases), "examples": len(shots), "min_input_tokens": min(sizes), "max_input_tokens": max(sizes)}
                if max(sizes) > 4096:
                    raise ValueError("Input token limit exceeded: " + profile)
            print(json.dumps({"status": "verified", "inference_performed": False, "tokens": counts}, ensure_ascii=False, indent=2))
            return 0
        backend = LlamaBackend(args.device, args.max_new_tokens)
        output = make_run_folder("llama_development_compare")
        reasons = read_json(ROOT / "data/reason_codes.json")
        metadata = {"started_at": now(), "use": "development_only_not_final_test", "source": "training_split",
                    "backend": backend.metadata(), "split_manifest_sha256": digest(DEV / "manifest.json"),
                    "case_file_sha256": digest(DEV / "development_24.json"), "source_training_count": manifest["source_command_training_count"],
                    "remaining_training_count": manifest["remaining_training_count"], "reserved_development_count": manifest["reserved_development_count"],
                    "profiles": args.profiles, "development_case_ids": [case["case_id"] for case in cases],
                    "subset_only": bool(args.limit and args.limit < 24), "training_performed": False,
                    "fixed_67_re_evaluated": False, "model_loaded_once": True}
        write_json(output / "experiment_config.json", metadata)
        comparisons = []
        for profile in args.profiles:
            verify_development()
            system, shots = profile_inputs(profile, examples)
            folder = output / profile
            folder.mkdir(exist_ok=False)
            (folder / "system_prompt.txt").write_text(system, encoding="utf-8")
            write_json(folder / "few_shot_examples.json", shots)
            run_metadata = {**metadata, "profile": profile, "few_shot_examples": len(shots),
                            "prompt_sha256": digest(folder / "system_prompt.txt"), "example_ids": [shot["case_id"] for shot in shots]}
            write_json(folder / "run_config.json", run_metadata)
            print("\nPROFILE:", profile, flush=True)
            summary = evaluate_cases(cases, system, reasons, WithExamples(backend, shots), folder, run_metadata)
            comparisons.append(summary_row(profile, summary))
            write_comparison(output, metadata, comparisons)
            if not summary["complete"]:
                print("Stopped on incomplete profile; earlier profile results are preserved.", file=sys.stderr)
                break
        verify_development()
        metadata["protected_baseline_hashes_unchanged"] = True
        write_comparison(output, metadata, comparisons)
        print("Development comparison:", output / "comparison.md", flush=True)
        return 0 if len(comparisons) == len(args.profiles) and all(row["complete"] for row in comparisons) else 2
    except KeyboardInterrupt:
        print("Interrupted; completed profile outputs are preserved.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(safe_error(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
