"""Evaluate text intent parsing. Baseline scores are never maumAI accuracy."""
import argparse
import csv
import datetime as dt
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from core import RuleBaseline, validate_prediction

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=("baseline","http"),default="baseline")
    p.add_argument("--endpoint",default="http://127.0.0.1:8765/v1/command/interpret")
    p.add_argument("--cases",type=Path,default=ROOT/"data/evaluation_cases.json")
    p.add_argument("--output",type=Path,default=ROOT/"results/baseline_text")
    args=p.parse_args()
    cases=json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    baseline=RuleBaseline()
    rows=[]
    for case in cases:
        started=time.perf_counter()
        try:
            if args.backend=="baseline":
                actual=baseline.interpret(case["text"],case["context"])
                provenance="rule_baseline"
            else:
                request=urllib.request.Request(args.endpoint,data=json.dumps({"text":case["text"],"context":case["context"]},ensure_ascii=False).encode(),headers={"Content-Type":"application/json"},method="POST")
                with urllib.request.urlopen(request,timeout=20) as response:
                    result=json.loads(response.read(512_000))
                actual=result.get("prediction",result)
                provenance=result.get("backend","external_http_unverified")
            validate_prediction(actual)
            expected=case["expected"]
            checks={field:actual[field]==expected[field] for field in ("type","function","arguments","reason")}
            error=None
        except Exception as exc:
            actual=None;provenance="error";checks={field:False for field in ("type","function","arguments","reason")};error=type(exc).__name__+": "+str(exc)
        rows.append({"case_id":case["case_id"],"category":case["category"],"text":case["text"],"expected":case["expected"],"actual":actual,"backend":provenance,"schema_valid":error is None,**{key+"_match":value for key,value in checks.items()},"semantic_match":all(checks.values()),"text_roundtrip_ms":round((time.perf_counter()-started)*1000,3),"error":error})
    count=len(rows)
    match=sum(row["semantic_match"] for row in rows)
    timings=[row["text_roundtrip_ms"] for row in rows if row["schema_valid"]]
    names=sorted({row["backend"] for row in rows})
    baseline_only=all(name=="rule_baseline" for name in names)
    summary={
        "run_at":dt.datetime.now(dt.timezone.utc).isoformat(),"evaluation_kind":"text_intent_only",
        "count":count,"backend_names":names,"schema_valid":sum(r["schema_valid"] for r in rows),
        "semantic_matches":match,"semantic_match_rate":match/count if count else None,
        "per_field_rate":{field:sum(r[field+"_match"] for r in rows)/count for field in ("type","function","arguments","reason")},
        "median_text_roundtrip_ms":statistics.median(timings) if timings else None,
        "actual_maum_ai_evaluated":False if baseline_only else None,
        "actual_stt_evaluated":False,"actual_tts_evaluated":False,
        "interpretation":"규칙 비교군의 텍스트 결과이며 마음AI 모델 정확도 또는 음성 응답 지연이 아님" if baseline_only else "외부 서버의 텍스트 결과 / 실제 모델 출처 확인 및 STT TTS 시험 별도 필요",
        "categories":{category:{"total":len(group),"matched":sum(r["semantic_match"] for r in group)} for category in sorted({r["category"] for r in rows}) for group in [[r for r in rows if r["category"]==category]]},
    }
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (args.output/"details.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    with (args.output/"details.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        fields=["case_id","category","text","expected","actual","backend","schema_valid","semantic_match","text_roundtrip_ms","error"]
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore");writer.writeheader()
        for row in rows:
            writer.writerow({**row,"expected":json.dumps(row["expected"],ensure_ascii=False),"actual":json.dumps(row["actual"],ensure_ascii=False)})
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
