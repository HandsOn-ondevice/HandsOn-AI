"""Record local environment facts without installing or downloading anything."""
import argparse
import datetime as dt
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def inspect_environment():
    package_names=("sherpa_onnx","onnxruntime","torch","transformers","fastapi","uvicorn")
    packages={name:importlib.util.find_spec(name) is not None for name in package_names}
    files=[str(p.relative_to(ROOT)) for p in (ROOT/"models").rglob("*") if p.is_file()] if (ROOT/"models").exists() else []
    return {
        "checked_at":dt.datetime.now(dt.timezone.utc).isoformat(),
        "platform":{"system":platform.system(),"machine":platform.machine(),"python":platform.python_version(),"python_executable":sys.executable},
        "packages":packages,
        "commands":{name:bool(shutil.which(name)) for name in ("docker","ffmpeg","cmake","ollama")},
        "model_files_in_project_models":files,
        "maum_sample_code_provided":False,
        "components":{
            "stt":{"actual_inference":"not_tested","blocked_by":["마음AI 배포 음성 모델 미확보"]+([] if packages["sherpa_onnx"] else ["현재 Python에 sherpa_onnx 미설치"])},
            "llm":{"actual_inference":"not_tested","blocked_by":["마음AI 예제 서버 및 학습 모델 미확보","현재 PC는 RK3588 NPU 장치가 아님"]},
            "tts":{"actual_inference":"not_tested","blocked_by":["배포 TTS 모델 및 화자 설정 미확보"]+([] if packages["sherpa_onnx"] else ["현재 Python에 sherpa_onnx 미설치"])},
        },
        "available_now":["표준 라이브러리 HTTP 모의 서버","고정 평가 텍스트","규칙 기반 명령 해석 비교군","브라우저 녹음과 수동 텍스트 입력","모의 응답과 세션 상태 연결"],
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"results/environment_report.json")
    args=parser.parse_args()
    report=inspect_environment()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
