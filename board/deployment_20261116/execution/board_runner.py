"""CPU GGUF launcher and direct inference client. No training, rules or device actions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
PORT = 8770
STATE = HERE / "server_state.json"
LOGS = HERE.parents[1] / "results" / HERE.name
EXE = HERE.parents[1] / "toolchains/llama.cpp/build/bin/llama-server"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def request(path, body=None, timeout=180):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def complete(ids):
    if len(ids) > 4096:
        raise ValueError("Input exceeds 4096 tokens; no silent truncation")
    return request("/completion", {
        "prompt": ids, "n_predict": 192, "temperature": 0, "seed": 42,
        "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
        "top_k": 0, "top_p": 1.0, "min_p": 0.0, "cache_prompt": False,
        "ignore_eos": False, "return_tokens": True, "stream": False,
    })


def classify(raw):
    from contract import parse_prediction
    reasons = json.loads((HERE / "reason_codes.json").read_text())
    try:
        return {"schema_valid": True, "prediction": parse_prediction(raw, reasons)}
    except (ValueError, TypeError) as exc:
        return {"schema_valid": False, "schema_error": str(exc)}


def metrics(pid):
    status = {}
    try:
        for line in Path("/proc/%d/status" % pid).read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "Threads:")):
                key, value = line.split(":", 1)
                status[key] = value.strip()
    except OSError:
        pass
    temperatures = {}
    for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            temperatures[str(path)] = int(path.read_text()) / 1000
        except (OSError, ValueError):
            pass
    return {"process": status, "temperatures_celsius": temperatures}


def start(kind):
    model = HERE / "gguf" / ("handson-v2-%s.gguf" % kind)
    manifest = json.loads((HERE / "DEPLOYMENT_MANIFEST.json").read_text())
    expected = manifest["files"][str(model.relative_to(HERE))]["sha256"]
    if digest(model) != expected:
        raise RuntimeError("Model SHA256 mismatch")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", PORT))
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / ("server-%s-%s.log" % (kind, time.strftime("%Y%m%d-%H%M%S")))
    args = [str(EXE), "-m", str(model), "--host", "127.0.0.1", "--port", str(PORT),
            "--ctx-size", "5120", "--parallel", "1", "--n-predict", "192", "--temp", "0",
            "--threads", "4", "--threads-batch", "4", "--n-gpu-layers", "0", "--jinja",
            "--chat-template-file", str(HERE / "chat_template.jinja"),
            "--chat-template-kwargs", '{"date_string":"16 Nov 2026"}']
    capacities = {}
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpu_capacity"):
        try:
            capacities[int(path.parent.name[3:])] = int(path.read_text())
        except (OSError, ValueError):
            pass
    big = sorted(key for key, value in capacities.items() if value == max(capacities.values())) if capacities else []
    if len(big) >= 4 and Path("/usr/bin/taskset").exists():
        args = ["/usr/bin/taskset", "-c", ",".join(map(str, big))] + args
    with log.open("w") as output:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    state = {"pid": process.pid, "model": str(model), "kind": kind, "port": PORT,
             "log": str(log), "argv": args, "actual_llm": True, "device": "cpu",
             "sha256": expected, "big_core_affinity": big}
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError("Server failed; inspect " + str(log))
        try:
            health = request("/health", timeout=2)
            if health.get("status") == "ok":
                print(json.dumps({**state, "health": health}, ensure_ascii=False))
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Server readiness timeout; inspect " + str(log))


def stop():
    state = json.loads(STATE.read_text())
    pid = state["pid"]
    proc = Path("/proc/%d/cmdline" % pid)
    if not proc.exists():
        print("Own server is already stopped")
        return
    command = proc.read_bytes().split(b"\0")
    if str(EXE).encode() not in command or state["model"].encode() not in command:
        raise RuntimeError("PID does not belong to this deployment; refusing to stop")
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        try:
            with socket.create_connection(("127.0.0.1", PORT), timeout=0.2):
                pass
        except OSError:
            print("Stopped own model server")
            return
        time.sleep(0.1)
    raise RuntimeError("Own server did not stop within 10 seconds")


def messages(text, context):
    return [{"role": "system", "content": (HERE / "system_prompt.txt").read_text()},
            {"role": "user", "content": json.dumps({"context": context, "utterance": text}, ensure_ascii=False)}]


def smoke():
    state = json.loads(STATE.read_text())
    fixture = json.loads((HERE / "smoke_inputs.json").read_text())
    results = []
    for case in fixture["cases"]:
        tokenized = request("/tokenize", {"content": case["rendered_prompt"], "add_special": False, "parse_special": True})["tokens"]
        if tokenized != case["input_ids"]:
            raise RuntimeError("GGUF tokenizer differs from HF reference")
        applied = request("/apply-template", {"messages": messages(case["utterance"], case["context"])})["prompt"]
        started = time.perf_counter()
        response = complete(case["input_ids"])
        raw = response["content"].strip()
        item = {"id": case["id"], "utterance": case["utterance"], "raw_output": raw,
                "prompt_sha256": case["prompt_sha256"], "input_token_ids_equal": True,
                "server_template_equal": applied == case["rendered_prompt"],
                "input_tokens": len(case["input_ids"]), "seconds": round(time.perf_counter() - started, 4),
                "actual_llm": True, "rules_used": False, "response": response,
                "metrics": metrics(state["pid"]), **classify(raw)}
        results.append(item)
        (LOGS / (state["kind"] + "_smoke.json")).write_text(json.dumps({
            "model": state, "fixture_date": fixture["date_string"], "machine": os.uname().machine,
            "results": results}, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"id": case["id"], "kind": state["kind"], "schema_valid": item["schema_valid"],
                          "template_equal": item["server_template_equal"], "seconds": item["seconds"]}, ensure_ascii=False), flush=True)
        if response.get("truncated") or response.get("stop_type") == "limit":
            raise RuntimeError("Output or prompt exceeded its budget; inspect recorded raw response")


def query(text):
    fixture = json.loads((HERE / "smoke_inputs.json").read_text())
    context = fixture["cases"][0]["context"]
    rendered = request("/apply-template", {"messages": messages(text, context)})["prompt"]
    ids = request("/tokenize", {"content": rendered, "add_special": False, "parse_special": True})["tokens"]
    response = complete(ids)
    raw = response["content"].strip()
    print(json.dumps({"actual_llm": True, "device": "cpu", "executionPerformed": False,
                      "context_source": "synthetic_deployment_smoke", "utterance": text,
                      "raw_output": raw, "timings": response.get("timings"),
                      "stop_type": response.get("stop_type"), **classify(raw)}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "stop", "smoke", "query"))
    parser.add_argument("value", nargs="?")
    args = parser.parse_args()
    if args.command == "start":
        if args.value not in ("f16", "q8_0"):
            parser.error("Choose f16 or q8_0")
        start(args.value)
    elif args.command == "stop":
        stop()
    elif args.command == "smoke":
        smoke()
    elif args.value:
        query(args.value)
    else:
        parser.error("query requires a Korean utterance argument")


if __name__ == "__main__":
    main()
