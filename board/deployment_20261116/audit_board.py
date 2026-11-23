"""Read-only Orange Pi inventory. Emit JSON to stdout; do not write on the board."""
import fnmatch
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time


def command(argv, timeout=15):
    try:
        result = subprocess.run(argv, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=timeout)
        return {"argv": argv, "returncode": result.returncode,
                "stdout": result.stdout[:24000], "stderr": result.stderr[:4000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"argv": argv, "error": type(exc).__name__, "detail": str(exc)}


def read_file(path, limit=12000):
    try:
        return Path(path).read_text(errors="replace")[:limit]
    except OSError as exc:
        return {"error": type(exc).__name__}


def main():
    relevant = re.compile(r"maum|mindslab|suda|rkllm|rknn|rknpu|sherpa|onnx|torch|llama|transformers|peft|whisper|sensevoice|vits|vosk", re.I)
    result = {
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scope": "Read-only, ordinary orangepi user; sudo -n is used only to read NPU version.",
        "machine": platform.uname()._asdict(),
        "python": {"version": sys.version, "executable": sys.executable},
        "os_release": read_file("/etc/os-release"),
    }
    commands = {
        "memory": ["free", "-h"],
        "disk": ["df", "-h", "/"],
        "block_devices": ["lsblk", "-o", "NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT"],
        "network_addresses": ["ip", "-br", "address"],
        "routes": ["ip", "route"],
        "listening_tcp": ["ss", "-ltnp"],
        "usb": ["lsusb"],
        "capture_devices": ["arecord", "-l"],
        "playback_devices": ["aplay", "-l"],
        "npu_version": ["sudo", "-n", "cat", "/sys/kernel/debug/rknpu/version"],
    }
    result["commands"] = {name: command(argv) for name, argv in commands.items()}
    result["asound_cards"] = read_file("/proc/asound/cards")
    result["asound_pcm"] = read_file("/proc/asound/pcm")
    result["python_distributions"] = sorted(
        [{"name": dist.metadata.get("Name", ""), "version": dist.version}
         for dist in importlib.metadata.distributions()
         if relevant.search(dist.metadata.get("Name", ""))],
        key=lambda item: item["name"].lower(),
    )
    result["executables"] = {name: shutil.which(name) for name in (
        "llama-server", "llama-cli", "llm_demo", "rkllm_server", "sherpa-onnx",
        "docker", "git", "cmake", "gcc", "g++", "curl", "wget", "python3", "pip3")}
    packages = command(["dpkg-query", "-W", "-f", "${binary:Package}\t${Version}\n"], timeout=25)
    result["relevant_debian_packages"] = {
        "returncode": packages.get("returncode"),
        "matches": [line for line in packages.get("stdout", "").splitlines() if relevant.search(line)],
        "stderr": packages.get("stderr", ""),
    }
    # Read complete package names separately: the generic command helper caps display output.
    try:
        inventory = subprocess.run(["dpkg-query", "-W", "-f", "${binary:Package}\t${Version}\n"],
                                   capture_output=True, text=True, timeout=25)
        result["relevant_debian_packages"]["matches"] = [
            line for line in inventory.stdout.splitlines() if relevant.search(line)]
    except (OSError, subprocess.TimeoutExpired):
        pass
    services = command(["systemctl", "list-unit-files", "--type=service", "--no-pager", "--no-legend"])
    result["relevant_services"] = [line for line in services.get("stdout", "").splitlines()
                                   if relevant.search(line) or "ssh" in line]
    for folder in ("/home/orangepi", "/opt", "/srv", "/usr/local", "/data", "/mnt", "/media"):
        try:
            result.setdefault("top_level_names", {})[folder] = sorted(os.listdir(folder))[:120]
        except OSError as exc:
            result.setdefault("top_level_names", {})[folder] = {"error": type(exc).__name__}
    patterns = ("*.rkllm", "*.rknn", "*.gguf", "*.onnx", "*.safetensors",
                "librkllm*", "librknn*", "*rkllm*.whl", "*sherpa*.whl",
                "*sherpa*dist-info", "*transformers*dist-info", "*torch*dist-info",
                "*maum*", "*mindslab*", "*sensevoice*", "*suda*")
    pruned = {"/proc", "/sys", "/dev", "/run", "/tmp", "/var/cache", "/var/log",
              "/var/lib/apt/lists", "/snap"}
    denied, matches, visited = [], [], 0
    started = time.monotonic()

    def on_error(exc):
        if len(denied) < 60:
            denied.append({"path": exc.filename, "error": type(exc).__name__})

    for current, directories, files in os.walk("/", topdown=True, onerror=on_error, followlinks=False):
        if time.monotonic() - started > 70:
            result["scan_timed_out"] = True
            break
        visited += 1
        directories[:] = [name for name in directories
                          if str(Path(current) / name) not in pruned
                          and name not in {".git", "node_modules", "__pycache__"}]
        for name in directories + files:
            if any(fnmatch.fnmatch(name.lower(), pattern) for pattern in patterns):
                path = Path(current) / name
                try:
                    info = path.stat()
                    matches.append({"path": str(path), "bytes": info.st_size,
                                    "kind": "directory" if path.is_dir() else "file"})
                except OSError:
                    pass
        if len(matches) >= 500:
            result["scan_match_limit_reached"] = True
            break
    result["ai_artifact_scan"] = {"matches": matches, "directories_visited": visited,
                                  "elapsed_seconds": round(time.monotonic() - started, 3),
                                  "unreadable": denied, "pruned": sorted(pruned),
                                  "hidden_cache_directories_included": True}
    result["thermal"] = {str(path): read_file(path) for path in Path("/sys/class/thermal").glob("thermal_zone*/temp")}
    try:
        import urllib.request
        request = urllib.request.Request("https://github.com", method="HEAD")
        with urllib.request.urlopen(request, timeout=8) as response:
            result["github_https"] = {"status": response.status}
    except Exception as exc:
        result["github_https"] = {"error": type(exc).__name__, "detail": str(exc)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
