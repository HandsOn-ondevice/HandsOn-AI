"""Supplementary read-only checks; stdout only, no model or audio execution."""
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def run(args):
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return {"argv": args, "returncode": proc.returncode,
                "stdout": proc.stdout[:16000], "stderr": proc.stderr[:4000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"argv": args, "error": type(exc).__name__, "detail": str(exc)}


result = {
    "scope": "Read-only NPU, preinstalled runtime files, container image inventory, and AI filenames in previously unreadable directories.",
    "npu_version": run(["cat", "/sys/kernel/debug/rknpu/version"]),
    "library_owners": run(["dpkg-query", "-S", "/usr/lib/librkllmrt.so", "/usr/lib/librknnrt.so", "/usr/share/rknn_demo/mobilenet_ssd.rknn"]),
    "docker_images": run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}} {{.Size}}"]),
    "docker_containers": run(["docker", "ps", "-a", "--format", "{{.Names}} {{.Image}} {{.Status}}"]),
    "agent_health": run(["curl", "--max-time", "5", "-fsS", "http://127.0.0.1:8767/health"]),
    "rknn_demo_directory": run(["ls", "-lh", "/usr/share/rknn_demo"]),
}
for name in ("librkllmrt.so", "librknnrt.so", "librknn_api.so"):
    path = Path("/usr/lib") / name
    if path.is_file():
        data = path.read_bytes()
        strings = [match.decode("ascii") for match in re.findall(rb"[\x20-\x7e]{5,}", data)]
        selected = [item[:300] for item in strings if re.search(r"(?i)version|commit|build.*20\d\d", item)]
        result.setdefault("runtime_libraries", {})[str(path)] = {
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "version_candidates": selected[:90],
            "semantic_version_strings": [item for item in strings if re.fullmatch(r"v?\d+\.\d+\.\d+(?:[\w.() +/-]*)?", item)][:35],
        }
patterns = ("*.rkllm", "*.rknn", "*.gguf", "*.onnx", "*.safetensors", "*maum*", "*mindslab*", "*sherpa*", "*sensevoice*")
matches = []
for root in ("/root", "/opt/containerd", "/var/lib/docker", "/var/lib/containerd"):
    for current, directories, files in os.walk(root, followlinks=False):
        directories[:] = [name for name in directories if name not in {".ssh", ".git", "node_modules"}]
        for name in directories + files:
            if any(fnmatch.fnmatch(name.lower(), pattern) for pattern in patterns):
                matches.append(str(Path(current) / name))
                if len(matches) >= 200:
                    break
        if len(matches) >= 200:
            break
result["privileged_ai_filename_matches"] = matches
print(json.dumps(result, ensure_ascii=False, indent=2))
