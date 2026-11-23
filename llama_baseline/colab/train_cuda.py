"""Portable Colab-only CUDA trainer. No MPS, cloud upload, or fixed-test evaluation."""
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import sys
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 20261024


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_bundle(root=ROOT):
    from contract import parse_prediction
    root = Path(root)
    manifest = read(root / "bundle_manifest.json")
    for name, expected in manifest["files"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid bundle member")
        if sha(root / name) != expected:
            raise ValueError("Bundle file changed: " + name)
    source = read(root / "data/original_lora_manifest.json")
    if sha(root / "data/original_lora_manifest.json") != manifest["local_data_manifest_sha256"]:
        raise ValueError("Local data manifest mismatch")
    train, validation = rows(root / "data/train.jsonl"), rows(root / "data/validation.jsonl")
    if (len(train), len(validation)) != (2450, 150):
        raise ValueError("Expected existing 2450/150 split")
    reasons = read(root / "data/reason_codes.json")
    prompt = (root / "data/system_prompt.txt").read_text(encoding="utf-8")
    for split in (train, validation):
        if len({record["id"] for record in split}) != len(split):
            raise ValueError("Duplicate record IDs")
        for record in split:
            messages = record["messages"]
            if [item["role"] for item in messages] != ["system", "user", "assistant"] or messages[0]["content"] != prompt:
                raise ValueError("Prompt or role mismatch")
            user = json.loads(messages[1]["content"])
            if set(user) != {"context", "utterance"}:
                raise ValueError("User message must not contain gold labels")
            parse_prediction(messages[2]["content"], reasons)
    for key in ("id", "template_group"):
        if {record[key] for record in train} & {record[key] for record in validation}:
            raise ValueError("Train/development leakage: " + key)
    texts = lambda values: {"".join(json.loads(record["messages"][1]["content"])["utterance"].split()) for record in values}
    if texts(train) & texts(validation):
        raise ValueError("Train/development utterance leakage")
    for split in ("train", "validation"):
        if sha(root / ("data/" + split + ".jsonl")) != source["files"][split + ".jsonl"]:
            raise ValueError("Original frozen split changed")
    if sha(root / "data/system_prompt.txt") != source["files"]["system_prompt.txt"]:
        raise ValueError("Original prompt changed")
    return manifest, source, train, validation


def encode(record, tokenizer, length):
    messages = record["messages"]
    prefix = tokenizer.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("Assistant token boundary mismatch")
    if len(full) > length:
        raise ValueError("Sequence exceeds padding length; no truncation permitted: " + record["id"])
    amount = length - len(full)
    return {"id": record["id"], "input_ids": full + [tokenizer.eos_token_id] * amount,
            "attention_mask": [1] * len(full) + [0] * amount,
            "labels": [-100] * len(prefix) + full[len(prefix):] + [-100] * amount,
            "response_tokens": len(full) - len(prefix)}


def batch(record, device):
    import torch
    return {key: torch.tensor([record[key]], dtype=torch.long, device=device)
            for key in ("input_ids", "attention_mask", "labels")}


def response_loss(model, data):
    """Exact response-only causal CE, computing vocabulary logits ONLY at supervised positions.

    For label at position t, the prediction uses hidden state t-1. Right-padding and
    prompt labels are masked. This API intentionally supports micro-batch size ONE.
    """
    import torch
    if data["labels"].shape[0] != 1:
        raise ValueError("response_loss requires micro-batch size one")
    positions = (data["labels"][0, 1:] != -100).nonzero(as_tuple=True)[0]
    if positions.numel() == 0:
        raise ValueError("No response targets")
    output = model(input_ids=data["input_ids"], attention_mask=data["attention_mask"],
                   use_cache=False, logits_to_keep=positions)
    logits = output.logits[0]
    targets = data["labels"][0, positions + 1]
    return torch.nn.functional.cross_entropy(logits.float(), targets)


def cuda_profile():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA GPU required. Colab: Runtime > Change runtime type > GPU. CPU/MPS training is not started.")
    properties = torch.cuda.get_device_properties(0)
    if properties.total_memory < 10 * 2**30:
        raise RuntimeError("This starting profile requires at least 10 GiB GPU memory; choose another GPU")
    # Older GPUs can expose emulated BF16 tensors; T4 (7.5) must use FP16.
    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    return {"gpu": properties.name, "gpu_total_gib": properties.total_memory / 2**30,
            "dtype": "bfloat16" if native_bf16 else "float16",
            "packages": {name: importlib.metadata.version(name) for name in
                         ("torch", "transformers", "peft", "accelerate", "huggingface_hub", "safetensors")}}


def prepare(model_dir):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    manifest, source, train, validation = verify_bundle()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN using Colab Secrets or getpass first; never paste it in code")
    profile = cuda_profile()
    model_dir = Path(model_dir)
    snapshot_download(repo_id=source["base_repo"], revision=source["base_revision"], local_dir=model_dir,
                      allow_patterns=list(source["base_files"]), token=token, max_workers=2)
    verify_model(model_dir, source)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    lengths = [len(tokenizer.apply_chat_template(record["messages"], tokenize=True, add_generation_prompt=False))
               for record in train + validation]
    padding = math.ceil(max(lengths) / 64) * 64
    for record in train + validation:
        encode(record, tokenizer, padding)
    report = {"verified_at": now(), "train_count": len(train), "validation_count": len(validation),
              "longest_tokens": max(lengths), "padding_length": padding, "truncation": False,
              "local_data_manifest_sha256": manifest["local_data_manifest_sha256"],
              "bundle_manifest_sha256": sha(ROOT / "bundle_manifest.json"), "profile": profile}
    write(model_dir / "colab_prepared.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def verify_model(model_dir, source):
    for name, expected in source["base_files"].items():
        if sha(Path(model_dir) / name) != expected:
            raise ValueError("Base model file mismatch: " + name)


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return value


def save_checkpoint(model, optimizer, scaler, folder, state, cuda=True):
    import torch
    destination = Path(folder) / (f"checkpoint-{state['global_step']:05d}-" + uuid.uuid4().hex[:6])
    destination.mkdir(exist_ok=False)
    model.save_pretrained(destination, safe_serialization=True, save_embedding_layers=False)
    rng = {"cpu": torch.get_rng_state()}
    if cuda:
        rng["cuda"] = torch.cuda.get_rng_state_all()
    torch.save({"optimizer": cpu_tree(optimizer.state_dict()), "scaler": scaler.state_dict(), "rng": rng}, destination / "optimizer.pt")
    write(destination / "state.json", state)
    write(destination / "manifest.json", {"files": {name: sha(destination / name) for name in
          ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "state.json")}})
    check_checkpoint(destination)
    write(Path(folder) / "latest_checkpoint.json", {"path": destination.name})
    print("Saved:", destination.name, flush=True)
    return destination


def check_checkpoint(folder):
    folder = Path(folder)
    for name, expected in read(folder / "manifest.json")["files"].items():
        if sha(folder / name) != expected:
            raise ValueError("Incomplete or changed checkpoint: " + name)


def latest_checkpoint(run_dir):
    name = read(run_dir / "latest_checkpoint.json")["path"]
    if Path(name).name != name or not name.startswith("checkpoint-"):
        raise ValueError("Invalid checkpoint reference")
    folder = run_dir / name
    check_checkpoint(folder)
    return folder


def autocast(profile):
    import torch
    return torch.autocast("cuda", dtype=torch.bfloat16 if profile["dtype"] == "bfloat16" else torch.float16)


def order(count, epoch=0):
    indices = list(range(count))
    random.Random(SEED + epoch).shuffle(indices)
    return indices


def train(model_dir, run_dir, preflight):
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    manifest, source, raw_train, raw_dev = verify_bundle()
    profile = cuda_profile()
    model_dir, run_dir = Path(model_dir), Path(run_dir)
    prepared = read(model_dir / "colab_prepared.json")
    if prepared["bundle_manifest_sha256"] != sha(ROOT / "bundle_manifest.json"):
        raise ValueError("Run the prepare cell for this upload bundle")
    verify_model(model_dir, source)
    run_dir.mkdir(parents=True, exist_ok=True)
    saved = None
    if (run_dir / "run_config.json").exists():
        config = read(run_dir / "run_config.json")
        if (config["bundle_manifest_sha256"] != sha(ROOT / "bundle_manifest.json") or
                config["profile"] != profile):
            raise ValueError("Resume requires the same bundle, GPU, precision and packages. Preserve this run; do not overwrite it.")
        saved = latest_checkpoint(run_dir)
        state = read(saved / "state.json")
        if read(run_dir / "status.json")["status"] == "complete":
            print("This run is already complete. Use the export cell.", flush=True)
            return
        if preflight and (run_dir / "preflight_pass.json").exists():
            print("30-update preflight already passed. Use the continue cell.", flush=True)
            return
    else:
        if any(run_dir.iterdir()):
            raise ValueError("Choose an empty NEW run directory; never overwrite unrelated files")
        config = {"created_at": now(), "format": "hands-on-colab-lora-v1", "profile": profile,
                  "bundle_manifest_sha256": sha(ROOT / "bundle_manifest.json"),
                  "local_data_manifest_sha256": manifest["local_data_manifest_sha256"],
                  "base_repo": source["base_repo"], "base_revision": source["base_revision"],
                  "prompt_sha256": source["files"]["system_prompt.txt"], "epochs": 1,
                  "train_count": 2450, "validation_count": 150, "accumulation": 8, "micro_batch": 1,
                  "rank": 8, "alpha": 16, "dropout": 0.05, "learning_rate": 1e-4,
                  "seed": SEED, "save_every": 5, "padding_length": prepared["padding_length"],
                  "attention": "eager", "gradient_checkpointing": "non-reentrant",
                  "loss": "assistant-only CE with selected causal prediction positions", "quantized": False,
                  "fixed_evaluation_used": False, "procedure_generation_trained": False,
                  "optimizer_steps": math.ceil(2450 / 8), "code_sha256": sha(__file__)}
        if not preflight:
            raise ValueError("First run the 30-update preflight cell, not the continue cell")
        write(run_dir / "run_config.json", config)
        state = {"global_step": 0, "next_offset": 0, "examples_seen": 0}
    if not preflight and not (run_dir / "preflight_pass.json").exists():
        raise ValueError("Finish the 30-update preflight first; no automatic bypass")
    write(run_dir / "status.json", {"status": "loading", "updated_at": now(), "state": state})
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    train_data = [encode(record, tokenizer, config["padding_length"]) for record in raw_train]
    dev_data = [encode(record, tokenizer, config["padding_length"]) for record in raw_dev]
    dtype = torch.bfloat16 if profile["dtype"] == "bfloat16" else torch.float16
    base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False,
                    use_safetensors=True, dtype=dtype, attn_implementation="eager").to("cuda")
    base.config.use_cache = False
    if saved:
        model = PeftModel.from_pretrained(base, saved, is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                    lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none"))
    adapter_config = model.peft_config["default"]
    adapter_config.base_model_name_or_path = source["base_repo"]
    adapter_config.revision = source["base_revision"]
    parameters = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if "lora_" not in name:
                raise ValueError("Unexpected trainable base weight")
            parameter.data = parameter.data.float()
            parameters.append(parameter)
    if sum(parameter.numel() for parameter in parameters) != 851968:
        raise ValueError("LoRA parameter count mismatch")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.01, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=profile["dtype"] == "float16", init_scale=1024)
    if saved:
        restored = torch.load(saved / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(restored["optimizer"])
        scaler.load_state_dict(restored["scaler"])
        torch.set_rng_state(restored["rng"]["cpu"])
        torch.cuda.set_rng_state_all(restored["rng"]["cuda"])
        del restored
        print("Resumed update", state["global_step"], "from", saved.name, flush=True)
    else:
        saved = save_checkpoint(model, optimizer, scaler, run_dir, state)
    sequence = order(len(train_data))
    model.train()
    torch.cuda.reset_peak_memory_stats()
    target_step = min(config["optimizer_steps"], state["global_step"] + 30) if preflight else config["optimizer_steps"]
    invocation = uuid.uuid4().hex
    recent_memory = []
    try:
        with (run_dir / "training_log.jsonl").open("a", encoding="utf-8") as log:
            while state["global_step"] < target_step:
                started = time.perf_counter()
                offset = state["next_offset"]
                selected = [train_data[index] for index in sequence[offset:offset + 8]]
                if not selected:
                    raise ValueError("Training cursor exceeds frozen data")
                tokens = sum(record["response_tokens"] for record in selected)
                optimizer.zero_grad(set_to_none=True)
                average = 0.0
                for record in selected:
                    with autocast(profile):
                        loss = response_loss(model, batch(record, "cuda"))
                        scaled_loss = loss * (record["response_tokens"] / tokens)
                    value = float(loss.item())
                    if not math.isfinite(value):
                        raise FloatingPointError("Non-finite loss. Stop; do not ignore this error")
                    scaler.scale(scaled_loss).backward()
                    average += value * record["response_tokens"] / tokens
                    del loss, scaled_loss
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True, foreach=False)
                step = state["global_step"] + 1
                warmup = math.ceil(config["optimizer_steps"] * .05)
                factor = step / warmup if step <= warmup else max(.1, (config["optimizer_steps"] - step + 1) / (config["optimizer_steps"] - warmup))
                for group in optimizer.param_groups:
                    group["lr"] = 1e-4 * factor
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if any(not bool(torch.isfinite(parameter).all().item()) for parameter in parameters):
                    raise FloatingPointError("Non-finite adapter weights; keep last committed checkpoint")
                torch.cuda.synchronize()
                state = {"global_step": step, "next_offset": offset + len(selected),
                         "examples_seen": state["examples_seen"] + len(selected)}
                memory = {"allocated_gib": torch.cuda.memory_allocated() / 2**30,
                          "reserved_gib": torch.cuda.memory_reserved() / 2**30,
                          "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
                recent_memory.append(memory["allocated_gib"])
                event = {"at": now(), "invocation": invocation, **state, "loss": average,
                         "training_ids": [record["id"] for record in selected],
                         "gradient_norm": float(norm.item()), "lr": 1e-4 * factor,
                         "seconds": time.perf_counter() - started, "memory": memory}
                log.write(json.dumps(event, ensure_ascii=False) + "\n")
                log.flush()
                print(f"[{step}/{config['optimizer_steps']}] loss={average:.4f} {event['seconds']:.1f}s/update "
                      f"CUDA allocated={memory['allocated_gib']:.2f}GiB reserved={memory['reserved_gib']:.2f}GiB", flush=True)
                del norm
                if step % 5 == 0 or step == target_step:
                    saved = save_checkpoint(model, optimizer, scaler, run_dir, state)
        if preflight:
            growth = max(recent_memory[-10:]) - min(recent_memory[-10:])
            peak = torch.cuda.max_memory_allocated() / 2**30
            if len(recent_memory) < 30 or growth > max(.25, .05 * profile["gpu_total_gib"]) or peak > .9 * profile["gpu_total_gib"]:
                raise RuntimeError("Preflight needs review: insufficient 30-update history, rising live memory, or <10% GPU headroom. Do not start full training.")
            report = {"status": "preflight_passed", "tested_updates_this_invocation": len(recent_memory),
                      "peak_allocated_gib": peak, "last_ten_live_memory_range_gib": growth,
                      "state": state, "checkpoint": saved.name, "at": now(),
                      "quality_evaluated": False, "note": "No OOM for these 30 updates; not a guarantee for the whole run"}
            write(run_dir / "preflight_pass.json", report)
            write(run_dir / "status.json", report)
            print(json.dumps(report, indent=2), flush=True)
            return
        if state["examples_seen"] != 2450 or state["next_offset"] != 2450:
            raise ValueError("A completed one-epoch run must consume exactly 2450 training records")
        model.eval()
        total_loss, total_tokens = 0.0, 0
        with torch.no_grad():
            for record in dev_data:
                with autocast(profile):
                    loss = response_loss(model, batch(record, "cuda"))
                value = float(loss.item())
                if not math.isfinite(value):
                    raise FloatingPointError("Non-finite development loss")
                total_loss += value * record["response_tokens"]
                total_tokens += record["response_tokens"]
                del loss
        verify_bundle()
        write(run_dir / "validation.json", {"count": 150, "loss": total_loss / total_tokens,
              "gradient_updates": False, "accuracy_evaluated": False, "fixed_evaluation_used": False})
        write(run_dir / "status.json", {"status": "complete", "at": now(), "state": state,
              "full_training_completed": True, "quality_evaluated": False, "checkpoint": saved.name})
        print("Training complete. Export the adapter, then evaluate on the Mac with the frozen development cases.", flush=True)
    except BaseException as exc:
        write(run_dir / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
              "at": now(), "state_at_stop_not_checkpoint": state, "error_type": type(exc).__name__,
              "note": "Only latest_checkpoint.json is resumable; do not checkpoint partial gradients"})
        raise


def export(run_dir):
    from safetensors import safe_open
    run_dir = Path(run_dir)
    config, status = read(run_dir / "run_config.json"), read(run_dir / "status.json")
    if status["status"] != "complete" or status["state"]["examples_seen"] != 2450:
        raise ValueError("Only fully completed 2450-record runs can be exported for evaluation")
    folder = latest_checkpoint(run_dir)
    with safe_open(folder / "adapter_model.safetensors", framework="pt", device="cpu") as handle:
        if not handle.keys() or any("lora_" not in key for key in handle.keys()):
            raise ValueError("Export must contain adapter weights only")
    names = {"adapter_config.json": folder / "adapter_config.json",
             "adapter_model.safetensors": folder / "adapter_model.safetensors"}
    metadata = {"format": "hands-on-colab-export-v1", "created_at": now(), "training_config": config,
                "training_status": status, "preflight": read(run_dir / "preflight_pass.json"),
                "validation": read(run_dir / "validation.json"),
                "files": {name: sha(path) for name, path in names.items()}}
    # New filename every time; never replace a previous downloadable export.
    target = run_dir / ("HandsOn_Llama_LoRA_" + uuid.uuid4().hex[:8] + ".zip")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in names.items():
            archive.write(path, "handson_adapter/" + name)
        archive.writestr("handson_adapter/export_manifest.json", json.dumps(metadata, ensure_ascii=False, indent=2))
    write(run_dir / "latest_export.json", {"path": target.name, "sha256": sha(target)})
    print("Adapter export:", target, flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parts = parser.add_subparsers(dest="command", required=True)
    part = parts.add_parser("prepare")
    part.add_argument("--model-dir", type=Path, required=True)
    part = parts.add_parser("train")
    part.add_argument("--model-dir", type=Path, required=True)
    part.add_argument("--run-dir", type=Path, required=True)
    mode = part.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--continue", dest="continue_run", action="store_true")
    part = parts.add_parser("export")
    part.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.model_dir)
        elif args.command == "train":
            train(args.model_dir, args.run_dir, args.preflight)
        else:
            export(args.run_dir)
        return 0
    except KeyboardInterrupt:
        print("Interrupted; resume the last committed checkpoint, not partial gradients.", file=sys.stderr)
        return 130
    except Exception as exc:
        # Do not print HF credentials, signed URLs, headers, or full remote exception traces.
        message = re.sub(r"hf_[A-Za-z0-9]+", "[TOKEN]", str(exc))
        message = re.sub(r"https?://\S+", "[URL]", message)
        print(type(exc).__name__ + ": " + message[:1200], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
