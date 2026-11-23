"""Local Apple Silicon LoRA: frozen Llama base + response-only command supervision."""
import argparse
import importlib.metadata
import json
import math
import random
import shutil
import sys
import time
import uuid
from pathlib import Path

from baseline import (ROOT, MODEL_DIR, LlamaBackend, build_messages, digest, evaluate_cases,
                      make_run_folder, now, read_json, safe_error, write_json)
from lora_data import PREPARED, encode_record, prepare, read_jsonl, verify_prepared
from prepare_development import DEV, verify_development

RUNS = ROOT / "lora_runs"
SEED = 20261024


def packages():
    return {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "accelerate", "psutil")}


def memory_report(device):
    import psutil
    import torch
    report = {"process_rss_gib": round(psutil.Process().memory_info().rss / 2**30, 3),
              "system_available_gib": round(psutil.virtual_memory().available / 2**30, 3)}
    if device == "mps":
        report.update(mps_allocated_gib=round(torch.mps.current_allocated_memory() / 2**30, 3),
                      mps_driver_gib=round(torch.mps.driver_allocated_memory() / 2**30, 3))
    # CPU and MPS use unified memory; these are overlapping figures, NOT additive peaks.
    return report


def epoch_order(count, seed, epoch):
    indices = list(range(count))
    random.Random(seed + epoch).shuffle(indices)
    return indices


def update_lr(step, total_steps, warmup, learning_rate):
    if step <= warmup:
        return learning_rate * step / max(1, warmup)
    return learning_rate * max(0.1, (total_steps - step + 1) / max(1, total_steps - warmup))


def tensor_batch(record, device):
    import torch
    return {key: torch.tensor([record[key]], dtype=torch.long, device=device)
            for key in ("input_ids", "attention_mask", "labels")}


def configure_lora(base, rank, alpha, dropout):
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=alpha,
                          lora_dropout=dropout, target_modules=["q_proj", "v_proj"], bias="none"))
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise ValueError("Only LoRA parameters may be trainable")
    for _, parameter in trainable:
        parameter.data = parameter.data.float()
    return model


def snapshot_adapter(model):
    from peft import get_peft_model_state_dict
    return {key: value.detach().float().cpu().clone() for key, value in get_peft_model_state_dict(model).items()}


def validate_loss(model, records, device):
    import torch
    model.eval()
    total, tokens = 0.0, 0
    with torch.no_grad():
        for record in records:
            result = model(**tensor_batch(record, device), use_cache=False)
            value = float(result.loss.item())
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite validation loss")
            total += value * record["response_tokens"]
            tokens += record["response_tokens"]
            del result
    model.train()
    return total / tokens


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(child) for key, child in value.items()}
    if isinstance(value, list):
        return [cpu_tree(child) for child in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(child) for child in value)
    return value


def checkpoint(model, optimizer, output, state, device):
    """A marker/pointer is written only after all checkpoint files are committed."""
    import torch
    verify_development()
    folder = output / f"checkpoint-{state['global_step']:05d}-{uuid.uuid4().hex[:6]}"
    folder.mkdir(exist_ok=False)
    model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    rng = {"cpu": torch.get_rng_state()}
    if device == "mps":
        rng["mps"] = torch.mps.get_rng_state().cpu()
    torch.save({"optimizer": cpu_tree(optimizer.state_dict()), "rng": rng}, folder / "optimizer.pt")
    write_json(folder / "state.json", state)
    write_json(folder / "checkpoint_manifest.json", {
        "files": {name: digest(folder / name) for name in
                  ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "state.json")}})
    write_json(output / "latest_checkpoint.json", {"path": folder.name})
    print("Checkpoint:", folder, flush=True)
    return folder


def verify_checkpoint(folder):
    for name, expected in read_json(folder / "checkpoint_manifest.json")["files"].items():
        if digest(folder / name) != expected:
            raise ValueError("Checkpoint changed or incomplete: " + name)


def resolve_run(value):
    if value is None:
        if not (RUNS / "latest_completed.json").exists():
            raise ValueError("No completed FULL training run yet. First run: bash hands_on_llama_baseline/run.sh lora-train --epochs 1")
        value = read_json(RUNS / "latest_completed.json")["path"]
    path = Path(value).expanduser()
    if not path.is_absolute() and not path.exists():
        path = RUNS / path
    path = path.resolve()
    if path.parent != RUNS.resolve():
        raise ValueError("Choose a direct child of this project's lora_runs directory")
    return path


def verify_reload(model, folder):
    """Actually unload and reload the saved adapter, comparing every tensor."""
    import torch
    from peft import PeftModel
    expected = snapshot_adapter(model)
    base = model.unload()
    # PEFT 0.17 leaves this metadata behind even after removing every adapter layer.
    if hasattr(base, "peft_config"):
        delattr(base, "peft_config")
    reloaded = PeftModel.from_pretrained(base, folder, is_trainable=False, local_files_only=True)
    actual = snapshot_adapter(reloaded)
    if expected.keys() != actual.keys() or any(not torch.equal(expected[key], actual[key]) for key in expected):
        raise RuntimeError("Saved adapter did not reload identically")
    return reloaded


def train(args, smoke=False):
    import torch
    from peft import PeftModel
    manifest = verify_prepared()
    if shutil.disk_usage(ROOT).free < 3 * 2**30:
        raise RuntimeError("At least 3 GiB free disk space required; base weights are never duplicated")
    if not torch.backends.mps.is_available():
        raise RuntimeError("This training profile requires Apple MPS. No silent CPU fallback.")
    device = "mps"
    torch.manual_seed(SEED)
    if args.resume:
        output = resolve_run(args.resume)
        config = read_json(output / "run_config.json")
        if config["smoke_only"] != smoke or read_json(output / "status.json")["status"] == "complete":
            raise ValueError("Use the same smoke/train command to resume; completed runs cannot resume")
        if config["data_manifest_sha256"] != digest(PREPARED / "manifest.json") or config["packages"] != packages():
            raise ValueError("Resume requires identical data and package versions")
        saved = output / read_json(output / "latest_checkpoint.json")["path"]
        verify_checkpoint(saved)
        state = read_json(saved / "state.json")
        print("Resuming committed checkpoint:", saved, flush=True)
    else:
        config = {"created_at": now(), "smoke_only": smoke, "epochs": 1 if smoke else args.epochs,
                  "micro_batch_size": 1, "gradient_accumulation": 2 if smoke else args.accumulation,
                  "learning_rate": args.learning_rate, "rank": args.rank, "alpha": 2 * args.rank,
                  "dropout": 0.05, "seed": SEED, "save_every": args.save_every,
                  "device": device, "training_dtype": args.dtype, "adapter_dtype": "float32",
                  "attention": "eager", "gradient_checkpointing": "non-reentrant", "quantized": False,
                  "data_manifest_sha256": digest(PREPARED / "manifest.json"),
                  "base_repo": manifest["base_repo"], "base_revision": manifest["base_revision"],
                  "prompt_sha256": digest(PREPARED / "system_prompt.txt"), "packages": packages(),
                  "training_count": manifest["train_count"], "validation_count": 4 if smoke else 150,
                  "loss_mask": "assistant response only; no system/user loss", "fixed_evaluation_used": False}
        RUNS.mkdir(exist_ok=True)
        output = RUNS / (("smoke_" if smoke else "train_") + time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6])
        output.mkdir(exist_ok=False)
        write_json(output / "run_config.json", config)
        state = {"global_step": 0, "epoch": 0, "next_offset": 0, "examples_committed": 0}
        saved = None
    print("Training run:", output, flush=True)
    write_json(output / "status.json", {"status": "loading", "smoke_only": smoke, "state": state})
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    records = [encode_record(record, tokenizer, manifest["max_length"]) for record in read_jsonl(PREPARED / "train.jsonl")]
    validation = [encode_record(record, tokenizer, manifest["max_length"]) for record in read_jsonl(PREPARED / "validation.jsonl")]
    if smoke:
        # Stress the longest sequences, but do NOT train on reserved development data.
        records = sorted(records, key=lambda record: -len(record["input_ids"]))[:4]
        validation = validation[:4]
    config["actual_training_examples"] = len(records)
    steps_per_epoch = math.ceil(len(records) / config["gradient_accumulation"])
    total_steps = steps_per_epoch * config["epochs"]
    warmup = max(1, math.ceil(total_steps * 0.05))
    dtype = torch.bfloat16 if config["training_dtype"] == "bfloat16" else torch.float16
    print(f"Loading local base; {dtype}; batch 1, accumulation {config['gradient_accumulation']}; {total_steps} updates", flush=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False,
             use_safetensors=True, dtype=dtype, attn_implementation="eager").to(device)
    base.config.use_cache = False
    model = (PeftModel.from_pretrained(base, saved, is_trainable=True, local_files_only=True)
             if saved else configure_lora(base, config["rank"], config["alpha"], config["dropout"]))
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if any("lora_" not in name for name, _ in trainable) or not trainable:
        raise ValueError("Unexpected trainable base weights")
    for _, parameter in trainable:
        parameter.data = parameter.data.float()
    parameters = [parameter for _, parameter in trainable]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=0.01, foreach=False)
    if saved:
        # Only our checksummed local checkpoint; never load arbitrary user-supplied pickle.
        restored = torch.load(saved / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(restored["optimizer"])
        torch.set_rng_state(restored["rng"]["cpu"])
        torch.mps.set_rng_state(restored["rng"]["mps"])
        del restored
    config["trainable_parameters"] = sum(parameter.numel() for parameter in parameters)
    config["total_parameters"] = sum(parameter.numel() for parameter in model.parameters())
    config["optimizer_steps_planned"] = total_steps
    write_json(output / "run_config.json", config)
    initial = snapshot_adapter(model) if smoke else None
    print("Trainable parameters:", config["trainable_parameters"], flush=True)
    if saved is None:
        saved = checkpoint(model, optimizer, output, state, device)
    started = time.perf_counter()
    peak_sampled = {}
    try:
        model.train()
        with (output / "training_log.jsonl").open("a", encoding="utf-8") as log:
            while state["epoch"] < config["epochs"]:
                epoch = state["epoch"]
                order = epoch_order(len(records), config["seed"], epoch)
                offset = state["next_offset"]
                while offset < len(order):
                    tick = time.perf_counter()
                    group = [records[index] for index in order[offset:offset + config["gradient_accumulation"]]]
                    target_tokens = sum(record["response_tokens"] for record in group)
                    optimizer.zero_grad(set_to_none=True)
                    weighted_loss = 0.0
                    for record in group:
                        result = model(**tensor_batch(record, device), use_cache=False)
                        value = float(result.loss.item())
                        if not math.isfinite(value):
                            raise FloatingPointError("Non-finite training loss; do not continue this checkpoint")
                        loss = result.loss * (record["response_tokens"] / target_tokens)
                        loss.backward()
                        weighted_loss += value * record["response_tokens"] / target_tokens
                        del loss, result
                    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True, foreach=False)
                    learning_rate = update_lr(state["global_step"] + 1, total_steps, warmup, config["learning_rate"])
                    for group_config in optimizer.param_groups:
                        group_config["lr"] = learning_rate
                    optimizer.step()
                    if any(not bool(torch.isfinite(parameter).all().item()) for parameter in parameters):
                        raise FloatingPointError("Non-finite adapter weights; latest valid checkpoint retained")
                    torch.mps.synchronize()
                    offset += len(group)
                    state = {"global_step": state["global_step"] + 1, "epoch": epoch, "next_offset": offset,
                             "examples_committed": state["examples_committed"] + len(group)}
                    memory = memory_report(device)
                    for key, value in memory.items():
                        peak_sampled[key] = max(value, peak_sampled.get(key, value))
                    event = {"at": now(), **state, "loss": weighted_loss, "gradient_norm_before_clip": float(norm.item()),
                             "lr": learning_rate, "seconds": round(time.perf_counter() - tick, 3),
                             "training_ids": [record["id"] for record in group], "memory": memory}
                    log.write(json.dumps(event, ensure_ascii=False) + "\n")
                    log.flush()
                    print(f"[{state['global_step']}/{total_steps}] epoch={epoch+1} loss={weighted_loss:.4f} "
                          f"{event['seconds']:.1f}s/update MPS={memory['mps_driver_gib']:.2f}GiB", flush=True)
                    if state["global_step"] % config["save_every"] == 0 and offset < len(order):
                        saved = checkpoint(model, optimizer, output, state, device)
                    if smoke and args.stop_after_updates and state["global_step"] >= args.stop_after_updates:
                        saved = checkpoint(model, optimizer, output, state, device)
                        write_json(output / "status.json", {"status": "stopped_for_resume_test", "smoke_only": True,
                                   "full_training_completed": False, "state": state, "adapter_path": str(saved)})
                        print("Stopped at a committed smoke checkpoint; resume with lora-smoke --resume", output, flush=True)
                        return 0
                # Validation is no_grad, separate from training and never consumes fixed evaluation data.
                dev_loss = validate_loss(model, validation, device)
                write_json(output / f"validation_epoch_{epoch+1}.json", {
                    "epoch": epoch + 1, "count": len(validation), "assistant_token_weighted_loss": dev_loss,
                    "gradient_updates": False, "use": "development only; not a held-out final score"})
                state = {**state, "epoch": epoch + 1, "next_offset": 0}
                saved = checkpoint(model, optimizer, output, state, device)
        verify_prepared()
        changed = None
        reload_verified = False
        if smoke:
            final = snapshot_adapter(model)
            changed = sum(not torch.equal(initial[key], final[key]) for key in initial)
            if not changed:
                raise RuntimeError("No LoRA tensors changed during smoke training")
            model.gradient_checkpointing_disable()
            model = verify_reload(model, saved)
            reload_verified = True
        summary = {"status": "complete", "finished_at": now(), "smoke_only": smoke,
                   "training_performed": True, "full_training_completed": not smoke,
                   "state": state, "adapter_path": str(saved), "seconds_this_invocation": round(time.perf_counter() - started, 2),
                   "sampled_memory_maxima_not_true_peak": peak_sampled, "changed_adapter_tensors": changed,
                   "saved_adapter_reload_verified": reload_verified, "base_and_protected_data_unchanged": True,
                   "model_quality_evaluated": False}
        write_json(output / "status.json", summary)
        if not smoke:
            write_json(RUNS / "latest_completed.json", {"path": output.name})
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0
    except BaseException as exc:
        # Never checkpoint a partially accumulated/failed optimizer update. Resume the last committed update.
        write_json(output / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   "smoke_only": smoke, "error": safe_error(exc), "state_at_stop_not_checkpoint": state,
                   "resume_note": "Only latest_checkpoint.json is resumable; updates after it must be repeated."})
        raise
    finally:
        verify_development()


class AdapterBackend(LlamaBackend):
    def __init__(self, folder, max_new_tokens=192):
        from peft import PeftModel
        super().__init__(device="mps", max_new_tokens=max_new_tokens)
        self.model = PeftModel.from_pretrained(self.model, folder, is_trainable=False, local_files_only=True).eval()
        self.adapter_path = str(folder)

    def metadata(self):
        return {**super().metadata(), "trained_by_team": True, "adapter_path": self.adapter_path,
                "adapter_sha256": digest(Path(self.adapter_path) / "adapter_model.safetensors")}


def evaluate(args):
    verify_prepared()
    output = resolve_run(args.run)
    config, status = read_json(output / "run_config.json"), read_json(output / "status.json")
    if status["status"] != "complete" or (config["smoke_only"] and not args.allow_smoke):
        raise ValueError("Need a completed full training run. Smoke adapters require explicit --allow-smoke and are not quality results.")
    if config["data_manifest_sha256"] != digest(PREPARED / "manifest.json"):
        raise ValueError("Training/evaluation data manifest mismatch")
    folder = output / read_json(output / "latest_checkpoint.json")["path"]
    verify_checkpoint(folder)
    backend = AdapterBackend(folder, args.max_new_tokens)
    system = (PREPARED / "system_prompt.txt").read_text(encoding="utf-8")
    if args.text is not None:
        context = read_json(ROOT / "data/demo_context.json")
        result = backend.generate(build_messages(args.text, context, system))
        destination = make_run_folder("lora_manual_unscored")
        write_json(destination / "response.json", {**result, "text": args.text, "backend": backend.metadata(),
                   "scored": False, "device_actions_executed": False, "smoke_only": config["smoke_only"]})
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print("Unscored response:", destination)
        return 0
    if args.suite == "24":
        cases = read_json(DEV / "development_24.json")["cases"]
    else:
        cases = [{"case_id": record["id"], "category": record["function"] + "/" + record["intent"],
                  "text": json.loads(record["messages"][1]["content"])["utterance"],
                  "context": json.loads(record["messages"][1]["content"])["context"],
                  "expected": json.loads(record["messages"][2]["content"])}
                 for record in read_jsonl(PREPARED / "validation.jsonl")]
    if args.limit:
        cases = cases[:args.limit]
    destination = make_run_folder("lora_development_" + args.suite)
    metadata = {"started_at": now(), "training_run": str(output), "backend": backend.metadata(),
                "training_performed": True, "smoke_only": config["smoke_only"], "few_shot_examples": 0,
                "model_quality_evaluated": not config["smoke_only"],
                "purpose": "smoke_pipeline_only_not_quality" if config["smoke_only"] else "development_evaluation",
                "prompt_profile": "concise", "prompt_sha256": digest(PREPARED / "system_prompt.txt"),
                "case_file_sha256": digest(DEV / "development_24.json" if args.suite == "24" else PREPARED / "validation.jsonl"),
                "use": "development_only_not_final_test", "suite": args.suite, "subset_only": bool(args.limit),
                "fixed_67_re_evaluated": False, "fixed_evaluation_used": False,
                "comparison_rule": "Compare only with the same concise zero-shot prompt and identical development cases, not old 67-case results or 8-shot prompt."}
    write_json(destination / "run_config.json", metadata)
    summary = evaluate_cases(cases, system, read_json(ROOT / "data/reason_codes.json"), backend, destination, metadata)
    verify_prepared()
    return 0 if summary["complete"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    part = subs.add_parser("prepare")
    part.add_argument("--max-length", type=int, default=1024)
    for name in ("train", "smoke"):
        part = subs.add_parser(name)
        part.add_argument("--epochs", type=int, default=1)
        part.add_argument("--accumulation", type=int, default=8)
        part.add_argument("--rank", type=int, default=8)
        part.add_argument("--learning-rate", type=float, default=1e-4)
        part.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
        part.add_argument("--save-every", type=int, default=25)
        part.add_argument("--resume", help="Existing interrupted training run directory; original settings are reused")
        if name == "smoke":
            part.add_argument("--stop-after-updates", type=int, choices=(1,), help="Stop after one committed update to test resume")
    part = subs.add_parser("evaluate")
    part.add_argument("--run", help="Default: latest completed FULL training run")
    part.add_argument("--suite", choices=("24", "150"), default="24")
    part.add_argument("--limit", type=int)
    part.add_argument("--max-new-tokens", type=int, default=192)
    part.add_argument("--text", help="Manual, unscored input instead of the development suite")
    part.add_argument("--allow-smoke", action="store_true", help="Pipeline check only, never a model quality result")
    args = parser.parse_args()
    for key in ("epochs", "accumulation", "rank", "save_every", "max_length", "limit", "max_new_tokens"):
        value = getattr(args, key, None)
        if value is not None and value < 1:
            parser.error(key + " must be positive")
    if hasattr(args, "learning_rate") and not (0 < args.learning_rate <= 0.01):
        parser.error("learning-rate must be >0 and <=0.01")
    if getattr(args, "max_new_tokens", 192) > 1024:
        parser.error("max-new-tokens must be <=1024")
    if args.command == "evaluate" and args.limit is not None and args.limit > int(args.suite):
        parser.error("limit exceeds the development suite size")
    try:
        if args.command == "prepare":
            prepare(args.max_length)
            return 0
        if args.command in ("train", "smoke"):
            return train(args, smoke=args.command == "smoke")
        return evaluate(args)
    except KeyboardInterrupt:
        print("Stopped. Resume the last committed checkpoint; partial gradients are NOT saved.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(safe_error(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
