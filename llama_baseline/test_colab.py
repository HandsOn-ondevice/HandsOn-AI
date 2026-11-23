"""Portable bundle, response-only math and safe import tests. No CUDA training claims."""
import ast
import copy
import hashlib
import importlib.util
import json
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from baseline import ROOT, digest, read_json
from colab_local import import_adapter, read_export
from lora_data import PREPARED, encode_record, read_jsonl, verify_prepared

spec = importlib.util.spec_from_file_location("handson_cuda_test", ROOT / "colab/train_cuda.py")
cuda = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cuda)
OUTPUT = ROOT.parent / "HandsOn_Colab"


class BundleTests(unittest.TestCase):
    def test_exact_whitelist_no_models_tokens_cache_or_fixed_evaluation(self):
        expected = {"handson_colab/" + name for name in (
            "train_cuda.py", "requirements.txt", "contract.py", "bundle_manifest.json",
            "data/train.jsonl", "data/validation.jsonl", "data/system_prompt.txt",
            "data/original_lora_manifest.json", "data/reason_codes.json")}
        with zipfile.ZipFile(OUTPUT / "HandsOn_Colab_Upload.zip") as archive:
            self.assertEqual(set(archive.namelist()), expected)
            self.assertEqual(len(archive.namelist()), len(expected))
            for split in ("train", "validation"):
                self.assertEqual(archive.read("handson_colab/data/" + split + ".jsonl"), (PREPARED / (split + ".jsonl")).read_bytes())
            self.assertEqual(archive.read("handson_colab/train_cuda.py"), (ROOT / "colab/train_cuda.py").read_bytes())
            with tempfile.TemporaryDirectory() as temporary:
                archive.extractall(temporary)
                manifest, source, train, dev = cuda.verify_bundle(Path(temporary) / "handson_colab")
                self.assertEqual((len(train), len(dev)), (2450, 150))
                self.assertEqual(manifest["local_data_manifest_sha256"], digest(PREPARED / "manifest.json"))

    def test_notebook_is_unexecuted_parses_and_pins_zip(self):
        notebook = read_json(OUTPUT / "HandsOn_Llama_LoRA_Colab.ipynb")
        self.assertEqual(notebook["nbformat"], 4)
        code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(code), 10)
        for cell in code:
            self.assertIsNone(cell["execution_count"])
            self.assertEqual(cell["outputs"], [])
            ast.parse("".join(cell["source"]))
        self.assertIn(digest(OUTPUT / "HandsOn_Colab_Upload.zip"), "".join(code[2]["source"]))
        self.assertIn("get_device_capability", "".join(code[0]["source"]))
        self.assertIn("--preflight", "".join(code[7]["source"]))
        self.assertIn("--continue", "".join(code[8]["source"]))

    def test_all_2600_encodings_match_existing_assistant_mask_and_padding(self):
        from transformers import AutoTokenizer
        from baseline import MODEL_DIR
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
        for item in read_jsonl(PREPARED / "train.jsonl") + read_jsonl(PREPARED / "validation.jsonl"):
            original = encode_record(item, tokenizer, 1024)
            padded = cuda.encode(item, tokenizer, 640)
            n = len(original["input_ids"])
            self.assertEqual(padded["input_ids"][:n], original["input_ids"])
            self.assertEqual(padded["labels"][:n], original["labels"])
            self.assertEqual(padded["response_tokens"], original["response_tokens"])
            self.assertEqual(padded["labels"][n:], [-100] * (640 - n))
            self.assertEqual(padded["attention_mask"][n:], [0] * (640 - n))
            self.assertEqual(len(padded["input_ids"]), 640)

    def test_t4_uses_fp16_even_if_torch_reports_emulated_bf16(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties", return_value=types.SimpleNamespace(name="Tesla T4", total_memory=15 * 2**30)), \
             patch("torch.cuda.get_device_capability", return_value=(7, 5)), \
             patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertEqual(cuda.cuda_profile()["dtype"], "float16")

    def test_no_silent_cpu_training_fallback(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "NVIDIA GPU required"):
                cuda.cuda_profile()


class LossAndCheckpointTests(unittest.TestCase):
    def test_selected_logits_loss_and_adapter_gradients_equal_full_masked_ce(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(2026)
        base = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                   num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128))
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                     lora_dropout=0, target_modules=["q_proj", "v_proj"], bias="none"))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ids = torch.randint(0, 64, (1, 20))
        labels = ids.clone()
        labels[:, :7] = -100
        labels[:, 16:] = -100
        mask = torch.ones_like(ids)
        mask[:, 16:] = 0
        data = {"input_ids": ids, "attention_mask": mask, "labels": labels}
        original = model(**data, use_cache=False).loss
        original.backward()
        reference = {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
        model.zero_grad(set_to_none=True)
        selected = cuda.response_loss(model, data)
        selected.backward()
        torch.testing.assert_close(selected, original, atol=1e-6, rtol=1e-5)
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                torch.testing.assert_close(parameter.grad, reference[name], atol=1e-6, rtol=1e-4)
            else:
                self.assertIsNone(parameter.grad)
        optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-4)
        optimizer.step()
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        with tempfile.TemporaryDirectory() as temporary:
            state = {"global_step": 1, "next_offset": 8, "examples_seen": 8}
            saved = cuda.save_checkpoint(model, optimizer, scaler, temporary, state, cuda=False)
            cuda.check_checkpoint(saved)
            self.assertEqual(cuda.latest_checkpoint(Path(temporary)), saved)
            restored = torch.load(saved / "optimizer.pt", weights_only=True, map_location="cpu")
            self.assertEqual(restored["scaler"], scaler.state_dict())
            other = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1)
            other.load_state_dict(restored["optimizer"])
            self.assertEqual(other.param_groups[0]["lr"], 1e-4)
            with self.assertRaisesRegex(ValueError, "completed"):
                # This tiny model is NOT a genuine completed training run.
                cuda.write(Path(temporary) / "run_config.json", {})
                cuda.write(Path(temporary) / "status.json", {"status": "preflight_passed", "state": state})
                cuda.export(temporary)


class ImportTests(unittest.TestCase):
    def test_path_traversal_and_duplicate_members_rejected(self):
        for members in (("../../evil", "handson_adapter/adapter_config.json", "handson_adapter/export_manifest.json"),
                        ("handson_adapter/adapter_model.safetensors",) * 3):
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "bad.zip"
                with zipfile.ZipFile(path, "w") as archive:
                    for name in members:
                        archive.writestr(name, b"{}")
                with self.assertRaises(ValueError):
                    read_export(path)

    def test_fixture_import_isolated_and_failed_hash_rejected(self):
        """Use old smoke tensors ONLY as a synthetic importer fixture, never as a trained model."""
        source = verify_prepared()
        folder = ROOT / "lora_runs/smoke_20261024T165417_5def51"
        checkpoint = folder / read_json(folder / "latest_checkpoint.json")["path"]
        adapter = read_json(checkpoint / "adapter_config.json")
        adapter["base_model_name_or_path"] = source["base_repo"]
        adapter["revision"] = source["base_revision"]
        payload = {"adapter_config.json": json.dumps(adapter).encode(),
                   "adapter_model.safetensors": (checkpoint / "adapter_model.safetensors").read_bytes()}
        manifest = {"format": "hands-on-colab-export-v1", "SYNTHETIC_TEST_FIXTURE_NOT_A_REAL_TRAINING_RESULT": True,
                    "training_config": {"local_data_manifest_sha256": digest(PREPARED / "manifest.json"),
                    "base_repo": source["base_repo"], "base_revision": source["base_revision"],
                    "prompt_sha256": source["files"]["system_prompt.txt"], "epochs": 1, "fixed_evaluation_used": False},
                    "training_status": {"status": "complete", "state": {"global_step": 307, "examples_seen": 2450}},
                    "preflight": {"tested_updates_this_invocation": 30},
                    "files": {name: hashlib.sha256(value).hexdigest() for name, value in payload.items()}}
        with tempfile.TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "fixture.zip"
            def make_zip():
                with zipfile.ZipFile(archive_path, "w") as archive:
                    for name, value in payload.items():
                        archive.writestr("handson_adapter/" + name, value)
                    archive.writestr("handson_adapter/export_manifest.json", json.dumps(manifest))
            make_zip()
            # All output remains in TemporaryDirectory; never create a real imported/latest model.
            with patch("colab_local.IMPORTS", Path(temporary) / "isolated_imports"):
                imported = import_adapter(archive_path)
                self.assertTrue((imported / "adapter_model.safetensors").is_file())
            manifest["files"]["adapter_config.json"] = "0" * 64
            make_zip()
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_export(archive_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
