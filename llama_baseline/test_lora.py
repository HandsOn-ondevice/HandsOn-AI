"""Leakage, loss masking and real tiny-model adapter/checkpoint tests; no final-test inference."""
import json
import tempfile
import unittest
from pathlib import Path

from baseline import MODEL_DIR, read_json
from lora import (checkpoint, configure_lora, epoch_order, snapshot_adapter,
                  update_lr, verify_checkpoint, verify_reload)
from lora_data import (PREPARED, audit_split, encode_record, read_csv, read_jsonl,
                       verify_prepared)
from prepare_development import DATASET, DEV, verify_development


class LoRADataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.manifest = verify_prepared()
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
        cls.train = read_jsonl(PREPARED / "train.jsonl")
        cls.validation = read_jsonl(PREPARED / "validation.jsonl")

    def test_counts_and_existing_split_identical(self):
        self.assertEqual((len(self.train), len(self.validation)), (2450, 150))
        self.assertEqual({row["id"] for row in self.train}, {row["id"] for row in read_csv(DEV / "train_commands_remaining.csv")})
        self.assertEqual({row["id"] for row in self.validation}, {row["id"] for row in read_csv(DEV / "development_reserved_150.csv")})

    def test_audit_all_fixed_evaluation_excluded(self):
        audit_split(read_csv(DEV / "train_commands_remaining.csv"), read_csv(DEV / "development_reserved_150.csv"),
                    read_csv(DATASET / "eval_commands.csv") + read_csv(DATASET / "eval_procedures.csv"))

    def test_leakage_rejected(self):
        row = {"id": "a", "utterance": "같은 문장", "template_group": "group-a"}
        other = {"id": "b", "utterance": "다른 문장", "template_group": "group-b"}
        with self.assertRaisesRegex(ValueError, "template"):
            audit_split([row], [{**other, "template_group": "group-a"}], [])
        with self.assertRaisesRegex(ValueError, "ID leakage"):
            audit_split([row], [], [{**other, "id": "a"}])
        with self.assertRaisesRegex(ValueError, "utterance"):
            audit_split([row], [], [{**other, "utterance": "같 은 문 장"}])

    def test_every_label_is_assistant_only_and_ends_in_eot(self):
        for record in self.train + self.validation:
            item = encode_record(record, self.tokenizer, self.manifest["max_length"])
            prefix = self.tokenizer.apply_chat_template(record["messages"][:2], add_generation_prompt=True)
            n = len(prefix)
            self.assertEqual(item["labels"][:n], [-100] * n)
            self.assertEqual(item["labels"][n:], item["input_ids"][n:])
            self.assertEqual(self.tokenizer.decode(item["input_ids"][n:], skip_special_tokens=True), record["messages"][2]["content"])
            self.assertEqual(item["input_ids"][-1], self.tokenizer.convert_tokens_to_ids("<|eot_id|>"))
            self.assertEqual(item["response_tokens"], len(item["input_ids"]) - n)

    def test_no_silent_truncation(self):
        with self.assertRaisesRegex(ValueError, "No truncation"):
            encode_record(self.train[0], self.tokenizer, 32)

    def test_query_has_no_gold(self):
        for record in self.train:
            user = json.loads(record["messages"][1]["content"])
            self.assertEqual(set(user), {"context", "utterance"})

    def test_epoch_orders_and_short_last_accumulation(self):
        a = epoch_order(2450, 42, 0)
        self.assertEqual(sorted(a), list(range(2450)))
        self.assertEqual(a, epoch_order(2450, 42, 0))
        self.assertNotEqual(a, epoch_order(2450, 42, 1))
        groups = [a[index:index+8] for index in range(0, len(a), 8)]
        self.assertEqual((len(groups), len(groups[-1])), (307, 2))

    def test_learning_rate_is_finite_and_positive(self):
        rates = [update_lr(step, 307, 16, 1e-4) for step in range(1, 308)]
        self.assertTrue(all(0 < value <= 1e-4 for value in rates))
        self.assertGreater(rates[15], rates[0])
        self.assertLess(rates[-1], rates[15])


class TinyAdapterTests(unittest.TestCase):
    def test_backward_frozen_base_save_reload_and_optimizer_resume(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(7)
        base = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128))
        frozen = {key: tensor.detach().clone() for key, tensor in base.state_dict().items()}
        model = configure_lora(base, rank=2, alpha=4, dropout=0)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        before = snapshot_adapter(model)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=1e-3, foreach=False)
        ids = torch.randint(0, 64, (1, 12))
        labels = ids.clone()
        labels[:, :6] = -100
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters() if "lora_" not in name))
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in parameters))
        optimizer.step()
        after = snapshot_adapter(model)
        self.assertTrue(any(not torch.equal(before[key], after[key]) for key in before))
        # LoRA wrappers change key names; the underlying base tensors remain untouched.
        for name, parameter in model.named_parameters():
            if "lora_" not in name:
                original_name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                self.assertTrue(torch.equal(parameter.detach(), frozen[original_name]))
        with tempfile.TemporaryDirectory() as directory:
            folder = checkpoint(model, optimizer, Path(directory),
                                {"global_step": 1, "epoch": 0, "next_offset": 1, "examples_committed": 1}, "cpu")
            verify_checkpoint(folder)
            restored = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True)
            optimizer2 = torch.optim.AdamW(parameters, lr=1, foreach=False)
            optimizer2.load_state_dict(restored["optimizer"])
            self.assertEqual(optimizer2.param_groups[0]["lr"], 1e-3)
            for left, right in zip(optimizer.state.values(), optimizer2.state.values()):
                self.assertTrue(torch.equal(left["exp_avg"], right["exp_avg"]))
            model.gradient_checkpointing_disable()
            reloaded = verify_reload(model, folder)
            self.assertEqual(snapshot_adapter(reloaded).keys(), after.keys())
            adapter_file = folder / "adapter_model.safetensors"
            adapter_file.write_bytes(adapter_file.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_checkpoint(folder)
        verify_development()


if __name__ == "__main__":
    unittest.main(verbosity=2)
