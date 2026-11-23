"""V2 dataset/schedule/leakage/notebook tests; never claim a real v2 GPU result."""
import ast
import collections
import copy
import hashlib
import inspect
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from baseline import ROOT, digest, read_json
from lora_data import PREPARED, read_jsonl, read_csv
from prepare_development import DATASET
from v2.prepare_v2 import DATA, supplemental, training_plan, verify_v2
from v2.diagnose_trainfit import V2, verify_preserved
from v2.bundle_checks import verify, verify_plan
from v2.build_bundle import OUTPUT
from v2 import local, train_cuda


class V2DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = verify_v2()
        cls.train = read_jsonl(DATA / "train.jsonl")
        cls.extra = read_jsonl(DATA / "supplement_900.jsonl")
        cls.dev = read_jsonl(DATA / "validation.jsonl")
        cls.plan = read_json(DATA / "training_plan.json")

    def test_v1_models_evaluations_and_data_preserved(self):
        verify_preserved()

    def test_diagnostic_used_only_actual_training_rows_and_completed(self):
        cases = read_json(V2 / "trainfit_90.json")["cases"]
        original = {row["id"]: row for row in read_jsonl(PREPARED / "train.jsonl")}
        self.assertEqual(len(cases), 90)
        self.assertEqual(len({row["case_id"] for row in cases}), 90)
        for case in cases:
            row = original[case["case_id"]]
            self.assertEqual(case["expected"], json.loads(row["messages"][2]["content"]))
            self.assertEqual(case["text"], json.loads(row["messages"][1]["content"])["utterance"])
        result = read_json(V2 / "diagnostic_result.json")
        summary = read_json(ROOT / result["path"] / "summary.json")
        self.assertTrue(result["complete"])
        self.assertFalse(result["generalization_score"])
        self.assertEqual(summary["evaluated_count"], 90)
        self.assertEqual(summary["backend"]["adapter_sha256"], "b09f39fd7947672d874127735c00b888b8aadab1fcf5717afd6051f829a82717")

    def test_original_prefix_and_development_bytes_unchanged(self):
        self.assertEqual((len(self.train), len(self.extra), len(self.dev)), (3350, 900, 150))
        prefix = b"".join((DATA / "train.jsonl").read_bytes().splitlines(keepends=True)[:2450])
        self.assertEqual(prefix, (PREPARED / "train.jsonl").read_bytes())
        self.assertEqual((DATA / "validation.jsonl").read_bytes(), (PREPARED / "validation.jsonl").read_bytes())
        self.assertEqual((DATA / "system_prompt.txt").read_bytes(), (PREPARED / "system_prompt.txt").read_bytes())

    def test_supplement_count_frames_and_reproducibility(self):
        self.assertEqual(len({row["template_group"] for row in self.extra}), 180)
        counts = collections.Counter(row["function"] + "/" + row["intent"] for row in self.extra)
        self.assertEqual(counts["no_op/not_done"], 200)
        self.assertEqual(counts["no_op/negated"], 200)
        self.assertEqual(counts["clarification/ambiguous_action"], 200)
        self.assertEqual(self.extra, supplemental((DATA / "system_prompt.txt").read_text(encoding="utf-8")))
        self.assertTrue(all("assistant semantic review complete" in row["review_status"] for row in self.extra))

    def test_review_changes_are_limited_to_60_utterances_and_preserve_targets(self):
        draft = {row["id"]: row for row in read_jsonl(V2 / "data/supplement_900.jsonl")}
        changed = []
        for row in self.extra:
            old = draft[row["id"]]
            old_user, user = [json.loads(r["messages"][1]["content"]) for r in (old, row)]
            self.assertEqual(old_user["context"], user["context"])
            self.assertEqual(old["messages"][2], row["messages"][2])
            if old_user["utterance"] != user["utterance"]:
                changed.append(row["id"])
        report = read_json(DATA / "review_report.json")
        self.assertEqual(len(changed), 60)
        self.assertEqual(set(changed), {row["id"] for row in report["changes"]})
        self.assertEqual(report["status"], "reviewed")
        self.assertEqual(report["reviewer"], "Codex assistant")

    def test_corrected_targets_match_context_and_intent(self):
        for row in self.extra:
            user = json.loads(row["messages"][1]["content"])
            target = json.loads(row["messages"][2]["content"])
            frame = row["template_group"]
            if frame in {f"HV2_FRAME_negated_{n:02d}" for n in range(23, 29)}:
                self.assertIn(user["context"]["last_completed_step"]["title"], user["utterance"])
                self.assertNotIn(user["context"]["current_step"]["title"], user["utterance"])
                self.assertEqual((target["type"], target["reason"]), ("no_op", "negated"))
            if frame == "HV2_FRAME_not_done_16":
                self.assertNotIn("착각", user["utterance"])
                self.assertIn("완료 보고는 하지 않았어", user["utterance"])
                self.assertEqual(target["reason"], "not_done")
            if frame == "HV2_FRAME_positive_complete_08":
                self.assertNotIn("조건", user["utterance"])
                self.assertEqual(target["arguments"], {"action": "complete"})

    def test_negation_words_are_not_a_global_noop_rule(self):
        controls = [row for row in self.extra if json.loads(row["messages"][2]["content"])["type"] == "command"]
        self.assertTrue(any("말고" in json.loads(row["messages"][1]["content"])["utterance"] for row in controls))
        self.assertTrue(any("아니" in json.loads(row["messages"][1]["content"])["utterance"] for row in controls))

    def test_fixed_and_development_ids_groups_text_excluded(self):
        fixed = read_csv(DATASET / "eval_commands.csv") + read_csv(DATASET / "eval_procedures.csv")
        self.assertFalse({row["id"] for row in self.train} & {row["id"] for row in fixed + self.dev})
        self.assertFalse({row["template_group"] for row in self.train} & {row["template_group"] for row in self.dev})
        normalized = lambda text: "".join(text.split())
        protected = {normalized(row["utterance"]) for row in fixed}
        protected |= {normalized(json.loads(row["messages"][1]["content"])["utterance"]) for row in self.dev}
        self.assertFalse({normalized(json.loads(row["messages"][1]["content"])["utterance"]) for row in self.train} & protected)
        audit = read_json(DATA / "leakage_audit.json")
        self.assertGreater(audit["reserved_frame_endings_checked"], 0)
        self.assertEqual(audit["exact_id_text_group_overlap"], 0)

    def test_5160_exposures_are_not_5160_unique_examples(self):
        indices = verify_plan(self.plan, self.train)
        self.assertEqual((len(indices), len(set(indices))), (5160, 3350))
        counts = collections.Counter(json.loads(self.train[index]["messages"][2]["content"])["type"] for index in indices)
        self.assertEqual(dict(counts), {"command": 2580, "no_op": 1290, "clarification": 1290})
        self.assertEqual(self.plan, training_plan(self.train))
        self.assertEqual((5160 + 7) // 8, 645)

    def test_invalid_schedule_cannot_select_a_validation_row(self):
        bad = copy.deepcopy(self.plan)
        bad["indices"][0] = 3350
        with self.assertRaisesRegex(ValueError, "length/index"):
            verify_plan(bad, self.train)


class V2BundleTests(unittest.TestCase):
    def test_portable_zip_verifies_and_excludes_weights_and_fixed_test_examples(self):
        with zipfile.ZipFile(OUTPUT / "HandsOn_Colab_v2_Upload.zip") as archive:
            names = archive.namelist()
            self.assertFalse(any(name.endswith((".safetensors", ".pt")) or "/.cache/" in name or "/.venv/" in name for name in names))
            self.assertFalse(any("evaluation_" in name or "eval_commands" in name or "eval_procedures" in name for name in names))
            self.assertLess(sum(item.file_size for item in archive.infolist()), 32 * 2**20)
            self.assertEqual(archive.read("handson_colab/train_cuda.py"), (V2 / "train_cuda.py").read_bytes())
            self.assertEqual(archive.read("handson_colab/bundle_checks.py"), (V2 / "bundle_checks.py").read_bytes())
            with tempfile.TemporaryDirectory() as temporary:
                archive.extractall(temporary)
                root = Path(temporary) / "handson_colab"
                bundle, source, train, dev = verify(root)
                self.assertEqual((len(train), len(dev)), (3350, 150))
                self.assertEqual(bundle["v2_data_manifest_sha256"], digest(DATA / "manifest.json"))
                (root / "data/training_plan.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "changed"):
                    verify(root)

    def test_notebook_review_gate_v2_paths_and_hash(self):
        notebook = read_json(OUTPUT / "HandsOn_Llama_LoRA_v2_Colab.ipynb")
        cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(cells), 10)
        for cell in cells:
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
            ast.parse("".join(cell["source"]))
        self.assertIn(digest(OUTPUT / "HandsOn_Colab_v2_Upload.zip"), "".join(cells[2]["source"]))
        self.assertIn("HandsOn_Training_v2_reviewed_r1", "".join(cells[1]["source"]))
        self.assertIn("review_report.json", "".join(cells[6]["source"]))
        self.assertIn("v2-reviewed-r1", "".join(cells[6]["source"]))
        self.assertNotIn("I_REVIEWED_SUPPLEMENT", "".join(cells[6]["source"]))
        self.assertIn("--reviewed-supplement", "".join(cells[7]["source"]))
        self.assertIn("--reviewed-supplement", "".join(cells[8]["source"]))
        self.assertIn("HandsOn_Llama_LoRA_v2_result.zip", "".join(cells[9]["source"]))

    def test_v2_rejects_v1_export_and_uses_separate_imports(self):
        self.assertEqual(local.IMPORTS, ROOT / "v2/imports")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "wrong-version.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for name in ("adapter_config.json", "adapter_model.safetensors"):
                    archive.writestr("handson_adapter/" + name, b"{}")
                archive.writestr("handson_adapter/export_manifest.json", json.dumps({"format": "hands-on-colab-export-v1"}))
            with self.assertRaisesRegex(ValueError, "version"):
                local.read_export(path)

    def test_memory_efficient_loss_implementation_preserved(self):
        # The selected causal prediction positions were checked for exact loss/gradient
        # equivalence against full CE in test_colab. V2 keeps that same implementation.
        import importlib.util
        spec = importlib.util.spec_from_file_location("v1_reference_cuda_core", ROOT / "colab/train_cuda.py")
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
        self.assertEqual(inspect.getsource(train_cuda.response_loss), inspect.getsource(previous.response_loss))
        self.assertEqual(inspect.getsource(train_cuda.cuda_profile), inspect.getsource(previous.cuda_profile))

    def test_export_import_fixture_in_temporary_directory_only(self):
        # This is NOT a trained v2 model. Reuse v1 tensor bytes solely to test the
        # versioned file format and import routing. No fake result persists.
        source = read_json(PREPARED / "manifest.json")
        v1 = ROOT / "colab_imports" / read_json(ROOT / "colab_imports/latest_completed.json")["path"]
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "SYNTHETIC_FORMAT_FIXTURE_NOT_A_REAL_V2_RUN"
            run.mkdir()
            checkpoint = run / "checkpoint-fixture"
            checkpoint.mkdir()
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (checkpoint / name).write_bytes((v1 / name).read_bytes())
            state = {"global_step": 645, "next_offset": 5160, "examples_seen": 5160}
            train_cuda.write(checkpoint / "state.json", state)
            (checkpoint / "optimizer.pt").write_bytes(b"TEST FIXTURE ONLY; never loaded")
            train_cuda.write(checkpoint / "manifest.json", {"files": {
                name: digest(checkpoint / name) for name in
                ("adapter_config.json", "adapter_model.safetensors", "state.json", "optimizer.pt")}})
            train_cuda.write(run / "latest_checkpoint.json", {"path": checkpoint.name})
            train_cuda.write(run / "run_config.json", {
                "TEST_FIXTURE_NOT_REAL_TRAINING": True, "local_data_manifest_sha256": digest(PREPARED / "manifest.json"),
                "v2_data_manifest_sha256": digest(DATA / "manifest.json"), "unique_training_count": 3350,
                "base_repo": source["base_repo"], "base_revision": source["base_revision"],
                "prompt_sha256": source["files"]["system_prompt.txt"], "epochs": 1, "fixed_evaluation_used": False})
            train_cuda.write(run / "status.json", {"status": "complete", "state": state, "TEST_FIXTURE": True})
            train_cuda.write(run / "validation.json", {"TEST_FIXTURE": True})
            train_cuda.write(run / "preflight_pass.json", {"tested_updates_this_invocation": 30, "TEST_FIXTURE": True})
            archive = train_cuda.export(run)
            with patch.object(local, "IMPORTS", Path(temporary) / "isolated-imports"):
                imported = local.import_adapter(archive)
                self.assertEqual((imported / "adapter_model.safetensors").read_bytes(), (v1 / "adapter_model.safetensors").read_bytes())
            verify_preserved()


if __name__ == "__main__":
    unittest.main(verbosity=2)
