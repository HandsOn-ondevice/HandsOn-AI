"""Data and packaging tests only; no inference, training, network, or real import."""
import ast
import collections
import copy
import inspect
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from baseline import ROOT, digest, read_json
from lora_data import PREPARED, read_jsonl, read_csv
from prepare_development import DATASET, DEV
from contract import parse_prediction
from v2.prepare_v2 import DATA as PARENT
from v2 import train_cuda as old_trainer
from v3.prepare_v3 import DATA, V3, verify_v3, verify_preserved, normalized, review
from v3.examples import supplemental
from v3.bundle_checks import verify, verify_plan, member
from v3.build_bundle import OUTPUT
from v3 import local, train_cuda


class V3DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = verify_v3()
        cls.train = read_jsonl(DATA / "train.jsonl")
        cls.extra = read_jsonl(DATA / "supplement_240.jsonl")
        cls.dev = read_jsonl(DATA / "validation.jsonl")
        cls.plan = read_json(DATA / "training_plan.json")

    def test_existing_models_results_and_files_preserved(self):
        self.assertGreater(len(verify_preserved()), 100)

    def test_original_prefixes_and_frozen_prompt_validation(self):
        lines = (DATA / "train.jsonl").read_bytes().splitlines(keepends=True)
        self.assertEqual((len(lines), len(self.extra), len(self.dev)), (3590, 240, 150))
        self.assertEqual(b"".join(lines[:3350]), (PARENT / "train.jsonl").read_bytes())
        self.assertEqual(b"".join(lines[:2450]), (PREPARED / "train.jsonl").read_bytes())
        for name in ("system_prompt.txt", "validation.jsonl"):
            self.assertEqual((DATA / name).read_bytes(), (PREPARED / name).read_bytes())
        self.assertEqual(self.manifest["prompt_sha256"], "a7db1f3698c37f28351a0f0102d39edb3853567241daa48e4e3059f1ed84c46c")

    def test_supplement_reproducible_and_reviewed(self):
        self.assertEqual(self.extra, supplemental((DATA / "system_prompt.txt").read_text()))
        self.assertEqual(review(self.extra), read_json(DATA / "review_report.json"))
        self.assertEqual(len({r["template_group"] for r in self.extra}), 60)
        self.assertEqual(collections.Counter(r["contrast_family"] for r in self.extra), {
            "complete_validate": 48, "pause_record": 40, "repeat_help": 40,
            "start_validate": 24, "undo_previous": 24, "not_done_negated": 32,
            "ambiguous_procedure": 16, "ambiguous_history": 8, "ambiguous_multiple": 8})

    def test_contrast_pairs_have_two_distinct_targets(self):
        groups = collections.defaultdict(list)
        for r in self.extra: groups[r["contrast_pair"]].append(r)
        self.assertEqual(len(groups), 120)
        for pair in groups.values():
            self.assertEqual({r["contrast_side"] for r in pair}, {0, 1})
            self.assertNotEqual(pair[0]["messages"][2], pair[1]["messages"][2])

    def test_all_targets_valid_and_no_gold_in_input(self):
        reasons = read_json(ROOT / "data/reason_codes.json")
        for r in self.train + self.dev:
            self.assertEqual([m["role"] for m in r["messages"]], ["system", "user", "assistant"])
            self.assertEqual(set(json.loads(r["messages"][1]["content"])), {"context", "utterance"})
            parse_prediction(r["messages"][2]["content"], reasons)

    def test_context_and_reason_definitions(self):
        for r in self.extra:
            u = json.loads(r["messages"][1]["content"])
            a = json.loads(r["messages"][2]["content"])
            c = u["context"]
            if a["reason"] == "missing_procedure":
                self.assertIsNone(c["selected_procedure"])
                self.assertEqual(c["session_state"], "ready")
            elif a["reason"] == "ambiguous_action":
                self.assertIsNotNone(c["selected_procedure"])
            if a["arguments"].get("action") == "start":
                self.assertEqual(c["session_state"], "ready")
                self.assertIsNone(c["current_step"])
            if a["function"] == "validate_current_step":
                self.assertEqual(c["session_state"], "running")
                self.assertIsNotNone(c["current_step"])
            if a["function"] == "record_observation":
                self.assertIn(a["arguments"]["text"], u["utterance"])
            if r["contrast_family"] == "not_done_negated":
                self.assertEqual(a["reason"], "not_done" if r["contrast_side"] == 0 else "negated")
            self.assertIsNone(re.search(r"점검(?:는|를|가|야)|확인를", u["utterance"]))

    def test_negation_words_do_not_force_noop(self):
        positives = [json.loads(r["messages"][1]["content"])["utterance"] for r in self.extra
                     if json.loads(r["messages"][2]["content"])["type"] == "command"]
        self.assertTrue(any("말고" in s for s in positives))
        self.assertTrue(any("아니" in s for s in positives))

    def test_protected_ids_groups_and_normalized_text_excluded(self):
        fixed = read_csv(DATASET / "eval_commands.csv") + read_csv(DATASET / "eval_procedures.csv")
        for key in ("id", "template_group"):
            self.assertFalse({r[key] for r in self.train} & {r[key] for r in fixed + self.dev})
        protected = {normalized(r["utterance"]) for r in fixed}
        protected.update(normalized(json.loads(r["messages"][1]["content"])["utterance"]) for r in self.dev)
        for path in (ROOT / "data").glob("evaluation_*.json"):
            protected.update(normalized(c["text"]) for c in read_json(path)["cases"])
        self.assertFalse({normalized(json.loads(r["messages"][1]["content"])["utterance"]) for r in self.train} & protected)
        audit = read_json(DATA / "leakage_audit.json")
        self.assertEqual(audit["exact_id_text_group_overlap"], 0)
        self.assertEqual(audit["near_duplicate_flags"], [])
        self.assertEqual(audit["fixed_template_group_overlap"], 0)

    def test_development_24_is_subset_not_an_independent_test(self):
        cases = read_json(DEV / "development_24.json")["cases"]
        self.assertEqual(len(cases), 24)
        self.assertTrue({c["case_id"] for c in cases} <= {r["id"] for r in self.dev})

    def test_training_schedule_is_only_training_and_covers_all(self):
        indices = verify_plan(self.plan, self.train)
        self.assertEqual((len(indices), len(set(indices))), (5512, 3590))
        self.assertEqual((len(indices) + 7) // 8, 689)
        self.assertEqual(self.manifest["padding_length"], 640)
        self.assertLessEqual(self.manifest["max_tokens"], 640)

    def test_out_of_range_and_bool_schedule_indices_rejected(self):
        for invalid in (3590, -1, True):
            plan = copy.deepcopy(self.plan)
            plan["indices"][0] = invalid
            with self.assertRaisesRegex(ValueError, "length/index"):
                verify_plan(plan, self.train)


class V3BundleTests(unittest.TestCase):
    def test_zip_portable_integrity_and_tamper_rejection(self):
        with zipfile.ZipFile(OUTPUT / "HandsOn_Colab_v3_Upload.zip") as z:
            for name in z.namelist():
                self.assertFalse(".." in Path(name).parts or Path(name).is_absolute())
                self.assertFalse(any(s in name for s in (".safetensors", ".pt", "evaluation_", "eval_commands", "eval_procedures", ".venv", ".cache")))
            self.assertEqual(z.read("handson_colab/train_cuda.py"), (V3 / "train_cuda.py").read_bytes())
            self.assertEqual(z.read("handson_colab/bundle_checks.py"), (V3 / "bundle_checks.py").read_bytes())
            with tempfile.TemporaryDirectory() as temp:
                z.extractall(temp)
                root = Path(temp) / "handson_colab"
                bundle, _, train, dev = verify(root)
                self.assertEqual((len(train), len(dev)), (3590, 150))
                self.assertEqual(bundle["v3_data_manifest_sha256"], digest(DATA / "manifest.json"))
                (root / "data/training_plan.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "changed"): verify(root)

    def test_unsafe_member_rejected(self):
        for name in ("../secret", "/secret"):
            with self.assertRaisesRegex(ValueError, "Unsafe"): member(Path("/tmp"), name)

    def test_notebook_syntax_paths_hash_and_gates(self):
        notebook = read_json(OUTPUT / "HandsOn_Llama_LoRA_v3_Colab.ipynb")
        cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), 10)
        sources = ["".join(c["source"]) for c in cells]
        for c, s in zip(cells, sources):
            ast.parse(s)
            self.assertIsNone(c["execution_count"])
            self.assertEqual(c["outputs"], [])
        self.assertIn("HandsOn_Training_v3_reviewed_r1", sources[1])
        self.assertIn(digest(OUTPUT / "HandsOn_Colab_v3_Upload.zip"), sources[2])
        self.assertIn("v3-reviewed-r1", sources[6])
        self.assertIn("RESUME_RUN = ''", sources[6])
        for i in (7, 8): self.assertIn("--reviewed-supplement", sources[i])
        self.assertIn("HandsOn_Llama_LoRA_v3_result.zip", sources[9])
        whole = json.dumps(notebook, ensure_ascii=False)
        self.assertNotIn("run.sh v3-evaluate", whole)
        self.assertIn("v3/run.sh evaluate --suite 150", whole)

    def test_cuda_math_and_precision_same_as_v2(self):
        for name in ("response_loss", "cuda_profile", "encode", "autocast"):
            self.assertEqual(inspect.getsource(getattr(train_cuda, name)), inspect.getsource(getattr(old_trainer, name)))
        source = inspect.getsource(train_cuda.train)
        self.assertIn('"rank": 8, "alpha": 16, "dropout": 0.05, "learning_rate": 1e-4', source)
        self.assertIn('"optimizer_steps": math.ceil(5512 / 8)', source)

    def test_separate_import_routing_and_reject_previous_exports(self):
        self.assertEqual(local.IMPORTS, ROOT / "v3/imports")
        self.assertIn("v3/run.sh evaluate", inspect.getsource(local.import_adapter))
        with tempfile.TemporaryDirectory() as temp:
            for version in ("v1", "v2"):
                path = Path(temp) / (version + ".zip")
                with zipfile.ZipFile(path, "w") as z:
                    for name in ("adapter_config.json", "adapter_model.safetensors"):
                        z.writestr("handson_adapter/" + name, b"{}")
                    z.writestr("handson_adapter/export_manifest.json", json.dumps({"format": "hands-on-colab-export-" + version}))
                with self.assertRaisesRegex(ValueError, "version"): local.read_export(path)

    def test_export_import_roundtrip_temporary_fixture_not_trained_v3(self):
        # Reuse existing tensors ONLY for format testing; never create a fake real v3 run.
        source = read_json(PREPARED / "manifest.json")
        v2 = ROOT / "v2/imports" / read_json(ROOT / "v2/imports/latest_completed.json")["path"]
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "FORMAT_FIXTURE_NOT_REAL_V3_TRAINING"
            checkpoint = run / "checkpoint-fixture"
            checkpoint.mkdir(parents=True)
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (checkpoint / name).write_bytes((v2 / name).read_bytes())
            state = {"global_step": 689, "next_offset": 5512, "examples_seen": 5512}
            train_cuda.write(checkpoint / "state.json", state)
            (checkpoint / "optimizer.pt").write_bytes(b"TEST FIXTURE NEVER LOADED")
            train_cuda.write(checkpoint / "manifest.json", {"files": {name: digest(checkpoint / name)
                for name in ("adapter_config.json", "adapter_model.safetensors", "state.json", "optimizer.pt")}})
            train_cuda.write(run / "latest_checkpoint.json", {"path": checkpoint.name})
            train_cuda.write(run / "run_config.json", {
                "TEST_FIXTURE_NOT_REAL_TRAINING": True, "local_data_manifest_sha256": digest(PREPARED / "manifest.json"),
                "v3_data_manifest_sha256": digest(DATA / "manifest.json"), "unique_training_count": 3590,
                "base_repo": source["base_repo"], "base_revision": source["base_revision"],
                "prompt_sha256": source["files"]["system_prompt.txt"], "epochs": 1, "fixed_evaluation_used": False})
            train_cuda.write(run / "status.json", {"status": "complete", "state": state, "TEST_FIXTURE": True})
            train_cuda.write(run / "validation.json", {"TEST_FIXTURE": True})
            train_cuda.write(run / "preflight_pass.json", {"tested_updates_this_invocation": 30, "TEST_FIXTURE": True})
            archive = train_cuda.export(run)
            with patch.object(local, "IMPORTS", Path(temp) / "temporary-imports"):
                imported = local.import_adapter(archive)
                self.assertEqual((imported / "adapter_model.safetensors").read_bytes(), (v2 / "adapter_model.safetensors").read_bytes())
            verify_preserved()


if __name__ == "__main__":
    unittest.main(verbosity=2)
