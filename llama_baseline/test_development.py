"""Split and prompt leakage tests; no pretrained inference or final-test rewriting."""
import copy
import csv
import io
import json
import unittest
from contextlib import redirect_stdout

from baseline import ROOT, build_messages, digest, read_json
from development import WithExamples, examples_messages, profile_inputs
from prepare_development import DEV, prepare, verify_development


class DevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = verify_development()
        cls.cases = read_json(DEV / "development_24.json")["cases"]
        cls.examples = read_json(DEV / "examples_8.json")["cases"]
        with (DEV / "development_reserved_150.csv").open(encoding="utf-8-sig", newline="") as handle:
            cls.reserved = list(csv.DictReader(handle))
        with (DEV / "train_commands_remaining.csv").open(encoding="utf-8-sig", newline="") as handle:
            cls.remaining = list(csv.DictReader(handle))

    def test_split_counts_and_training_only(self):
        self.assertEqual((len(self.reserved), len(self.remaining), len(self.cases), len(self.examples)), (150, 2450, 24, 8))
        self.assertEqual({row["split"] for row in self.reserved + self.remaining}, {"train"})
        self.assertTrue(all(case["source_split"] == "train" for case in self.cases + self.examples))

    def test_whole_template_groups_disjoint(self):
        reserved = {row["template_group"] for row in self.reserved}
        remaining = {row["template_group"] for row in self.remaining}
        self.assertFalse(reserved & remaining)
        self.assertFalse({case["template_group"] for case in self.cases} & {case["template_group"] for case in self.examples})

    def test_ids_and_text_disjoint(self):
        self.assertFalse({row["id"] for row in self.reserved} & {row["id"] for row in self.remaining})
        self.assertFalse({case["text"] for case in self.cases} & {case["text"] for case in self.examples})
        self.assertEqual(len({case["case_id"] for case in self.cases + self.examples}), 32)

    def test_development_sample_balanced(self):
        from collections import Counter
        counts = Counter(case["category"] for case in self.cases)
        self.assertEqual(len(counts), 8)
        self.assertEqual(set(counts.values()), {3})
        self.assertEqual(len({case["category"] for case in self.cases[:8]}), 8)

    def test_examples_only_from_remaining(self):
        ids = {row["id"] for row in self.remaining}
        self.assertTrue({case["case_id"] for case in self.examples} <= ids)

    def test_not_using_final_test_examples(self):
        fixed = read_json(ROOT / "data/evaluation_160.json")["cases"]
        self.assertFalse({case["case_id"] for case in fixed} & {case["case_id"] for case in self.cases + self.examples})
        self.assertFalse({case["text"] for case in fixed} & {case["text"] for case in self.cases + self.examples})

    def test_chat_uses_alternating_real_example_pairs(self):
        messages = examples_messages(self.examples)
        self.assertEqual(len(messages), 16)
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"] * 8)
        self.assertEqual(json.loads(messages[1]["content"]), self.examples[0]["expected"])

    def test_query_gold_never_added_by_wrapper(self):
        class Capture:
            def generate(self, messages):
                self.messages = messages
                return {"raw_output": "unchanged backend response"}
        backend = Capture()
        system, examples = profile_inputs("concise_8shot", self.examples)
        input_messages = build_messages("TARGET_QUERY_SENTINEL", {"session_state": "running"}, system)
        original = copy.deepcopy(input_messages)
        output = WithExamples(backend, examples).generate(input_messages)
        self.assertEqual(input_messages, original)
        self.assertEqual(output["raw_output"], "unchanged backend response")
        self.assertEqual(len(backend.messages), 18)
        target = json.loads(backend.messages[-1]["content"])
        self.assertEqual(set(target), {"context", "utterance"})
        self.assertNotIn("expected", target)
        self.assertEqual(target["utterance"], "TARGET_QUERY_SENTINEL")

    def test_only_examples_differ_between_concise_profiles(self):
        system0, examples0 = profile_inputs("concise", self.examples)
        system8, examples8 = profile_inputs("concise_8shot", self.examples)
        self.assertEqual(system0, system8)
        self.assertEqual(len(examples0), 0)
        self.assertEqual(len(examples8), 8)

    def test_reprepare_verifies_without_overwriting(self):
        before = digest(DEV / "manifest.json")
        with redirect_stdout(io.StringIO()):
            prepare()
        self.assertEqual(before, digest(DEV / "manifest.json"))
        verify_development()


if __name__ == "__main__":
    unittest.main(verbosity=2)
