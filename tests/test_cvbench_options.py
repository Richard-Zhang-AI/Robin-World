import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "eval_vqa requires torch")
class TestCVBenchOptions(unittest.TestCase):
    def test_option_counts(self):
        from scripts.eval_vqa import _infer_valid_letters

        for count in range(2, 7):
            labels = list("ABCDEF"[:count])
            prompt = "\n".join(f"({label}) {i}" for i, label in enumerate(labels))
            self.assertEqual(_infer_valid_letters(prompt), labels)
            self.assertEqual(_infer_valid_letters("How many?", list(range(count))), labels)
        self.assertEqual(_infer_valid_letters("A. left\nB. right"), ["A", "B"])

    def test_sixth_option_token_group(self):
        from scripts.eval_vqa import _build_option_token_groups

        def tokenizer(text, *, add_special_tokens):
            ids = {"F": [37], "(F": [7832], " F": [434], "f": [69]}
            return {"input_ids": ids.get(text, [0])}

        groups = _build_option_token_groups(tokenizer)
        self.assertEqual(set(groups), set("ABCDEF"))
        self.assertEqual(groups["F"], [37, 69, 434, 7832])


class TestCVBenchSplit(unittest.TestCase):
    @staticmethod
    def rows():
        return [
            dict(key="cv:0", category="2D/Count", source_dataset="ADE20K Validation Set", gold="(A)", image="a.jpg"),
            dict(key="cv:633", category="2D/Count", source_dataset="COCO 2017 Validation Set", gold="(B)", image="c.jpg"),
            dict(key="cv:1438", category="3D/Depth", source_dataset="Omni3D_Hypersim", gold="(A)", image="h.jpg"),
        ]

    def test_three_source_subset_requires_limit(self):
        from scripts.prepare_cvbench import validate_cvbench

        rows = self.rows()
        with self.assertRaisesRegex(ValueError, "2,638"):
            validate_cvbench(rows)
        validate_cvbench(rows, smoke=True)
        with self.assertRaisesRegex(ValueError, "distinct"):
            validate_cvbench(rows + [dict(rows[0], key="other:000", image="z.jpg")], smoke=True)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            validate_cvbench(rows + [dict(rows[0], key="cv:1")], smoke=True)

    def test_duplicate_indices_and_changed_answers_fail_at_full_size(self):
        from scripts.prepare_cvbench import SIZE, validate_cvbench

        rows = [dict(self.rows()[0], key=f"cv:{i}", image=f"{i}.jpg") for i in range(SIZE)]
        with self.assertRaisesRegex(ValueError, "differ from the published split"):
            validate_cvbench(rows)
        rows[-1]["key"] = "cv:0"
        with self.assertRaisesRegex(ValueError, "distinct"):
            validate_cvbench(rows)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "eval_vqa requires torch")
    def test_smoke_cannot_return_official_score_even_with_all_sources(self):
        from pathlib import Path
        from unittest.mock import patch
        import os
        import sys

        with patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ):
            from scripts import eval_vqa

            eval_vqa.ensure_runtime_paths()
            scorer = {"cv_bench_process_results": lambda doc, pred: {
                "cv_bench_acc": {"source": doc["source"], "is_correct": doc["answer"].strip("()") == pred[0]}
            }}
            predictions = [dict(row=r, pred="A") for r in self.rows()]
            with patch.object(eval_vqa, "_load_scorer", return_value=scorer):
                score = eval_vqa.score_official("cvbench_full", predictions, Path("."), smoke=True)
                self.assertTrue(score["smoke_test"])
                self.assertIsNone(score["official_pct"])
                self.assertEqual(score["micro_pct"], 66.67)
