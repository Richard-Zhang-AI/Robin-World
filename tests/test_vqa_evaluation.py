import importlib.util
import json
import os
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import blink_val


class TestBlinkScoring(unittest.TestCase):
    def test_partial_scoring_requires_explicit_smoke_mode(self):
        key = next(iter(blink_val.VAL_IDS))
        example = dict(row=dict(key=key, category=blink_val.VAL_IDS[key], gold="B"), pred="(B)")
        with self.assertRaisesRegex(ValueError, "1,901"):
            blink_val.score_blink([example])
        with self.assertRaisesRegex(ValueError, "distinct"):
            blink_val.score_blink([example, example], smoke=True)
        result = blink_val.score_blink([example], smoke=True)
        self.assertTrue(result["smoke_test"])
        self.assertEqual(result["micro_pct"], 100)
        self.assertNotIn("macro_pct", result)

    def test_full_macro_weights_each_task_equally(self):
        rows = [
            dict(row=dict(key=key, category=task, gold="A"), pred="A" if task == "Counting" else "B")
            for key, task in blink_val.VAL_IDS.items()
        ]
        scores = blink_val.score_blink(rows)
        self.assertEqual(scores["n"], 1901)
        self.assertEqual(scores["macro_pct"], round(100 / 14, 2))
        self.assertEqual(scores["micro_pct"], round(100 * 120 / 1901, 2))


@unittest.skipUnless(importlib.util.find_spec("torch"), "eval_vqa requires torch")
class TestVQAEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Bundled scorer imports add vendor paths, including a second tests package.
        for change in (patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ)):
            change.start()
            cls.addClassCleanup(change.stop)
        from scripts import eval_vqa

        cls.ev = eval_vqa
        eval_vqa.ensure_runtime_paths()

    def test_mmsi_relative_and_absolute_paths_keep_panel_order(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "easi_all_images/mmsi_bench"
            folder.mkdir(parents=True)
            Image.new("RGB", (24, 24), "blue").save(folder / "second.png")
            Image.new("RGB", (24, 24), "red").save(root / "first.png")
            row = dict(original_images=[str(root / "first.png"), "second.png"])
            (folder / "manifest.jsonl").write_text(json.dumps(row))
            rows = self.ev.load_benchmark_rows("mmsi_full", root)
            images = list(self.ev.iter_vqa_cogt_images({"mmsi_full": rows}, root, 32, 0, 1))
            self.assertEqual([im.getpixel((0, 0)) for im in images], [(255, 0, 0), (0, 0, 255)])

    def test_missing_cv_backend_fails_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "official_evaluator.*source.json"):
                self.ev._load_scorer("cvbench_full", Path(tmp))

    def test_shards_only_use_current_collective(self):
        def gather(local, shards, dst):
            shards[:] = [local, [{"id": 2}]]

        with patch("torch.distributed.gather_object", side_effect=gather):
            self.assertEqual(self.ev._gather_shards([{"id": 1}], 0, 2), [{"id": 1}, {"id": 2}])

    def test_cv_aggregation_keeps_micro_separate(self):
        from cogt_cvbench_score import summarize

        rows = [dict(source=source, is_correct=source == "Omni3D")
                for source in ("ADE20K", "COCO", "COCO", "Omni3D", "Omni3D")]
        old = {"cv_bench_default_aggregate_results": lambda _: .5, "cv_bench_aggregate_results": lambda _: .4}
        new = {"cv_bench_aggregate_results": lambda _: .5}
        for scorer in (old, new):
            result = summarize(scorer, rows)
            self.assertEqual(result["official_source_balanced_pct"], 50)
            self.assertEqual(result["micro_pct"], 40)
            self.assertIsNone(summarize(scorer, rows[:1])["official_source_balanced_pct"])
