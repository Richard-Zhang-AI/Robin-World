"""NYUv2 camera provenance, image selection, and CoGT prediction tests."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.nyu654 import image_indices, load_vfov_predictions


class TestNYUCameraJSON(unittest.TestCase):
    def test_selection_matches_sharded_evaluation(self):
        self.assertEqual(image_indices(3), [0, 326, 653])
        shards = [image_indices(654, r, 16) for r in range(16)]
        self.assertEqual(sorted(i for shard in shards for i in shard), list(range(654)))
        with self.assertRaises(ValueError):
            image_indices(0)
        with self.assertRaises(ValueError):
            image_indices(654, 2, 2)

    def test_only_selected_indices_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cameras.json"
            rows = {str(i): {"cogt_sym_blend": [0, 0, 51.3]} for i in image_indices(2)}
            path.write_text(json.dumps(rows))
            self.assertEqual(load_vfov_predictions(path, image_indices(2)), {0: 51.3, 653: 51.3})
            with self.assertRaisesRegex(ValueError, "index 1"):
                load_vfov_predictions(path, image_indices())

    def test_invalid_camera_file_or_angle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cameras.json"
            with self.assertRaises(FileNotFoundError):
                load_vfov_predictions(path, [0])
            for val in (None, True, "53", 0, -1, 180, 181, float("nan"), float("inf")):
                path.write_text(json.dumps({"0": {"cogt_sym_blend": [0, 0, val]}}))
                with self.subTest(val=val), self.assertRaisesRegex(ValueError, "index 0"):
                    load_vfov_predictions(path, [0])
            for raw in ('{"0": {}, "0": {}}', '[]', '{"0":{"cogt_sym_blend":[0,0]}}', 'null'):
                path.write_text(raw)
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    load_vfov_predictions(path, [0])


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is required for NYUv2 evaluation")
class TestNYUEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from scripts import eval_nyu654_gate4, predict_nyu654_vfov

        cls.torch = torch
        cls.gate = eval_nyu654_gate4
        cls.predict = predict_nyu654_vfov
        cls.predict.ensure_runtime_paths()

    def test_missing_prediction_stops_before_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kwargs = dict(data_root=root, out_dir=root, rank=0, world=1, limit=1)
            with patch.object(self.gate, "load_qwen_for_generation") as load:
                with self.assertRaises(FileNotFoundError):
                    self.gate.run_worker(None, vfov_json=None, **kwargs)
                path = root / "invalid.json"
                path.write_text("{}")
                with self.assertRaisesRegex(ValueError, "index 0"):
                    self.gate.run_worker(None, vfov_json=path, **kwargs)
                with self.assertRaises(ValueError):
                    self.gate.run_worker(None, vfov_json=path, use_gt_vfov=True, **kwargs)
                load.assert_not_called()

    def test_comparison_separate_from_predicted_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["gate4", "--release-root", tmp, "--aggregate", "--world", "1"]
            with patch.object(self.gate, "aggregate") as aggregate:
                with patch.object(sys, "argv", argv):
                    self.gate.main()
                with patch.object(sys, "argv", argv + ["--use-gt-vfov"]):
                    self.gate.main()
            predicted, annotated = aggregate.call_args_list
            self.assertEqual(predicted.kwargs["expected_source"], "predicted")
            self.assertEqual(annotated.kwargs["expected_source"], "annotated")
            self.assertNotEqual(predicted.args[0], annotated.args[0])
            self.assertNotEqual(predicted.args[3], annotated.args[3])

    def test_mixed_or_unlabeled_shards_rejected_by_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dsine.r00.pt").touch()
            rows = [{"idx": i} for i in range(654)]
            for source in (None, "annotated"):
                if source:
                    for row in rows:
                        row.update(vfov_source="predicted", vfov_deg=50)
                    rows[-1]["vfov_source"] = source
                (root / "moge.r00.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaisesRegex(ValueError, "provenance"):
                    self.gate.aggregate(root, 1, root / "ckpt", root / "out.json", expected_source="predicted")

    def test_predicts_from_original_moge_rgb_without_labels(self):
        from spatialwm_state.understanding.puffin import crop_vfov

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data_moge").mkdir()
            image = self.torch.zeros((3, 480, 640), dtype=self.torch.uint8)
            image[0, :, :320] = 255
            self.torch.save({"image": image}, root / "data_moge/0653.pt")
            (square, sq_kept), (native, nt_kept) = self.predict.image_views(root, 653)
            maps = object()
            # Symmetric Direct gives 40° and 60°, geometry-conditioned gives 50° and 70°.
            angles = [39, 41, 59, 61, 50, 70]
            views = [sq_kept, sq_kept, nt_kept, nt_kept, sq_kept, nt_kept]
            values = [[(0, 0, crop_vfov(v, k))] for v, k in zip(angles, views)]
            with patch.object(self.predict, "_predict_batch", side_effect=values) as predict:
                out = self.predict.predict_batch(None, [], maps, root, [653])
            self.assertAlmostEqual(out["653"]["cogt_sym_blend"][2], 61.0)
            calls = predict.call_args_list
            self.assertEqual(calls[0].args[2][0].size, square.size)
            self.assertEqual(calls[2].args[2][0].size, native.size)
            self.assertEqual(calls[0].args[2][0].getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(calls[1].args[2][0].getpixel((0, 0)), (0, 0, 0))
            self.assertIs(calls[4].args[3], maps)
            self.assertIs(calls[5].args[3], maps)
            with patch.object(self.predict, "_predict_batch", return_value=[None]):
                with self.assertRaisesRegex(ValueError, "653"):
                    self.predict.predict_batch(None, [], maps, root, [653])


if __name__ == "__main__":
    unittest.main()
