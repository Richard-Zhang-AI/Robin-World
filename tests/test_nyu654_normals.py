"""NYUv2 surface-normal error units, masks and dataset-wide reduction."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is required for NYUv2 evaluation")
class TestNYUNormals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from scripts import eval_nyu654_gate4

        cls.torch = torch
        cls.gate = eval_nyu654_gate4

    def test_angles_and_mask(self):
        torch = self.torch
        pred = torch.tensor([[[3., 0., 0.], [0., 4., 0.], [-2., 0., 0.]],
                             [[float("nan"), 0., 0.], [1., 1., 0.], [1., 0., 0.]]])
        gt = torch.tensor([2., 0., 0.]).expand_as(pred)
        mask = torch.tensor([[True, True, True], [False, True, False]])
        expected = torch.tensor([0., 90., 180., 45.])
        for valid in (mask, mask.byte()):
            torch.testing.assert_close(self.gate.normal_errors_deg(pred, gt, valid), expected)
        self.assertEqual(self.gate.normal_errors_deg(pred, gt, ~torch.ones_like(mask)).numel(), 0)
        with self.assertRaises(ValueError):
            self.gate.normal_errors_deg(pred, gt, mask.T)

    def test_pixel_weighting_and_strict_thresholds(self):
        torch = self.torch
        modes = ("base1", "flip2", "ms4")
        scores = {"d_rel": 0.1, "d_d1": 0.9, "p_rel": 0.1, "p_d1": 0.9}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank, values in enumerate(([0.], [11.25, 22.5, 30., 90., 180.])):
                errors = torch.tensor(values, dtype=torch.float16)
                torch.save(dict.fromkeys(modes, errors), root / f"dsine.r{rank:02d}.pt")
                with (root / f"moge.r{rank:02d}.jsonl").open("w") as f:
                    for i in range(rank, 654, 2):
                        row = dict(idx=i, vfov_source="predicted", vfov_deg=48.0, **dict.fromkeys(modes, scores))
                        f.write(json.dumps(row) + "\n")
            output = root / "report.json"
            self.gate.aggregate(root, 2, root / "ckpt", output, expected_source="predicted")
            results = json.loads(output.read_text())
            for mode in modes:
                stats = results["modes"][mode]
                self.assertAlmostEqual(stats["n_mean"], (11.25 + 22.5 + 30 + 90 + 180) / 6)
                self.assertAlmostEqual(stats["n_1125"], 100 / 6, places=4)
                self.assertAlmostEqual(stats["n_225"], 200 / 6, places=4)
                self.assertAlmostEqual(stats["n_30"], 50.0, places=4)
                self.assertAlmostEqual(stats["n_gt90"], 100 / 6, places=4)


if __name__ == "__main__":
    unittest.main()
