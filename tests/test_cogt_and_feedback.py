from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _load_submodule(name: str, rel_path: str):
    if "spatialworld_r1" not in sys.modules:
        pkg = types.ModuleType("spatialworld_r1")
        pkg.__path__ = [str(REPO_ROOT / "spatialworld_r1")]
        sys.modules["spatialworld_r1"] = pkg
    if "spatialworld_r1.config" not in sys.modules:
        cspec = importlib.util.spec_from_file_location("spatialworld_r1.config", REPO_ROOT / "spatialworld_r1" / "config.py")
        cmod = importlib.util.module_from_spec(cspec)
        sys.modules["spatialworld_r1.config"] = cmod
        cspec.loader.exec_module(cmod)
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_TORCH, "torch is required for spatialworld_r1.cogt and spatialworld_r1.feedback")
class TestCoGTAndFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cogt = _load_submodule("spatialworld_r1.cogt", "spatialworld_r1/cogt.py")
        cls.feedback = _load_submodule("spatialworld_r1.feedback", "spatialworld_r1/feedback.py")

    def test_refine_camera_gating(self) -> None:
        fn = self.cogt.refine_camera
        # Zero residual -> weight 0.25
        self.assertEqual(fn([10.0, -5.0, 60.0], [14.0, -1.0, 75.0], 0.0), [11.0, -4.0, 60.0])
        # High residual -> zero weight
        self.assertEqual(fn([10.0, -5.0, 60.0], [14.0, -1.0, 75.0], 0.02), [10.0, -5.0, 60.0])
        # Outside 5-degree window -> skipped per axis
        self.assertEqual(fn([10.0, -5.0, 60.0], [20.0, -3.0, 75.0], 0.0), [10.0, -4.5, 60.0])
        # Wrap-around across +/- 180
        out = fn([179.0, 0.0, 50.0], [-179.0, 0.0, 50.0], 0.0)
        self.assertAlmostEqual(out[0], 179.5, places=6)
        # Non-finite field ignored
        self.assertEqual(fn([1.0, 2.0, 50.0], [float("nan"), 0.0, 50.0], 0.0), [1.0, 2.0, 50.0])

    def test_feedback_command_and_summary(self) -> None:
        cmd = self.feedback.correct_command([10.0, -5.0, 50.0], [12.0, -3.0, 46.0], [10.0, -5.0, 50.0], gain=0.85)
        self.assertAlmostEqual(cmd[0], 11.7, places=6)
        self.assertAlmostEqual(cmd[1], -3.3, places=6)
        self.assertAlmostEqual(cmd[2], 46.6, places=6)

        summary = self.feedback.summarize_feedback([
            {
                "feedback": [
                    {
                        "open_error": [4.0, 2.0, 10.0],
                        "closed_error": [1.0, 1.0, 3.0],
                        "open_psnr": 17.0,
                        "open_ssim": 0.70,
                        "closed_psnr": 19.0,
                        "closed_ssim": 0.75,
                    }
                ]
            }
        ])
        self.assertEqual(summary["n_queries"], 1)
        self.assertEqual(summary["open_loop"]["angular_mean_deg"], 3.0)
        self.assertEqual(summary["closed_loop"]["angular_mean_deg"], 1.0)


if __name__ == "__main__":
    unittest.main()
