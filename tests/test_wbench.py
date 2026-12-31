from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def _load_wbench():
    spec = importlib.util.spec_from_file_location("spatialworld_r1_wbench", REPO_ROOT / "spatialworld_r1" / "wbench.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["spatialworld_r1_wbench"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestWBench(unittest.TestCase):
    def test_bundled_configs(self) -> None:
        cases = [
            line.strip()
            for line in (REPO_ROOT / "configs" / "wbench_nav_cases.txt").read_text().splitlines()
            if line.strip()
        ]
        self.assertEqual(len(cases), 158)
        self.assertEqual(len(set(cases)), 158)
        for rel in cases:
            self.assertRegex(rel, r"^data/cases/case_\d+\.json$")

        depths = json.loads((REPO_ROOT / "configs" / "wbench_init_depth.json").read_text())
        self.assertGreater(len(depths), 150)
        for entry in depths.values():
            self.assertGreater(float(entry["p25"]), 0.0)

    @unittest.skipUnless(HAS_SCIPY, "scipy is required for spatialworld_r1.wbench")
    def test_case_detection_and_trajectories(self) -> None:
        wb = _load_wbench()
        self.assertFalse(wb.is_official_wbench_case({"id": "0", "c2w": []}))
        self.assertTrue(wb.is_official_wbench_case({"id": "1", "interactions": [{"action": "W"}]}))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "data" / "images").mkdir(parents=True)
            img_path = root / "data" / "images" / "test.jpg"
            Image.new("RGB", (800, 600), (40, 80, 120)).save(img_path)

            cropped = wb.load_wbench_image(img_path)
            self.assertEqual(cropped.size, (1344, 768))

            for perspective in ("first_person", "third_person"):
                case = {
                    "id": "100",
                    "environment_prompt": "A bright hall with stone pillars. Beyond the current view lies a stairwell.",
                    "character_prompt": "First-person viewer." if perspective == "first_person" else "A small fox trots ahead.",
                    "perspective_prompt": "First-person view.",
                    "settings": {
                        "perspective": perspective,
                        "scene": {"environment": "indoor", "name": "hall"},
                        "initial_image": "images/test.jpg",
                    },
                    "interactions": [
                        {"turn": 1, "action": "W"},
                        {"turn": 2, "action": "right"},
                        {"turn": 3, "action": "up"},
                        {"turn": 4, "action": "S+A"},
                    ],
                }
                out = wb.prepare_wbench_case(case, root)
                c2w = out["c2w"]
                self.assertEqual(out["video_length"], 381)
                self.assertEqual(c2w.shape, (381, 4, 4))
                self.assertTrue(np.isfinite(c2w).all())
                dets = np.linalg.det(c2w[:, :3, :3])
                self.assertTrue(np.allclose(dets, 1.0, atol=1e-6))
                ortho = np.matmul(c2w[:, :3, :3], np.transpose(c2w[:, :3, :3], (0, 2, 1)))
                self.assertTrue(np.allclose(ortho, np.eye(3)[None], atol=1e-5))
                self.assertNotIn("Beyond the current view", out["prompt"])
                self.assertTrue(len(out["prompt"]) > 0)


if __name__ == "__main__":
    unittest.main()
