from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _load_script(name: str, rel_path: str):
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


@unittest.skipUnless(HAS_TORCH, "torch is required for Stage-C and NYU aggregation scripts")
class TestAggregationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.stagec = _load_script("eval_stagec_gate5", "scripts/eval_stagec_gate5.py")
        cls.nyu = _load_script("eval_nyu654_gate4", "scripts/eval_nyu654_gate4.py")

    def test_stagec_aggregate_validation(self) -> None:
        expected = {
            "nyuv2_labeled": 101,
            "eth3d_dslr": 78,
            "arkitscenes": 100,
            "tartanair_ground": 100,
            "virtual_kitti2": 100,
        }
        dn_rows = []
        for ds, n in expected.items():
            for i in range(n):
                dn_rows.append(
                    {
                        "dataset": ds,
                        "index": i,
                        "mean_deg": 18.0,
                        "median_deg": 10.0,
                        "absrel": 0.1,
                        "delta1": 0.9,
                        "depth_mae": 0.02,
                        "normal_mae": 0.05,
                    }
                )
        sealed_rows = [
            {
                "key": f"k{i}",
                "pitch_bin": "level",
                "latitude_deg": 4.5,
                "up_deg": 1.2,
                "absrel": 0.08,
                "normal_deg": 19.0,
                "warp_gray_mae": 0.003,
            }
            for i in range(18)
        ]

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            shard = {
                "rank": 0,
                "sha256": "0" * 64,
                "dn_512": dn_rows,
                "sealed_t8": sealed_rows,
            }
            (out_dir / "r00_of_01.json").write_text(json.dumps(shard))
            rep = out_dir / "report.json"
            self.stagec.aggregate(out_dir, 1, rep)
            summary = json.loads(rep.read_text())
            self.assertTrue(summary["gate5_passed"])
            self.assertEqual(summary["n_dn_512"], 479)

            # Out-of-range delta1 rejected
            bad = json.loads((out_dir / "r00_of_01.json").read_text())
            bad["dn_512"][0]["delta1"] = 1.5
            (out_dir / "r00_of_01.json").write_text(json.dumps(bad))
            with self.assertRaises(AssertionError):
                self.stagec.aggregate(out_dir, 1, rep)

    def test_nyu_metric_validation(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            mode_val = {"d_rel": 0.05, "d_d1": 0.95, "p_rel": 0.06, "p_d1": 0.94}
            rows = [{"idx": i, "base1": mode_val, "flip2": mode_val, "ms4": mode_val} for i in range(654)]
            (out_dir / "moge.r00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            errs = torch.full((654,), 10.0)
            torch.save({"base1": errs, "flip2": errs, "ms4": errs}, out_dir / "dsine.r00.pt")

            rep = out_dir / "gate4.json"
            self.nyu.aggregate(out_dir, 1, out_dir / "ckpt.safetensors", rep)
            summary = json.loads(rep.read_text())
            self.assertTrue(summary["gate4_passed"])

            rows[0]["flip2"] = {"d_rel": 0.05, "d_d1": 100.0, "p_rel": 0.06, "p_d1": 0.94}
            (out_dir / "moge.r00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaises(AssertionError):
                self.nyu.aggregate(out_dir, 1, out_dir / "ckpt.safetensors", rep)


if __name__ == "__main__":
    unittest.main()
