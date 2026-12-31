from __future__ import annotations

import hashlib
import importlib.util
import json
import multiprocessing as mp
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_config_module():
    spec = importlib.util.spec_from_file_location("spatialworld_r1_config", REPO_ROOT / "spatialworld_r1" / "config.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["spatialworld_r1_config"] = mod
    spec.loader.exec_module(mod)
    return mod


cfg = _load_config_module()


def _worker_assemble(args: tuple[str, tuple[str, ...], str]) -> str:
    pt_path, part_hashes, full_hash = args
    cfg.UNDERSTANDING_PART_SHA256 = part_hashes
    cfg.EXPECTED_SHA256["understanding"] = full_hash
    res = cfg.ensure_understanding_checkpoint(pt_path)
    return cfg.sha256_file(res)


class TestConfigAndCheckpoints(unittest.TestCase):
    def test_sha256sums_matches_config_and_manifest(self) -> None:
        sums_path = REPO_ROOT / "SHA256SUMS.txt"
        self.assertTrue(sums_path.is_file())
        entries = {}
        for line in sums_path.read_text().splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            entries[rel.strip()] = digest.strip()

        self.assertEqual(entries["geometry/dense_e2e_640.safetensors"], cfg.EXPECTED_SHA256["dense_e2e_640"])
        self.assertEqual(entries["geometry/dense_flow20_video.safetensors"], cfg.EXPECTED_SHA256["dense_flow20_video"])
        self.assertEqual(entries["world/predictor.pt"], cfg.EXPECTED_SHA256["predictor"])
        self.assertEqual(entries["world/bridges.pt"], cfg.EXPECTED_SHA256["bridges"])
        self.assertEqual(entries["world/pc_bridge.pt"], cfg.EXPECTED_SHA256["pc_bridge"])
        self.assertEqual(entries["world/dense.safetensors"], cfg.EXPECTED_SHA256["dense_flow20_video"])
        for i, expected in enumerate(cfg.UNDERSTANDING_PART_SHA256):
            self.assertEqual(entries[f"understanding/imago_understanding_final_merged.pt.part{i:02d}"], expected)

        manifest = json.loads((REPO_ROOT / "configs" / "release_manifest.json").read_text())
        self.assertEqual(
            manifest["weights"]["understanding_checkpoint"]["sha256"],
            cfg.EXPECTED_SHA256["understanding"],
        )

    def test_checkpoint_assembly_validation_and_concurrency(self) -> None:
        parts_data = [b"part0-abc-", b"part1-def-", b"part2-ghi-", b"part3-jkl"]
        part_hashes = tuple(hashlib.sha256(p).hexdigest() for p in parts_data)
        full_hash = hashlib.sha256(b"".join(parts_data)).hexdigest()

        orig_parts = cfg.UNDERSTANDING_PART_SHA256
        orig_expected = dict(cfg.EXPECTED_SHA256)
        try:
            cfg.UNDERSTANDING_PART_SHA256 = part_hashes
            cfg.EXPECTED_SHA256["understanding"] = full_hash

            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                target = root / "imago_understanding_final_merged.pt"

                # Missing parts rejected
                for i in range(3):
                    (root / f"{target.name}.part{i:02d}").write_bytes(parts_data[i])
                with self.assertRaises(FileNotFoundError):
                    cfg.ensure_understanding_checkpoint(target)

                # Corrupt part rejected and temp cleaned up
                (root / f"{target.name}.part03").write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    cfg.ensure_understanding_checkpoint(target)
                self.assertFalse(target.exists())
                self.assertEqual(list(root.glob("*.assembling")), [])

                # Concurrent assembly succeeds cleanly
                (root / f"{target.name}.part03").write_bytes(parts_data[3])
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=4) as pool:
                    got = pool.map(_worker_assemble, [(str(target), part_hashes, full_hash)] * 4)
                self.assertEqual(got, [full_hash] * 4)
                self.assertTrue(target.is_file())
                self.assertTrue((root / f".{target.name}.verified").is_file())

                # Reuses verified marker
                self.assertEqual(cfg.ensure_understanding_checkpoint(target), target)

                # Tampered assembled file is detected and rejected
                target.write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    cfg.ensure_understanding_checkpoint(target)
        finally:
            cfg.UNDERSTANDING_PART_SHA256 = orig_parts
            cfg.EXPECTED_SHA256.clear()
            cfg.EXPECTED_SHA256.update(orig_expected)


if __name__ == "__main__":
    unittest.main()
