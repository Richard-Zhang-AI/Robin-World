"""CPU checks for validation-only sampling and bullet-time diagnostics."""

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_bullet_time as pilot
from scripts import eval_bullet_time_spec as spec
from scripts import eval_discrete_queries as discrete
from scripts import eval_world_controls as controls
from scripts import run_spec_gpu_acceptance as acceptance


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class TestValidationProtocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [
            {"sample_id": "a", "split": "train"},
            {"sample_id": "b", "split": "val"},
            {"sample_id": "c", "split": "validation"},
            {"sample_id": "d"},
        ]
        for domain, *_ in discrete.QUERY_PROTOCOL:
            write_rows(self.root / domain / "index.jsonl", self.rows)

    def test_small_stores_are_never_padded_with_training_examples(self):
        with self.assertWarnsRegex(UserWarning, "using only the 2"):
            selected = controls._select_store_rows(self.root / "re10k", 128)
        self.assertEqual([r["sample_id"] for r in selected], ["b", "c"])
        with self.assertWarns(UserWarning):
            tasks = discrete.select_tasks(self.root)
        self.assertEqual(len(tasks), 6)
        self.assertEqual({t["row"]["sample_id"] for t in tasks}, {"b", "c"})
        self.assertEqual(sum(len(t["frames"]) for t in tasks), 20)

    def test_no_validation_or_duplicate_ids(self):
        store = self.root / "re10k"
        write_rows(store / "index.jsonl", self.rows[:1])
        with self.assertRaisesRegex(ValueError, "no validation"):
            discrete.select_tasks(self.root)
        write_rows(store / "index.jsonl", self.rows[1:2] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            controls._select_store_rows(store, 1)

    def test_controls_report_uses_actual_count_and_rejects_stale_shards(self):
        settings = {"steps": 4, "frames": [51, 102, 153], "seed": 42}
        rows = [dict(r, settings=settings, psnr_mean=12.0, ssim_mean=0.5) for r in self.rows[1:3]]
        argv = ["eval_world_controls.py", "--aggregate", "--data-root", str(self.root), "--world", "1",
                "--out", str(self.root)]
        shard = self.root / "puffin_traj.r00.jsonl"
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()), self.assertWarns(UserWarning):
            write_rows(shard, rows)
            controls.main()
            report = json.loads((self.root / "puffin_traj_summary.json").read_text())
            self.assertEqual((report["requested_clips"], report["n_clips"]), (128, 2))
            write_rows(shard, [dict(rows[0], sample_id="a"), rows[1]])
            with self.assertRaisesRegex(ValueError, "validation sample IDs"):
                controls.main()
            write_rows(shard, [dict(rows[0], split="train"), rows[1]])
            with self.assertRaisesRegex(ValueError, "non-validation"):
                controls.main()

    def test_discrete_report_uses_verified_validation_ids(self):
        with self.assertWarns(UserWarning), redirect_stdout(StringIO()):
            rows = [dict(t["row"], domain=t["domain"], steps=t["steps"], psnr_mean=17, ssim_mean=0.7,
                         per_frame=[{"frame": f} for f in t["frames"]]) for t in discrete.select_tasks(self.root)]
            report = self.root / "summary.json"
            write_rows(self.root / "r00.jsonl", rows)
            discrete.aggregate(self.root, 1, report, data_root=self.root)
            result = json.loads(report.read_text())
            self.assertEqual(result["total_scenes"], 6)
            self.assertEqual(result["domains"]["worldmodelbench"]["n_queries"], 8)
            rows[0]["sample_id"] = "a"
            write_rows(self.root / "r00.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "validation sample IDs"):
                discrete.aggregate(self.root, 1, report, data_root=self.root)


class TestBulletTimeMetrics(unittest.TestCase):
    def test_endpoints_and_reprojection_are_separate_diagnostics(self):
        frames = np.full((158, 5, 4, 3), 27, np.uint8)
        frames[-1] = 87
        anchor = np.zeros_like(frames[0])
        args = (anchor, np.ones((5, 4)), np.eye(3), np.tile(np.eye(4), (158, 1, 1)), None)
        for module, renderer, scorer in (
            (pilot, "TriangleSurfaceRenderer", pilot.score_video),
            (spec, "MeshRenderer", spec.score_basic),
        ):
            with self.subTest(module=module.__name__), patch.object(module, renderer) as mesh:
                mesh.return_value.project.return_value = (anchor, np.ones((5, 4)))
                raw = scorer(frames, *args)
                self.assertEqual(raw["return_mae"], 60.0)
                self.assertEqual(raw["bg_reproj_mae"], 27.0)
                self.assertAlmostEqual(raw["return_psnr"], 12.57, places=2)
                preview = module.align_endpoint_return(frames, anchor)
                np.testing.assert_array_equal(preview[0], preview[-1])
                edited = scorer(preview, *args, postprocessed=True)
                self.assertIsNone(edited["return_mae"])
                self.assertIsNone(edited["return_psnr"])
                self.assertEqual(edited["bg_reproj_mae"], raw["bg_reproj_mae"])
                mesh.return_value.project.return_value = (anchor, np.zeros((5, 4)))
                with self.assertRaisesRegex(ValueError, "No valid reprojection"):
                    scorer(frames, *args)

    def test_rejects_legacy_aligned_scores_and_preserves_raw_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            path = root / "cases/a/metrics.json"
            path.parent.mkdir(parents=True)
            raw = {"return_mae": 12, "return_psnr": 23.5, "bg_reproj_mae": 2.0}
            record = {"case": "a", "stock": raw, "freeze_raw": raw, "freeze_final": raw}
            path.write_text(json.dumps(record))
            self.assertFalse(pilot._finished(path, 42))
            report = root / "summary.json"
            with self.assertRaisesRegex(ValueError, "Legacy"):
                pilot.aggregate(root, 1, report)
            record.update(seed=42, protocol=pilot.METRIC_PROTOCOL,
                          freeze_final=dict(raw, return_mae=None, return_psnr=None))
            path.write_text(json.dumps(record))
            self.assertTrue(pilot._finished(path, 42))
            self.assertFalse(pilot._finished(path, 41))
            pilot.aggregate(root, 1, report, case_names={"a"})
            mean = json.loads(report.read_text())["mean"]
            self.assertEqual(mean["freeze_raw"], raw)
            self.assertIsNone(mean["freeze_final"]["return_mae"])
            self.assertIsNone(mean["freeze_final"]["return_psnr"])

    def test_reference_compatibility_provenance_and_ambiguity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "ordinary_archive_generated.mp4"
            old.write_bytes(b"video")
            self.assertEqual(acceptance.resolve_reference(root, "ordinary"), old)
            self.assertEqual(acceptance.reference_info(old)["sha256"], hashlib.sha256(b"video").hexdigest())
            (root / "ordinary_other_generated.mp4").touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                acceptance.resolve_reference(root, "ordinary")
            canonical = root / "ordinary_reference.mp4"
            canonical.touch()
            self.assertEqual(acceptance.resolve_reference(root, "ordinary"), canonical)
            self.assertEqual(acceptance.resolve_reference(root, "ordinary", old), old)
            with self.assertRaises(FileNotFoundError):
                acceptance.resolve_reference(root, "ordinary", root / "missing.mp4")

    def test_mismatched_reference_frames_cannot_broadcast(self):
        frames = np.full((2, 4, 4, 3), 255, np.uint8)
        self.assertEqual(acceptance.pixel_mae(frames, np.zeros_like(frames)), 255)
        with self.assertRaises(ValueError):
            acceptance.pixel_mae(frames, frames[:1])
