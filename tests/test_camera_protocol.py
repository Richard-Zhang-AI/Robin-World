import argparse
import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image


@unittest.skipUnless(importlib.util.find_spec("torch"), "camera evaluation requires torch")
class TestCameraProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for change in (patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ)):
            change.start()
            cls.addClassCleanup(change.stop)
        from scripts import eval_camera

        cls.ev = eval_camera
        cls.ev.ensure_runtime_paths()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.images = self.root / "megadepth2k/images"
        self.images.mkdir(parents=True)
        self.rows = [dict(fname="portrait.png", roll=0, pitch=0, vfov=math.pi / 3)]
        rgb = Image.new("RGB", (64, 128), "blue")
        rgb.paste("red", (0, 32, 64, 96))
        rgb.save(self.images / "portrait.png")
        self.maps = Mock()
        self.maps.load.return_value = dict(camera=[3, 6, 80], residual=0.0)

    def test_default_views_and_map_identity(self):
        parser = argparse.ArgumentParser()
        self.ev.add_camera_protocol_argument(parser)
        protocol = parser.parse_args([]).camera_protocol
        self.assertEqual(protocol, "square")
        prepared = list(self.ev.iter_camera_images(self.images, self.rows, protocol))
        self.assertEqual([im.size for im in prepared], [(512, 512)])
        self.assertEqual(prepared[0].getextrema(), ((255, 255), (0, 0), (0, 0)))
        with patch.object(self.ev.ImageOps, "mirror", side_effect=AssertionError), \
             patch.object(self.ev, "_predict_batch", side_effect=[[[9, 9, 50]], [[1, 2, 40]]]) as predict:
            rec, = self.ev._evaluate_batch(None, [], self.maps, self.images, self.rows, protocol)
        direct, conditioned = predict.call_args_list
        image = direct.args[2][0]
        self.assertEqual(image.tobytes(), prepared[0].tobytes())
        self.assertIs(image, conditioned.args[2][0])
        self.assertIs(image, self.maps.load.call_args.args[0])
        self.assertEqual(rec["cogt"][:2], [1.5, 3.0])
        self.assertEqual(rec["cogt_maps"][:2], [1.0, 2.0])
        for key, vfov in (("sq_orig", 50), ("cogt_maps", 40), ("cogt", 40), ("field_camera", 80)):
            self.assertAlmostEqual(rec[key][2], math.degrees(2 * math.atan(2 * math.tan(math.radians(vfov) / 2))))
        self.assertEqual(self.ev._camera_modes(protocol, False), ["sq_orig", "cogt_maps", "cogt"])

    def test_direct_only_does_not_augment(self):
        with patch.object(self.ev, "_predict_batch", return_value=[[0, 0, 30]]) as predict:
            rec, = self.ev._evaluate_batch(None, [], None, self.images, self.rows, "square")
        predict.assert_called_once()
        self.assertEqual(set(rec), {"key", "camera", "sq_orig"})

    def test_missing_prediction_is_scored_as_a_failure(self):
        for base in (None, [1, 2, float("nan")], [1, 2, 180]):
            self.assertIsNone(self.ev.refine_camera(base, [1, 2, 70], 0.0))
        with patch.object(self.ev, "_predict_batch", side_effect=[[[1, 2, 50]], [None]]):
            rec, = self.ev._evaluate_batch(None, [], self.maps, self.images, self.rows, "square")
        self.assertIsNone(rec["cogt_maps"])
        self.assertIsNone(rec["cogt"])
        result = self.ev.summarize_12([rec], "cogt")
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["raw"]["parsed"], 0)
        self.assertEqual(result["vfov_auc10"], 0)

    def test_augmented_preserves_view_blend(self):
        views = list(self.ev.iter_camera_images(self.images, self.rows, "augmented"))
        self.assertEqual(len(views), 2)
        self.assertNotEqual(views[0].size, views[1].size)
        # A 7:4 image keeps every row in both center crops.
        Image.new("RGB", (112, 64)).save(self.images / self.rows[0]["fname"])
        preds = [[[2, 1, 40]], [[-2, 1, 40]], [[6, 5, 60]], [[-6, 5, 60]], [[1, 0, 44]], [[5, 4, 64]]]
        self.maps.load.side_effect = [dict(camera=[8, 8, 92], residual=0.02), dict(camera=[5.5, 4.5, 11], residual=0)]
        with patch.object(self.ev, "_predict_batch", side_effect=preds) as predict:
            rec, = self.ev._evaluate_batch(None, [], self.maps, self.images, self.rows, "augmented")
        self.assertEqual(predict.call_count, 6)
        for key, expected in (("blend_geo", [5, 4, 57]), ("cogt_maps", [4.5, 3.5, 58]), ("cogt", [4.75, 3.75, 58])):
            for actual, target in zip(rec[key], expected):
                self.assertAlmostEqual(actual, target)

    def test_file_rendezvous_is_task_specific(self):
        with patch.dict(os.environ, MASTER_ADDR="", MASTER_PORT="", SPATIALWM_SHARD_DIR=str(self.root)), \
             patch("torch.distributed.is_available", return_value=True), \
             patch("torch.distributed.is_gloo_available", return_value=True), \
             patch("torch.distributed.init_process_group") as init:
            self.ev._init_workers(0, 2, task="camera")
            self.ev._init_workers(0, 2)
        camera, vqa = init.call_args_list
        self.assertTrue(camera.kwargs["init_method"].endswith("/camera.store"))
        self.assertTrue(vqa.kwargs["init_method"].endswith("/vqa.store"))

    def test_report_ignores_old_shards_and_records_protocol(self):
        old = self.root / "_cam_shards/megadepth2k.r01.json"
        old.parent.mkdir()
        old.write_text("stale data")
        args = argparse.Namespace(camera_protocol="square", direct_only=True, out=self.root / "out.json",
                                  limit=1, data_root=self.root, batch_size=1)
        paths = self.ev.resolve_release_paths(release_root=self.root)

        def gather(rows, parts, dst):
            parts[:] = [rows, []]

        with patch("torch.cuda.set_device"), patch.object(self.ev, "load_understanding_cogt"), \
             patch("spatialwm_state.understanding.model.chat_segment", return_value=([], None)), \
             patch.object(self.ev, "_predict_batch", return_value=[[0, 0, 30]]), \
             patch("torch.distributed.gather_object", side_effect=gather):
            self.ev._run(args, paths, {"megadepth2k": self.rows}, 0, 2, 0)
        report = json.loads(args.out.read_text())
        self.assertEqual(report["camera_protocol"], "square")
        self.assertEqual(report["limit"], 1)
        self.assertEqual(report["benchmarks"]["megadepth2k"]["sq_orig"]["n"], 1)
        self.assertEqual(old.read_text(), "stale data")
