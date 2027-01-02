"""Exercise the bundled NYUv2 depth and point scorers on CPU."""

import importlib.util
import os
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "NYUv2 evaluation requires torch")
class TestNYUMoGe(unittest.TestCase):
    def test_affine_metrics_on_masked_geometry(self):
        import torch
        from spatialwm.config import ensure_runtime_paths

        with patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ):
            ensure_runtime_paths()
            import utils3d_moge as utils3d
            from moge.test.metrics import compute_metrics

            depth = torch.linspace(1.0, 4.0, 40 * 56).reshape(40, 56)
            intrinsics = torch.tensor([[0.8, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
            points = utils3d.pt.depth_map_to_point_map(depth, intrinsics=intrinsics)
            mask = torch.ones_like(depth, dtype=torch.bool)
            mask[:2] = False
            pred = {
                "depth_affine_invariant": 2 * depth + 1,
                "points_affine_invariant": 2 * points + 0.5,
            }
            for value in pred.values():
                value[~mask] = -100.0
            truth = dict(depth=depth, depth_mask=mask, points=points, intrinsics=intrinsics)
            metrics, _ = compute_metrics(pred, truth, mg=list(pred))
        self.assertEqual(set(metrics), set(pred))
        for group in metrics.values():
            self.assertLess(group["rel"], 1e-5)
            self.assertEqual(group["delta1"], 1.0)

    def test_focal_helpers(self):
        import numpy as np
        from spatialwm.config import ensure_runtime_paths
        with patch.object(sys, "path", sys.path.copy()), patch.dict(os.environ):
            ensure_runtime_paths()
            from moge.utils.geometry_numpy import solve_optimal_focal_shift, solve_optimal_shift

        xyz = np.array([[1., 2., 3.], [2., 1., 4.], [2., 2., 5.]])
        uv = 1.2 * xyz[:, :2] / (xyz[:, 2:] + 0.4)
        shift, focal = solve_optimal_focal_shift(uv, xyz)
        self.assertAlmostEqual(float(shift), 0.4, places=4)
        self.assertAlmostEqual(float(focal), 1.2, places=4)
        self.assertAlmostEqual(float(solve_optimal_shift(uv, xyz, 1.2)), 0.4, places=4)
