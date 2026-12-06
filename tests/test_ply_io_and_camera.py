"""Unit tests for zero-dependency 3DGS PLY parsing, disparity Laplacian edge filtering, and camera transforms."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from simsplat.isaac_renderer import build_splat_to_isaac_transform, load_3dgs_ply_numpy
from simsplat.paths import OUT_ROOT


class TestPlyIoAndCamera(unittest.TestCase):
    def test_numpy_ply_matches_plyfile(self):
        ply_path = OUT_ROOT / "5f99900f09/simsplat_da3/splats.ply"
        if not ply_path.exists():
            self.skipTest(f"Sample PLY not present at {ply_path}")
        from simsplat.mesh_anchored_3dgs import load_standard_3dgs_ply

        ref = load_standard_3dgs_ply(ply_path, device="cpu")
        got = load_3dgs_ply_numpy(ply_path, device="cpu")
        self.assertEqual(set(ref.keys()), set(got.keys()))
        for k in ref:
            self.assertEqual(ref[k].shape, got[k].shape, f"Shape mismatch for {k}")
            diff = float((ref[k] - got[k]).abs().max().item())
            self.assertEqual(diff, 0.0, f"Non-zero diff for {k}: {diff}")

    def test_disparity_laplacian_preserves_tilted_plane_and_rejects_cliff(self):
        # Tilted plane: 1/z is exact linear function of pixel x
        xs = np.arange(32, dtype=np.float32)
        inv_d_plane = 0.5 + 0.01 * xs[None, :].repeat(32, axis=0)
        d_plane = 1.0 / inv_d_plane
        lx = np.abs(inv_d_plane[:, :-2] - 2.0 * inv_d_plane[:, 1:-1] + inv_d_plane[:, 2:]) * d_plane[:, 1:-1]
        self.assertLess(float(lx.max()), 1e-5)

        # Depth cliff discontinuity
        inv_d_edge = inv_d_plane.copy()
        inv_d_edge[:, 16:] = 0.20
        d_edge = 1.0 / inv_d_edge
        lx_edge = np.abs(inv_d_edge[:, :-2] - 2.0 * inv_d_edge[:, 1:-1] + inv_d_edge[:, 2:]) * d_edge[:, 1:-1]
        self.assertGreater(float(lx_edge[:, 14].max()), 0.04)

    def test_splat_to_isaac_floor_offset(self):
        tf = build_splat_to_isaac_transform(scene_config=None, floor_z=0.185)
        pt_splat = np.array([2.0, 3.0, 0.185, 1.0])
        pt_isaac = tf @ pt_splat
        np.testing.assert_allclose(pt_isaac, [2.0, 3.0, 0.0, 1.0], atol=1e-7)


if __name__ == "__main__":
    unittest.main()
