"""Unit test for SimSplat3DGSRenderer inside the Isaac Lab environment (no plyfile dependency)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from simsplat.isaac_renderer import SimSplat3DGSRenderer, SimSplatRendererCfg
from simsplat.paths import OUT_ROOT


class TestIsaacRenderer(unittest.TestCase):
    def test_simsplat_renderer_batch_and_fps(self):
        ply_path = OUT_ROOT / "5f99900f09/simsplat_da3/splats.ply"
        if not ply_path.exists():
            self.skipTest(f"Sample PLY not present at {ply_path}")
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        renderer = SimSplat3DGSRenderer(SimSplatRendererCfg(splat_ply=str(ply_path), camera_chunk=16), device="cuda")
        c2w = torch.tensor(
            [
                [0.0, 0.0, 1.0, 3.0],
                [-1.0, 0.0, 0.0, 2.5],
                [0.0, -1.0, 0.0, 1.2],
                [0.0, 0.0, 0.0, 1.0],
            ],
            device="cuda",
            dtype=torch.float32,
        )
        batch = c2w[None].expand(16, -1, -1).contiguous()
        _ = renderer.render(batch)
        rgb = renderer.render(batch)
        self.assertEqual(tuple(rgb.shape), (16, 224, 224, 3))
        self.assertTrue(bool(torch.isfinite(rgb).all().item()))
        self.assertGreater(float(rgb.std().item()), 0.05)
        self.assertGreater(renderer.metrics["renderer/fps"], 400.0)
        print(f"[UNIT] Renderer FPS(224x224, batch=16)={renderer.metrics['renderer/fps']:.1f}", flush=True)


if __name__ == "__main__":
    unittest.main()
