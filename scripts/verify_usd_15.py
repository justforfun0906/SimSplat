"""Verify paired splats.usdc (ParticleField3DGaussianSplat) and collision_mesh.usdc alignment across scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from simsplat.paths import GT27_ROOT as NAV_GT27, OUT_ROOT, WORKSPACE_ROOT as ROOT

SCENES_15 = [
    "09c1414f1b", "1ada7a0617", "21d970d8de", "27dd4da69e", "3db0a1c8f3",
    "578511c8a9", "5942004064", "5f99900f09", "7831862f02", "9071e139d9",
    "99fa5c25e1", "a8bf42d646", "ac48a9b736", "bde1e479ad", "c5439f4607",
]


def verify_scene(scene: str, variant: str = "simsplat_da3") -> dict:
    """Open both USDC assets via pxr.Usd and inspect ParticleField3DGaussianSplat & collision bounds."""
    splat_usd = OUT_ROOT / scene / variant / "splats.usdc"
    col_usd = NAV_GT27 / scene / f"navigation_{variant}" / "collision_mesh.usdc"
    assert splat_usd.exists(), f"Missing {splat_usd}"
    assert col_usd.exists(), f"Missing {col_usd}"

    st_s = Usd.Stage.Open(str(splat_usd))
    st_c = Usd.Stage.Open(str(col_usd))
    pf_prims = [p for p in st_s.Traverse() if p.GetTypeName() == "ParticleField3DGaussianSplat"]
    mesh_prims = [p for p in st_c.Traverse() if p.GetTypeName() == "Mesh"]
    assert pf_prims, f"No ParticleField3DGaussianSplat prim in {splat_usd}"
    assert mesh_prims, f"No Mesh prim in {col_usd}"

    pos = np.asarray(pf_prims[0].GetAttribute("positions").Get(), dtype=np.float32)
    assert len(pos) > 0 and np.isfinite(pos).all(), f"Invalid splat positions in {splat_usd}"

    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    bb_c = bc.ComputeWorldBound(st_c.GetPseudoRoot()).GetRange()
    c_min = [float(x) for x in bb_c.GetMin()]
    c_max = [float(x) for x in bb_c.GetMax()]
    s_min = [float(x) for x in pos.min(0)]
    s_max = [float(x) for x in pos.max(0)]

    # Check fraction of splats falling inside collision XY footprint (+0.5 m tolerance for wall backfaces)
    in_xy = (
        (pos[:, 0] >= c_min[0] - 0.5) & (pos[:, 0] <= c_max[0] + 0.5)
        & (pos[:, 1] >= c_min[1] - 0.5) & (pos[:, 1] <= c_max[1] + 0.5)
    ).mean() * 100.0

    # Check floor Z alignment: compare 5th-percentile lowest splat z against collision mesh min z
    z_p05 = float(np.percentile(pos[:, 2], 5))
    return {
        "scene": scene,
        "variant": variant,
        "splats_usdc_mb": float(splat_usd.stat().st_size / (1024 * 1024)),
        "collision_usdc_mb": float(col_usd.stat().st_size / (1024 * 1024)),
        "num_splats_usd": int(len(pos)),
        "mesh_prim_count": len(mesh_prims),
        "has_ParticleField3DGaussianSplat": True,
        "splats_bounds_min": s_min,
        "splats_bounds_max": s_max,
        "collision_bounds_min": c_min,
        "collision_bounds_max": c_max,
        "splats_z_p05_m": z_p05,
        "splats_in_collision_xy_pct": float(in_xy),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes", nargs="+", default=SCENES_15)
    p.add_argument("--variant", default="simsplat_da3")
    p.add_argument("--output", type=Path, default=OUT_ROOT / "phase2_usd_verify.json")
    args = p.parse_args()

    out = {}
    for s in args.scenes:
        r = verify_scene(s, args.variant)
        out[f"{s}/{args.variant}"] = r
        print(
            f"USD {s}/{args.variant}: n={r['num_splats_usd']:,} ({r['splats_usdc_mb']:.1f}MB) | "
            f"xy_in={r['splats_in_collision_xy_pct']:.1f}% | z_p05={r['splats_z_p05_m']:.3f}m vs col_zmin={r['collision_bounds_min'][2]:.3f}m",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
