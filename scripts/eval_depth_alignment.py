"""Verify Stage A1 depth alignment & edge/outlier cleanup against ScanNet++ gt_depth (GT used ONLY for evaluation).

Measures:
- scale_std_pct, scale_jump_inside_chunk_pct, scale_jump_at_boundary_pct, scale_var_between_chunks_share
- floor_dh_std_cm, floor_dh_p5_p95_cm, cell_spread_median_cm, cell_spread_gt5cm
- MAE_cm, median_err_cm, d1.02, >25cm outlier rate
comparing raw (previous pipeline, including bilinear undistort for LiDAR) vs Stage-A1 aligned & filtered.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from simsplat.paths import GT_ROOT, OUT_ROOT, WORK_ROOT, WORKSPACE_ROOT as ROOT
CHUNK = 12


def backproject(K, w2c, d, us, vs):
    x = (us - K[0, 2]) / K[0, 0] * d
    y = (vs - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d], -1)
    R, t = w2c[:3, :3], w2c[:3, 3]
    return (pc - t) @ R


def eval_stack(scene: str, names: list[str], w2cs: np.ndarray, K: np.ndarray, depths: np.ndarray) -> dict:
    work = WORK_ROOT / scene
    floor_z = json.loads((GT_ROOT / scene / "gt_scene.json").read_text())["floor_level_z_in_source"]
    _, H, W = depths.shape
    vs, us = np.mgrid[0:H, 0:W].astype(np.float32)

    rows, cells = [], {}
    abs_errs, rel_errs = [], []
    valid_tot, gt_tot = 0, 0

    for i, name in enumerate(names):
        gt = np.load(work / "gt_depth" / name.replace(".jpg", ".npy"))
        d = depths[i].astype(np.float32)
        w2c = w2cs[i]
        gt_ok = (gt > 0.15) & (gt < 5.0)
        gt_tot += int(gt_ok.sum())
        ok = (d > 0.15) & gt_ok
        valid_tot += int(ok.sum())
        if ok.sum() < 200:
            continue

        err = np.abs(d[ok] - gt[ok])
        r = d[ok] / gt[ok]
        abs_errs.append(err)
        rel_errs.append(np.abs(r - 1.0))

        pg = backproject(K, w2c, gt[ok], us[ok], vs[ok])
        pp = backproject(K, w2c, d[ok], us[ok], vs[ok])
        floor = np.abs(pg[:, 2] - floor_z) < 0.03
        row = {"i": i, "scale": float(np.median(r))}
        if floor.sum() >= 150:
            dz = pp[floor, 2] - pg[floor, 2]
            row["floor_dh"] = float(np.median(dz))
            key = np.floor(pg[floor, :2] / 0.10).astype(np.int64)
            z = pp[floor, 2] - floor_z
            order = np.lexsort((key[:, 1], key[:, 0]))
            key, z = key[order], z[order]
            cut = np.flatnonzero(np.any(np.diff(key, axis=0) != 0, axis=1)) + 1
            for k, zz in zip(np.split(key, cut), np.split(z, cut)):
                if len(zz) >= 3:
                    cells.setdefault((int(k[0, 0]), int(k[0, 1])), []).append(float(np.median(zz)))
        rows.append(row)

    all_err = np.concatenate(abs_errs)
    all_rel = np.concatenate(rel_errs)
    s = np.array([r["scale"] for r in rows])
    dh = np.array([r["floor_dh"] for r in rows if "floor_dh" in r])
    spread = np.array([np.subtract(*np.percentile(v, [90, 10])) for v in cells.values() if len(v) >= 3])

    idx = np.array([r["i"] for r in rows])
    ls = np.log(s)
    step = np.abs(np.diff(ls)) * 100.0
    boundary = (idx[1:] // CHUNK) != (idx[:-1] // CHUNK)
    chunk = idx // CHUNK
    means = {c: ls[chunk == c].mean() for c in np.unique(chunk)}
    between = np.var([means[c] for c in chunk])

    return {
        "valid_pct": float(100.0 * valid_tot / max(gt_tot, 1)),
        "mae_cm": float(all_err.mean() * 100.0),
        "med_err_cm": float(np.median(all_err) * 100.0),
        "outlier_25cm_pct": float((all_err > 0.25).mean() * 100.0),
        "d1_02_pct": float((all_rel < 0.02).mean() * 100.0),
        "scale_median": float(np.median(s)),
        "scale_std_pct": float(np.std(ls) * 100.0),
        "scale_jump_inside_pct": float(np.median(step[~boundary])) if (~boundary).any() else 0.0,
        "scale_jump_boundary_pct": float(np.median(step[boundary])) if boundary.any() else 0.0,
        "between_chunk_var_share": float(between / max(np.var(ls), 1e-12)),
        "floor_dh_std_cm": float(np.std(dh) * 100.0) if len(dh) else float("nan"),
        "cell_spread_med_cm": float(np.median(spread) * 100.0) if len(spread) else float("nan"),
        "cell_spread_gt5cm_pct": float((spread > 0.05).mean() * 100.0) if len(spread) else float("nan"),
    }


def load_raw_previous(scene: str, prior: str):
    work = WORK_ROOT / scene
    poses = json.loads((work / "poses.json").read_text())
    train = set(json.loads((work / "split.json").read_text())["train"])
    cam = poses["camera"]
    fx, fy, cx, cy, *dist = cam["params"]
    dw, dh = int(poses["depth_size"][0]), int(poses["depth_size"][1])
    s = dw / cam["width"]
    K = np.array([[fx * s, 0.0, cx * s], [0.0, fy * s, cy * s], [0.0, 0.0, 1.0]], dtype=np.float32)
    depths, w2cs, names = [], [], []
    for f in poses["frames"]:
        if f["name"] not in train:
            continue
        if prior == "lidar":
            d = cv2.imread(str(work / "depth" / f["name"].replace(".jpg", ".png")), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
            d = cv2.undistort(d, K, np.array(dist[:4]), None, K)
        else:
            d = np.load(work / f"prior_{prior}" / f["name"].replace(".jpg", ".npy"))
        d[(d < 0.15) | (d > 8.0)] = 0.0
        depths.append(d)
        w2cs.append(f["w2c"])
        names.append(f["name"])
    return names, np.asarray(w2cs, dtype=np.float32), K, np.stack(depths)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes", nargs="+", default=["5f99900f09", "3db0a1c8f3", "09c1414f1b", "578511c8a9"])
    p.add_argument("--priors", nargs="+", default=["da3", "promptda", "lidar"])
    p.add_argument("--tag", default="aligned")
    p.add_argument("--output", type=Path, default=OUT_ROOT / "step1_depth_eval.json")
    args = p.parse_args()

    results = {}
    for s in args.scenes:
        for pr in args.priors:
            names, w2cs, K, raw_d = load_raw_previous(s, pr)
            raw_m = eval_stack(s, names, w2cs, K, raw_d)

            npz_path = OUT_ROOT / s / f"{args.tag}_{pr}" / "depths.npz"
            npz = np.load(npz_path, allow_pickle=False)
            al_m = eval_stack(s, list(npz["names"]), npz["w2c"], npz["K"], npz["depths"])
            results[f"{s}/{pr}"] = {"raw": raw_m, args.tag: al_m}
            print(
                f"{s} {pr:8s} | RAW: mae={raw_m['mae_cm']:4.1f}cm out25={raw_m['outlier_25cm_pct']:4.2f}% scale_std={raw_m['scale_std_pct']:4.2f}% bnd_jmp={raw_m['scale_jump_boundary_pct']:4.2f}% spread={raw_m['cell_spread_med_cm']:4.2f}cm fh_std={raw_m['floor_dh_std_cm']:4.2f}cm"
                f"\n{'':21s}| A1 : mae={al_m['mae_cm']:4.1f}cm out25={al_m['outlier_25cm_pct']:4.2f}% scale_std={al_m['scale_std_pct']:4.2f}% bnd_jmp={al_m['scale_jump_boundary_pct']:4.2f}% spread={al_m['cell_spread_med_cm']:4.2f}cm fh_std={al_m['floor_dh_std_cm']:4.2f}cm",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
