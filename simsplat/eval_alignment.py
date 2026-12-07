"""Step 3 Evaluator: Held-out RGB quality (PSNR/SSIM/LPIPS), FPS, and Visual-Collision GMAE.

Evaluates either a standard 3DGS .ply (SimSplat), a 2DGS .pt checkpoint, or an OMeGa .pt checkpoint
against a target collision mesh on:
1. ScanNet++ held-out test views (960x720): PSNR, SSIM, LPIPS, GMAE.
2. 50 novel robot-eye viewpoints (256x192, 90 deg FOV, z = floor + 1.15 m on GT walkable navmap): GMAE.
3. Rendering FPS on RTX 5090 at 224x224 (batch=1, batch=16) and 960x720 (batch=1).
4. Saves visual comparison contact sheets to outputs/figures/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from gsplat.rendering import rasterization, rasterization_2dgs
from simsplat.paths import GT27_ROOT, GT_ROOT, ISAAC_NAV_DIR, OUT_ROOT, WORKSPACE_ROOT as ROOT
from simsplat.mesh_anchored_3dgs import (
    load_pinhole_views,
    load_standard_3dgs_ply,
    precompute_mesh_targets,
)

if str(ISAAC_NAV_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_NAV_DIR))
from omega_nav.omega_renderer import FrozenAppearance  # noqa: E402


class ModelWrapper:
    """Unified rendering interface for 3DGS PLY, 2DGS ckpt, and OMeGa ckpt."""

    def __init__(self, model_type: str, model_path: Path, device: str = "cuda"):
        self.model_type = model_type
        self.device = device
        if model_type == "ply":
            self.splats = load_standard_3dgs_ply(model_path, device=device)
            self.num_splats = len(self.splats["means"])
        else:
            ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
            sp = ckpt["splats"]
            self.splats = {k: v.detach().to(device) for k, v in sp.items() if torch.is_tensor(v)}
            self.num_splats = len(self.splats["means"])
            if model_type == "omega_ckpt":
                self.app = FrozenAppearance(ckpt["app_module"]).to(device)
            elif model_type != "2dgs_ckpt":
                raise ValueError(f"Unknown model_type: {model_type}")

    @torch.inference_mode()
    def render_batch(self, viewmats: torch.Tensor, Ks: torch.Tensor, width: int, height: int):
        """Returns rgb [B, H, W, 3], depth [B, H, W], alpha [B, H, W]."""
        s = self.splats
        scales = torch.exp(s["scales"])
        opac = torch.sigmoid(s["opacities"])

        if self.model_type == "ply":
            colors = torch.cat([s["sh0"], s["shN"]], dim=1)
            renders, alphas, _ = rasterization(
                means=s["means"],
                quats=s["quats"],
                scales=scales,
                opacities=opac,
                colors=colors,
                viewmats=viewmats,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=3,
                near_plane=0.05,
                far_plane=50.0,
                packed=False,
                render_mode="RGB+ED",
            )
            return renders[..., :3].clamp(0.0, 1.0), renders[..., 3], alphas[..., 0]

        elif self.model_type == "2dgs_ckpt":
            colors = torch.cat([s["sh0"], s["shN"]], dim=1)
            renders, _ = rasterization_2dgs(
                means=s["means"],
                quats=s["quats"],
                scales=scales,
                opacities=opac,
                colors=colors,
                viewmats=viewmats,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=3,
                near_plane=0.05,
                far_plane=50.0,
                packed=False,
                render_mode="RGB+ED",
            )
            # Prefer median depth if finite, fallback to expected depth
            med_d = renders[5][..., 0]
            ed_d = renders[0][..., 3]
            d = torch.where(med_d > 0.05, med_d, ed_d)
            return renders[0][..., :3].clamp(0.0, 1.0), d, renders[1][..., 0]

        else:  # omega_ckpt
            c2w = torch.linalg.inv(viewmats)
            B = len(viewmats)
            colors = torch.empty((B, self.num_splats, 3), device=self.device)
            chunk = 262144
            for start in range(0, self.num_splats, chunk):
                end = start + chunk
                dirs = s["means"][None, start:end] - c2w[:, None, :3, 3]
                logits = self.app(s["features"][start:end], dirs, 0) + s["colors"][None, start:end]
                colors[:, start:end] = torch.nan_to_num(logits, 0.0, 10.0, -10.0).clamp(-10.0, 10.0).sigmoid()
            renders, _ = rasterization_2dgs(
                means=s["means"],
                quats=s["quats"],
                scales=scales,
                opacities=opac,
                colors=colors,
                viewmats=viewmats,
                Ks=Ks,
                width=width,
                height=height,
                near_plane=0.05,
                far_plane=50.0,
                packed=False,
                render_mode="RGB+ED",
            )
            med_d = renders[5][..., 0]
            ed_d = renders[0][..., 3]
            d = torch.where(med_d > 0.05, med_d, ed_d)
            return renders[0][..., :3].clamp(0.0, 1.0), d, renders[1][..., 0]


def sample_novel_robot_views(scene: str, n_views: int = 50, seed: int = 7) -> tuple[np.ndarray, int, int, list[dict]]:
    """Sample robot-eye poses (z = floor + 1.15 m, horizontal 90-deg camera) inside GT walkable area."""
    gt_dir = GT27_ROOT / scene
    nm = np.load(gt_dir / "navigation_sim/navmap.npz")
    z0 = float(json.loads((gt_dir / "gt_scene.json").read_text())["floor_level_z_in_source"])
    walk = nm["walkable"]
    origin, res = nm["origin"], float(nm["resolution"])
    sup_h = nm["support_height"]
    ys, xs = np.nonzero(walk)
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(ys), size=min(n_views, len(ys)), replace=False)

    W, H = 256, 192
    focal = W / (2.0 * math.tan(math.radians(90.0) / 2.0))
    K = np.array([[focal, 0.0, W / 2.0], [0.0, focal, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    views = []
    for k, idx in enumerate(sel):
        iy, ix = int(ys[idx]), int(xs[idx])
        pos = np.array([origin[0] + (ix + 0.5) * res, origin[1] + (iy + 0.5) * res, float(sup_h[iy, ix]) + z0 + 1.15], dtype=np.float32)
        yaw = float(rng.uniform(0, 2 * math.pi))
        pitch = float(rng.uniform(-0.15, 0.10))
        # Optical camera axes in world (Z=forward, X=right, Y=down)
        fwd = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)], dtype=np.float32)
        up_w = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(fwd, up_w)
        right /= max(np.linalg.norm(right), 1e-8)
        down = np.cross(fwd, right)
        R_c2w = np.stack([right, down, fwd], axis=1)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = R_c2w
        c2w[:3, 3] = pos
        views.append({"name": f"robot_{k:03d}", "w2c": np.linalg.inv(c2w).astype(np.float32)})
    return K, W, H, views


@torch.inference_mode()
def measure_fps(model: ModelWrapper, sample_w2c: np.ndarray, K_960: np.ndarray, device: str = "cuda") -> dict:
    """Measure rendering FPS at 224x224 (batch 1 & 16) and 960x720 (batch 1)."""
    vm1 = torch.as_tensor(sample_w2c, device=device)[None]
    K_960_t = torch.as_tensor(K_960, device=device)[None]
    f_224 = 224.0 / (2.0 * math.tan(math.radians(90.0) / 2.0))
    K_224_t = torch.tensor([[[f_224, 0.0, 112.0], [0.0, f_224, 112.0], [0.0, 0.0, 1.0]]], device=device)

    results = {}
    for label, w, h, b, K_use in [
        ("fps_224_b1", 224, 224, 1, K_224_t),
        ("fps_224_b16", 224, 224, 16, K_224_t.expand(16, -1, -1).contiguous()),
        ("fps_960_b1", 960, 720, 1, K_960_t),
    ]:
        vms = vm1.expand(b, -1, -1).contiguous()
        for _ in range(5):
            model.render_batch(vms, K_use, w, h)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        iters = 25
        for _ in range(iters):
            model.render_batch(vms, K_use, w, h)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        results[label] = float((iters * b) / dt)
    return results


def compute_gmae(d_rend: np.ndarray, alpha: np.ndarray, d_mesh: np.ndarray, min_d: float = 0.3, max_d: float = 3.0) -> dict:
    """Visual-collision depth discrepancy over valid collision rays in [0.3, 3.0] m."""
    m_hit = (d_mesh >= min_d) & (d_mesh <= max_d)
    if not m_hit.any():
        return {"gmae_median_cm": float("nan"), "gmae_mae_cm": float("nan"), "gmae_over5cm_pct": float("nan"), "alpha_coverage_pct": 0.0}
    cov = (alpha[m_hit] > 0.5).mean() * 100.0
    both = m_hit & (alpha > 0.5) & (d_rend > 0.05)
    if not both.any():
        return {"gmae_median_cm": float("nan"), "gmae_mae_cm": float("nan"), "gmae_over5cm_pct": float("nan"), "alpha_coverage_pct": float(cov)}
    err = np.abs(d_rend[both] - d_mesh[both])
    return {
        "gmae_median_cm": float(np.median(err) * 100.0),
        "gmae_mae_cm": float(err.mean() * 100.0),
        "gmae_over5cm_pct": float((err > 0.05).mean() * 100.0),
        "alpha_coverage_pct": float(cov),
    }


def compute_splat_mesh_distance(splats: dict, mesh_path: Path, n_samples: int = 250_000) -> dict:
    """Measure direct 3D Euclidean nearest distance from Gaussian centers to the collision mesh."""
    mesh = trimesh.load(str(mesh_path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    pts, _ = trimesh.sample.sample_surface(mesh, n_samples)
    tree = cKDTree(pts)
    xyz = splats["means"].detach().cpu().numpy()
    opa = torch.sigmoid(splats["opacities"].detach()).cpu().numpy()
    d, _ = tree.query(xyz, workers=4)
    m = opa > 0.3
    return {
        "all_p50_cm": float(np.median(d) * 100.0),
        "all_p90_cm": float(np.percentile(d, 90) * 100.0),
        "all_over5cm_pct": float((d > 0.05).mean() * 100.0),
        "opa03_p50_cm": float(np.median(d[m]) * 100.0) if m.any() else float("nan"),
        "opa03_over5cm_pct": float((d[m] > 0.05).mean() * 100.0) if m.any() else float("nan"),
    }


def save_contact_sheet(out_path: Path, panels: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]):
    """Save 3-row visual inspection PNG: GT RGB | Rendered 3DGS | Depth Error (0-10cm) | Mesh Normal."""
    rows = []
    for gt_rgb, pred_rgb, d_err, d_valid, n_cam in panels:
        h, w = gt_rgb.shape[:2]
        err_norm = np.clip(d_err / 0.10, 0.0, 1.0)
        err_u8 = (err_norm * 255).astype(np.uint8)
        err_col = cv2.cvtColor(cv2.applyColorMap(err_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        err_col[~d_valid] = 0
        n_vis = ((np.clip(n_cam, -1.0, 1.0) * 0.5 + 0.5) * 255).astype(np.uint8)
        row = np.concatenate([gt_rgb, pred_rgb, err_col, n_vis], axis=1)
        row = cv2.resize(row, (w * 2, h // 2), interpolation=cv2.INTER_AREA)
        rows.append(row)
    grid = np.concatenate(rows, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


@torch.inference_mode()
def evaluate_visual_and_alignment(
    scene: str,
    label: str,
    model_type: str,
    model_path: Path,
    mesh_path: Path,
    save_sheet: bool = True,
    device: str = "cuda",
) -> dict:
    dataset = load_pinhole_views(scene, target_w=960, target_h=720)
    K_np, W, H = dataset["K"], dataset["width"], dataset["height"]
    K_t = torch.as_tensor(K_np, device=device)[None]

    model = ModelWrapper(model_type, model_path, device=device)

    # 1. Held-out test split RGB + GMAE
    test_views = dataset["test"]
    mesh_d_test, mesh_n_test = precompute_mesh_targets(mesh_path, K_np, W, H, test_views)

    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = LearnedPerceptualImagePatchSimilarity(normalize=True).to(device)

    psnrs, psnrs_exp, ssims, ssims_exp, lpipss, lpipss_exp = [], [], [], [], [], []
    d_rend_test_all, alpha_test_all, d_mesh_test_all = [], [], []
    panels = []

    for i, fr in enumerate(test_views):
        gt_u8 = fr["rgb"]
        gt_img = torch.as_tensor(gt_u8, dtype=torch.float32, device=device) / 255.0
        gt_t = gt_img.permute(2, 0, 1)[None]
        vm = torch.as_tensor(fr["w2c"], device=device)[None]
        rgb_p, d_p, a_p = model.render_batch(vm, K_t, W, H)
        pred_t = rgb_p.permute(0, 3, 1, 2)

        psnrs.append(float(psnr_fn(pred_t, gt_t).item()))
        # Diagnostic per-image affine exposure alignment (a * pred + b per channel)
        pr_f = rgb_p[0].reshape(-1, 3)
        gt_f = gt_img.reshape(-1, 3)
        pr_c = pr_f - pr_f.mean(0)
        gt_c = gt_f - gt_f.mean(0)
        a_fit = (pr_c * gt_c).sum(0) / (pr_c.square().sum(0) + 1e-6)
        b_fit = gt_f.mean(0) - a_fit * pr_f.mean(0)
        pred_exp = (rgb_p[0] * a_fit + b_fit).clamp(0.0, 1.0).permute(2, 0, 1)[None]
        psnrs_exp.append(float(psnr_fn(pred_exp, gt_t).item()))

        ssims.append(float(ssim_fn(pred_t, gt_t).item()))
        ssims_exp.append(float(ssim_fn(pred_exp, gt_t).item()))
        lpipss.append(float(lpips_fn(pred_t, gt_t).item()))
        lpipss_exp.append(float(lpips_fn(pred_exp, gt_t).item()))

        dr_np = d_p[0].cpu().numpy()
        al_np = a_p[0].cpu().numpy()
        dm_np = mesh_d_test[i].astype(np.float32)
        d_rend_test_all.append(dr_np)
        alpha_test_all.append(al_np)
        d_mesh_test_all.append(dm_np)

        if save_sheet and i in (0, len(test_views) // 2, max(0, len(test_views) - 1)) and len(panels) < 3:
            pred_u8 = (rgb_p[0].cpu().numpy() * 255.0).astype(np.uint8)
            d_err = np.abs(dr_np - dm_np)
            d_val = (dm_np >= 0.3) & (dm_np <= 3.0) & (al_np > 0.5)
            panels.append((gt_u8, pred_u8, d_err, d_val, mesh_n_test[i].astype(np.float32)))

    test_gmae = compute_gmae(np.stack(d_rend_test_all), np.stack(alpha_test_all), np.stack(d_mesh_test_all))

    # 2. Novel robot-eye viewpoints
    K_rob, Wr, Hr, rob_views = sample_novel_robot_views(scene, n_views=50)
    mesh_d_rob, _ = precompute_mesh_targets(mesh_path, K_rob, Wr, Hr, rob_views)
    K_rob_t = torch.as_tensor(K_rob, device=device)[None]
    dr_r, al_r, dm_r = [], [], []
    for i, fr in enumerate(rob_views):
        vm = torch.as_tensor(fr["w2c"], device=device)[None]
        _, d_p, a_p = model.render_batch(vm, K_rob_t, Wr, Hr)
        dr_r.append(d_p[0].cpu().numpy())
        al_r.append(a_p[0].cpu().numpy())
        dm_r.append(mesh_d_rob[i].astype(np.float32))
    robot_gmae = compute_gmae(np.stack(dr_r), np.stack(al_r), np.stack(dm_r))

    # 3. FPS benchmark & 3D splat-to-mesh alignment
    fps = measure_fps(model, test_views[0]["w2c"], K_np, device=device)
    splat_mesh_dist = compute_splat_mesh_distance(model.splats, mesh_path)

    if save_sheet and panels:
        save_contact_sheet(OUT_ROOT / "figures" / f"{scene}_{label}_visual.png", panels)

    out = {
        "scene": scene,
        "label": label,
        "model_type": model_type,
        "num_splats": int(model.num_splats),
        "test_views": len(test_views),
        "psnr": float(np.mean(psnrs)),
        "psnr_exp": float(np.mean(psnrs_exp)),
        "ssim": float(np.mean(ssims)),
        "ssim_exp": float(np.mean(ssims_exp)),
        "lpips": float(np.mean(lpipss)),
        "lpips_exp": float(np.mean(lpipss_exp)),
        **fps,
        "test_gmae": test_gmae,
        "robot_gmae": robot_gmae,
        "splat_mesh_dist": splat_mesh_dist,
    }
    print(
        f"VISUAL {scene}/{label:18s} | PSNR={out['psnr']:5.2f} (exp={out['psnr_exp']:5.2f}) SSIM={out['ssim']:.3f} LPIPS={out['lpips']:.3f} | "
        f"splats={out['num_splats']:,} | FPS(224b1/b16/960)={out['fps_224_b1']:.0f}/{out['fps_224_b16']:.0f}/{out['fps_960_b1']:.0f} | "
        f"GMAE(test/rob) med={test_gmae['gmae_median_cm']:.2f}/{robot_gmae['gmae_median_cm']:.2f}cm >5cm={test_gmae['gmae_over5cm_pct']:.1f}/{robot_gmae['gmae_over5cm_pct']:.1f}% | "
        f"3Ddist(all/opa03)={splat_mesh_dist['all_p50_cm']:.2f}/{splat_mesh_dist['opa03_p50_cm']:.2f}cm (>5cm={splat_mesh_dist['all_over5cm_pct']:.1f}%)",
        flush=True,
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--model_type", required=True, choices=["ply", "2dgs_ckpt", "omega_ckpt"])
    p.add_argument("--model_path", type=Path, required=True)
    p.add_argument("--mesh_path", type=Path, required=True)
    p.add_argument("--output", type=Path, default=OUT_ROOT / "step3_visual_metrics.json")
    p.add_argument("--no_sheet", action="store_true")
    args = p.parse_args()

    res = evaluate_visual_and_alignment(
        scene=args.scene,
        label=args.label,
        model_type=args.model_type,
        model_path=args.model_path,
        mesh_path=args.mesh_path,
        save_sheet=not args.no_sheet,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_res = json.loads(args.output.read_text()) if args.output.exists() else {}
    all_res[f"{args.scene}/{args.label}"] = res
    args.output.write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
