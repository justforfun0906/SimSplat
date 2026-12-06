"""Step 5C.2: Cross-dataset MuSHRoom (honka, classroom) Real2Sim generalization benchmark.

Modes:
  --mode train    : Canonicalize iPhone frames -> ICP GT frame, run Stage A1+A2+A3 + visual/USD eval (PY_RECON).
  --mode eval_nav : Build navigation_simsplat_li, run GT/quality metrics, P2, P3, and USD parity (PY_NAV).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from simsplat.paths import DATA_ROOT, ISAAC_NAV_DIR as NAV_DIR, OMEGA_DIR, OUT_ROOT, REPO_ROOT, WORKSPACE_ROOT as ROOT
DEFAULT_CKPT = NAV_DIR / "outputs/p3_height_scan_s0/best_success.pt"

if str(OMEGA_DIR) not in sys.path:
    sys.path.insert(0, str(OMEGA_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(NAV_DIR))


def _edge_clean_depth(d: np.ndarray, d_min: float = 0.20, d_max: float = 4.5, lap_thresh: float = 0.04, cliff_thresh: float = 0.18) -> tuple[np.ndarray, int, int]:
    """Apply Stage A1 validity, interior-hole neighbor rejection, cliff guard, and 2nd-order disparity Laplacian."""
    valid = np.isfinite(d) & (d >= d_min) & (d <= d_max)
    d_val = np.where(valid, d, 0.0).astype(np.float32)

    pad_v = np.pad(valid, 1, mode="edge")
    nbr_valid = pad_v[:-2, 1:-1] & pad_v[2:, 1:-1] & pad_v[1:-1, :-2] & pad_v[1:-1, 2:]

    pad_d = np.pad(d_val, 1, mode="edge")
    cliff = np.maximum.reduce([
        np.abs(pad_d[:-2, 1:-1] - d_val),
        np.abs(pad_d[2:, 1:-1] - d_val),
        np.abs(pad_d[1:-1, :-2] - d_val),
        np.abs(pad_d[1:-1, 2:] - d_val),
    ]) / np.maximum(d_val, 0.1)

    inv_d = np.where(valid, 1.0 / np.maximum(d_val, 0.1), 0.0)
    lap_ok = np.ones_like(valid, dtype=bool)
    vx = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
    lx = np.abs(inv_d[:, :-2] - 2.0 * inv_d[:, 1:-1] + inv_d[:, 2:]) * d_val[:, 1:-1]
    lap_ok[:, 1:-1] &= (~vx) | (lx <= lap_thresh)
    vy = valid[:-2, :] & valid[1:-1, :] & valid[2:, :]
    ly = np.abs(inv_d[:-2, :] - 2.0 * inv_d[1:-1, :] + inv_d[2:, :]) * d_val[1:-1, :]
    lap_ok[1:-1, :] &= (~vy) | (ly <= lap_thresh)

    clean_mask = valid & nbr_valid & (cliff <= cliff_thresh) & lap_ok
    d_clean = np.where(clean_mask, d_val, 0.0).astype(np.float32)
    return d_clean, int(valid.sum()), int(clean_mask.sum())


def load_mushroom_dataset(room: str, max_train: int = 320, d_max: float = 4.5) -> dict:
    """Load MuSHRoom iPhone RGB+depth into GT scanner frame using canonical mean K and orthonormalized ICP."""
    import cv2

    cap_dir = DATA_ROOT / "room_datasets" / room / "iphone/long_capture"
    ref_dir = DATA_ROOT / "mushroom_reference/room_datasets" / room
    tf = json.loads((cap_dir / "transformations.json").read_text())
    icp = np.array(json.loads((ref_dir / "icp_iphone.json").read_text())["gt_transformation"], dtype=np.float64)
    test_stems = {line.strip() for line in (cap_dir / "test.txt").read_text().splitlines() if line.strip()}

    s_icp = float(np.cbrt(np.linalg.det(icp[:3, :3])))
    R_icp = icp[:3, :3] / s_icp

    frames = tf["frames"]
    ks = np.array([[f["fl_x"], f["fl_y"], f["cx"], f["cy"]] for f in frames], dtype=np.float32)
    fx_c, fy_c, cx_c, cy_c = ks.mean(0)
    K_canon = np.array([[fx_c, 0.0, cx_c], [0.0, fy_c, cy_c], [0.0, 0.0, 1.0]], dtype=np.float32)

    train_frames, test_frames = [], []
    for fr in frames:
        stem = Path(fr["file_path"]).stem
        (test_frames if stem in test_stems else train_frames).append(fr)

    if len(train_frames) > max_train:
        sel = np.linspace(0, len(train_frames) - 1, max_train, dtype=int)
        train_frames = [train_frames[int(i)] for i in sel]

    H_out, W_out = int(frames[0]["h"]), int(frames[0]["w"])

    def _load_list(fr_list: list[dict], with_depth: bool) -> list[dict]:
        items = []
        for fr in fr_list:
            stem = Path(fr["file_path"]).stem
            img_bgr = cv2.imread(str(cap_dir / fr["file_path"].lstrip("./")))
            if img_bgr is None:
                continue
            H_i, W_i = img_bgr.shape[:2]
            assert (W_i, H_i) == (W_out, H_out), f"Unexpected RGB shape {(W_i, H_i)} vs {(W_out, H_out)}"
            K_i = np.array([[fr["fl_x"], 0.0, fr["cx"]], [0.0, fr["fl_y"], fr["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
            map1, map2 = cv2.initUndistortRectifyMap(K_i, None, None, K_canon.astype(np.float64), (W_out, H_out), cv2.CV_32FC1)
            rgb = cv2.cvtColor(cv2.remap(img_bgr, map1, map2, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

            c2w_cv = np.array(fr["transform_matrix"], dtype=np.float64)
            c2w_cv[:, 1:3] *= -1.0  # OpenGL camera -> OpenCV camera
            c2w_gt = np.eye(4, dtype=np.float64)
            c2w_gt[:3, :3] = R_icp @ c2w_cv[:3, :3]
            c2w_gt[:3, 3] = icp[:3, :3] @ c2w_cv[:3, 3] + icp[:3, 3]
            w2c = np.linalg.inv(c2w_gt).astype(np.float32)

            entry = {"name": stem, "w2c": w2c, "rgb": rgb}
            if with_depth:
                dep_raw = cv2.imread(str(cap_dir / fr["depth_file_path"].lstrip("./")), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
                dep_c = cv2.remap(dep_raw, map1, map2, cv2.INTER_NEAREST) * s_icp
                d_clean, n_val, n_cln = _edge_clean_depth(dep_c, d_max=d_max)
                entry["depth_clean"] = d_clean
                entry["valid_px"] = n_val
                entry["clean_px"] = n_cln
            items.append(entry)
        return items

    train_data = _load_list(train_frames, with_depth=True)
    test_data = _load_list(test_frames, with_depth=False)
    return {
        "scene": f"mushroom_{room}",
        "K": K_canon,
        "width": W_out,
        "height": H_out,
        "s_icp": s_icp,
        "train": train_data,
        "test": test_data,
    }


def _sample_mushroom_robot_views(scene: str, n_views: int = 50, seed: int = 7) -> tuple[np.ndarray, int, int, list[dict]]:
    gt_dir = NAV_DIR / "assets/gt" / scene
    nm = np.load(gt_dir / "navigation_sim/navmap.npz")
    z0 = float(json.loads((gt_dir / "gt_scene.json").read_text())["floor_level_z_in_source"])
    walk = nm["walkable"]
    origin, res, sup_h = nm["origin"], float(nm["resolution"]), nm["support_height"]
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
        fwd = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)], dtype=np.float32)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        right /= max(np.linalg.norm(right), 1e-8)
        down = np.cross(fwd, right)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = np.stack([right, down, fwd], axis=1)
        c2w[:3, 3] = pos
        views.append({"name": f"robot_{k:03d}", "w2c": np.linalg.inv(c2w).astype(np.float32)})
    return K, W, H, views


def run_room_train(room: str, steps: int = 18_000) -> dict:
    """Execute Stage A1+A2+A3 and held-out visual/GMAE/3D-distance evaluation for one MuSHRoom room."""
    import torch
    import torch.nn.functional as F
    from gsplat.rendering import rasterization
    from gsplat.strategy import DefaultStrategy
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    from simsplat.depth_align import align_per_view_scales, build_covisibility_neighbors, filter_multiview_consistency
    from simsplat.eval_alignment import ModelWrapper, compute_gmae, compute_splat_mesh_distance, measure_fps, save_contact_sheet
    from simsplat.mesh_anchored_3dgs import (
        _prune_distant_floaters,
        depth_to_normals_cam,
        export_isaac_usd,
        init_gaussians_from_mesh,
        load_standard_3dgs_ply,
        precompute_mesh_targets,
        save_standard_3dgs_ply,
        ssim_loss_fn,
    )
    from simsplat.volumetric_sdf import build_sdf_mesh

    scene = f"mushroom_{room}"
    variant = "simsplat_li"
    device = "cuda"

    # Stage A1: load canonical frames & align per-view scales + multi-view consistency
    t0 = time.time()
    dataset = load_mushroom_dataset(room, max_train=320, d_max=4.5)
    K_np = dataset["K"]
    W, H = dataset["width"], dataset["height"]
    w2c_np = np.stack([fr["w2c"] for fr in dataset["train"]], axis=0)
    clean_np = np.stack([fr["depth_clean"] for fr in dataset["train"]], axis=0)
    names = [fr["name"] for fr in dataset["train"]]

    K_t = torch.as_tensor(K_np, device=device)
    w2c_t = torch.as_tensor(w2c_np, device=device)
    clean_t = torch.as_tensor(clean_np, device=device)

    neighbors = build_covisibility_neighbors(K_t, w2c_t, clean_t)
    scales, shifts = align_per_view_scales(K_t, w2c_t, clean_t, neighbors, mode="scale", anchor_median=True)
    s_t = torch.as_tensor(scales, device=device).view(-1, 1, 1)
    aligned = torch.where(clean_t > 0.2, clean_t * s_t, torch.zeros_like(clean_t)).clamp(min=0.0)
    filtered, mv_stats = filter_multiview_consistency(K_t, w2c_t, aligned, neighbors)

    a1_dir = OUT_ROOT / scene / "aligned_lidar"
    a1_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a1_dir / "depths.npz",
        depths=filtered.cpu().numpy().astype(np.float16),
        K=K_np,
        w2c=w2c_np,
        names=np.array(names),
        scales=scales,
        shifts=shifts,
    )
    edge_kept_pct = 100.0 * sum(fr["clean_px"] for fr in dataset["train"]) / max(sum(fr["valid_px"] for fr in dataset["train"]), 1)
    a1_stats = {
        "scene": scene,
        "views": len(names),
        "test_views": len(dataset["test"]),
        "s_icp": dataset["s_icp"],
        "edge_kept_pct": edge_kept_pct,
        "scale_std_pct": float(np.std(np.log(scales)) * 100.0),
        **mv_stats,
        "seconds": time.time() - t0,
    }
    (a1_dir / "alignment_stats.json").write_text(json.dumps(a1_stats, indent=2))
    print(f"[{scene}] Stage A1: {a1_stats['views']} train / {a1_stats['test_views']} test | mv_drop={a1_stats['mv_removed_pct']:.2f}% scale_std={a1_stats['scale_std_pct']:.2f}% in {a1_stats['seconds']:.1f}s", flush=True)

    # Free GPU before Stage A2 Open3D TSDF
    del K_t, w2c_t, clean_t, aligned, filtered
    torch.cuda.empty_cache()

    # Stage A2: carved SDF mesh
    mesh_path = build_sdf_mesh(scene=scene, prior="lidar", variant=variant, depth_max=4.5, carve=True, use_aligned=True)

    # Stage A3: 18,000-step mesh-anchored 3DGS (Attempt 1 verified hyperparameters)
    t_gs = time.time()
    out_dir = OUT_ROOT / scene / variant
    K_t = torch.as_tensor(K_np, device=device)
    mesh_depths, mesh_normals = precompute_mesh_targets(mesh_path, K_np, W, H, dataset["train"])
    splats, anchor_pts = init_gaussians_from_mesh(mesh_path, dataset, mesh_depths, n_init=350_000, device=device)
    anchor_tree = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(anchor_pts)
    anchor_pts_t = torch.as_tensor(anchor_pts, device=device, dtype=torch.float32)
    scene_scale = max(float(np.linalg.norm(anchor_pts.max(0) - anchor_pts.min(0))) * 0.5, 1.0)

    lrs = {"means": 1.2e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20.0}
    optimizers = {k: torch.optim.Adam([{"params": v, "lr": lrs[k], "name": k}], eps=1e-15) for k, v in splats.items()}
    sched_means = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / max(steps, 1)))

    refine_stop = min(int(steps * 0.64), 11_500)
    strategy = DefaultStrategy(
        prune_opa=0.01, grow_grad2d=0.0008, grow_scale3d=0.012, prune_scale3d=0.15,
        refine_start_iter=500, refine_stop_iter=refine_stop, reset_every=3000, refine_every=100, absgrad=True,
    )
    strategy.check_sanity(splats, optimizers)
    strat_state = strategy.initialize_state(scene_scale=scene_scale)

    n_train = len(dataset["train"])
    train_viewmats = torch.stack([torch.as_tensor(fr["w2c"], device=device) for fr in dataset["train"]], dim=0)
    train_rgbs = [torch.as_tensor(fr["rgb"], dtype=torch.float32, device=device) / 255.0 for fr in dataset["train"]]
    log_g = torch.nn.Parameter(torch.zeros((n_train, 3), dtype=torch.float32, device=device))
    opt_exp = torch.optim.Adam([log_g], lr=5e-4, eps=1e-15)

    rng = np.random.default_rng(42)
    order = rng.permutation(n_train)
    cursor, total_floater_pruned, target_anchor = 0, 0, None
    max_splats, lambda_depth, lambda_normal, lambda_flat, lambda_sh, lambda_scale_max, lambda_anchor, anchor_deadzone = 1_100_000, 0.15, 0.03, 0.05, 0.01, 0.05, 2.0, 0.015

    for step in range(steps):
        if cursor >= n_train:
            order = rng.permutation(n_train)
            cursor = 0
        idx = int(order[cursor])
        cursor += 1
        rgb_gt = train_rgbs[idx]
        d_mesh = torch.as_tensor(mesh_depths[idx].astype(np.float32), device=device)
        n_mesh = torch.as_tensor(mesh_normals[idx].astype(np.float32), device=device)
        viewmat = train_viewmats[idx : idx + 1]
        sh_deg = min(step // 1000, 3)
        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        scales_act = torch.exp(splats["scales"])
        opac = torch.sigmoid(splats["opacities"])

        renders, alphas, info = rasterization(
            means=splats["means"], quats=splats["quats"], scales=scales_act, opacities=opac, colors=colors,
            viewmats=viewmat, Ks=K_t[None], width=W, height=H, sh_degree=sh_deg, near_plane=0.05, far_plane=50.0,
            packed=True, absgrad=True, render_mode="RGB+ED",
        )
        rgb_raw, d_pred, alpha = renders[0, ..., :3], renders[0, ..., 3], alphas[0, ..., 0]
        strategy.step_pre_backward(splats, optimizers, strat_state, step, info)

        if step >= 1000:
            g_eff = torch.exp((log_g[idx] - log_g.mean(dim=0)).clamp(-0.20, 0.20))
            rgb_adj = rgb_raw * g_eff
        else:
            rgb_adj = rgb_raw
        rgb_pred = rgb_adj.clamp(0.0, 1.0)
        loss = 0.8 * F.l1_loss(rgb_adj, rgb_gt) + 0.2 * (1.0 - ssim_loss_fn(rgb_pred.permute(2, 0, 1)[None], rgb_gt.permute(2, 0, 1)[None]))
        if step >= 1000:
            loss = loss + 0.15 * F.l1_loss(rgb_raw, rgb_gt) + 0.05 * log_g[idx].square().mean()

        valid_d = (d_mesh > 0.2) & (d_mesh < 6.5) & (alpha > 0.5)
        w_d = lambda_depth if step < refine_stop else lambda_depth * 0.6
        if valid_d.any() and w_d > 0:
            loss = loss + w_d * F.smooth_l1_loss(d_pred[valid_d], d_mesh[valid_d], beta=0.02)
        if step >= 1000 and lambda_normal > 0:
            n_pred = depth_to_normals_cam(d_pred[None], K_t)[0]
            valid_n = valid_d & (torch.linalg.norm(n_mesh, dim=-1) > 0.5) & (torch.linalg.norm(n_pred, dim=-1) > 0.5)
            if valid_n.any():
                loss = loss + lambda_normal * (1.0 - (n_pred[valid_n] * n_mesh[valid_n]).sum(dim=-1).clamp(-1.0, 1.0)).mean()
        if lambda_flat > 0:
            loss = loss + lambda_flat * scales_act.min(dim=-1).values.mean()
        if lambda_scale_max > 0:
            loss = loss + lambda_scale_max * F.relu(scales_act.max(dim=-1).values - 0.08).mean()
        if lambda_sh > 0 and sh_deg > 0:
            loss = loss + lambda_sh * splats["shN"].square().mean()
        if lambda_anchor > 0:
            n_cur = splats["means"].shape[0]
            if target_anchor is None or target_anchor.shape[0] != n_cur or step % 500 == 0:
                with torch.no_grad():
                    _, nn_idx = anchor_tree.query(splats["means"].detach().cpu().numpy(), workers=4)
                    target_anchor = anchor_pts_t[torch.as_tensor(nn_idx, device=device, dtype=torch.long)]
            anchor_dist = torch.linalg.norm(splats["means"] - target_anchor, dim=-1)
            loss = loss + lambda_anchor * F.relu(anchor_dist - anchor_deadzone).clamp(max=0.12).square().mean()

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step >= 1000:
            opt_exp.step()
        opt_exp.zero_grad(set_to_none=True)
        sched_means.step()

        strategy.grow_grad2d = 1e9 if len(splats["means"]) >= max_splats else 0.0008
        strategy.step_post_backward(splats, optimizers, strat_state, step, info, packed=True)
        if step in (1500, 2800, 4500, 5800, 7500, 8800, 11200):
            total_floater_pruned += _prune_distant_floaters(splats, optimizers, strat_state, anchor_tree)
        if (step + 1) % 3000 == 0 or step == steps - 1:
            print(f"  [{scene}] step {step+1:5d}/{steps} | loss={loss.item():.4f} | splats={len(splats['means']):,}", flush=True)

    train_s = time.time() - t_gs
    ply_path = out_dir / "splats.ply"
    save_standard_3dgs_ply(ply_path, splats)
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    reloaded = load_standard_3dgs_ply(ply_path, device=device)
    parity_diffs = []
    with torch.inference_mode():
        for fr in dataset["test"][: min(3, len(dataset["test"]))]:
            gt_rgb = (torch.as_tensor(fr["rgb"], dtype=torch.float32, device=device) / 255.0).permute(2, 0, 1)[None]
            vm = torch.as_tensor(fr["w2c"], device=device)[None]
            r_mem, _, _ = rasterization(splats["means"], splats["quats"], torch.exp(splats["scales"]), torch.sigmoid(splats["opacities"]), torch.cat([splats["sh0"], splats["shN"]], dim=1), vm, K_t[None], W, H, sh_degree=3, packed=False, render_mode="RGB")
            r_ply, _, _ = rasterization(reloaded["means"], reloaded["quats"], torch.exp(reloaded["scales"]), torch.sigmoid(reloaded["opacities"]), torch.cat([reloaded["sh0"], reloaded["shN"]], dim=1), vm, K_t[None], W, H, sh_degree=3, packed=False, render_mode="RGB")
            parity_diffs.append(abs(float(psnr_fn(r_mem[0].clamp(0, 1).permute(2, 0, 1)[None], gt_rgb).item()) - float(psnr_fn(r_ply[0].clamp(0, 1).permute(2, 0, 1)[None], gt_rgb).item())))
    max_parity = max(parity_diffs) if parity_diffs else 0.0
    usd_path = export_isaac_usd(scene, ply_path, out_dir)

    # Free training memory cleanly, then run visual + alignment eval from reloaded PLY
    del splats, reloaded, train_rgbs, optimizers
    torch.cuda.empty_cache()

    model = ModelWrapper("ply", ply_path, device=device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = LearnedPerceptualImagePatchSimilarity(normalize=True).to(device)
    mesh_d_test, mesh_n_test = precompute_mesh_targets(mesh_path, K_np, W, H, dataset["test"])

    psnrs, psnrs_exp, ssims, ssims_exp, lpipss, lpipss_exp = [], [], [], [], [], []
    dr_t, al_t, dm_t, panels = [], [], [], []
    with torch.inference_mode():
        for i, fr in enumerate(dataset["test"]):
            gt_u8 = fr["rgb"]
            gt_img = torch.as_tensor(gt_u8, dtype=torch.float32, device=device) / 255.0
            gt_t = gt_img.permute(2, 0, 1)[None]
            vm = torch.as_tensor(fr["w2c"], device=device)[None]
            rgb_p, d_p, a_p = model.render_batch(vm, K_t[None], W, H)
            pred_t = rgb_p.permute(0, 3, 1, 2)
            psnrs.append(float(psnr_fn(pred_t, gt_t).item()))
            pr_f, gt_f = rgb_p[0].reshape(-1, 3), gt_img.reshape(-1, 3)
            pr_c, gt_c = pr_f - pr_f.mean(0), gt_f - gt_f.mean(0)
            a_fit = (pr_c * gt_c).sum(0) / (pr_c.square().sum(0) + 1e-6)
            b_fit = gt_f.mean(0) - a_fit * pr_f.mean(0)
            pred_exp = (rgb_p[0] * a_fit + b_fit).clamp(0.0, 1.0).permute(2, 0, 1)[None]
            psnrs_exp.append(float(psnr_fn(pred_exp, gt_t).item()))
            ssims.append(float(ssim_fn(pred_t, gt_t).item()))
            ssims_exp.append(float(ssim_fn(pred_exp, gt_t).item()))
            lpipss.append(float(lpips_fn(pred_t, gt_t).item()))
            lpipss_exp.append(float(lpips_fn(pred_exp, gt_t).item()))
            dr_np, al_np, dm_np = d_p[0].cpu().numpy(), a_p[0].cpu().numpy(), mesh_d_test[i].astype(np.float32)
            dr_t.append(dr_np); al_t.append(al_np); dm_t.append(dm_np)
            if i in (0, len(dataset["test"]) // 2, max(0, len(dataset["test"]) - 1)) and len(panels) < 3:
                d_val = (dm_np >= 0.3) & (dm_np <= 3.0) & (al_np > 0.5)
                panels.append((gt_u8, (rgb_p[0].cpu().numpy() * 255.0).astype(np.uint8), np.abs(dr_np - dm_np), d_val, mesh_n_test[i].astype(np.float32)))

    test_gmae = compute_gmae(np.stack(dr_t), np.stack(al_t), np.stack(dm_t))
    K_rob, Wr, Hr, rob_views = _sample_mushroom_robot_views(scene, n_views=50)
    mesh_d_rob, _ = precompute_mesh_targets(mesh_path, K_rob, Wr, Hr, rob_views)
    K_rob_t = torch.as_tensor(K_rob, device=device)[None]
    dr_r, al_r, dm_r = [], [], []
    with torch.inference_mode():
        for i, fr in enumerate(rob_views):
            _, d_p, a_p = model.render_batch(torch.as_tensor(fr["w2c"], device=device)[None], K_rob_t, Wr, Hr)
            dr_r.append(d_p[0].cpu().numpy()); al_r.append(a_p[0].cpu().numpy()); dm_r.append(mesh_d_rob[i].astype(np.float32))
    robot_gmae = compute_gmae(np.stack(dr_r), np.stack(al_r), np.stack(dm_r))
    fps = measure_fps(model, dataset["test"][0]["w2c"], K_np, device=device)
    splat_mesh_dist = compute_splat_mesh_distance(model.splats, mesh_path)
    if panels:
        save_contact_sheet(OUT_ROOT / "figures" / f"{scene}_{variant}_visual.png", panels)

    visual_res = {
        "scene": scene,
        "variant": variant,
        "num_splats": int(model.num_splats),
        "train_views": len(dataset["train"]),
        "test_views": len(dataset["test"]),
        "train_seconds": train_s,
        "a1_stats": a1_stats,
        "ply_reload_max_psnr_diff_db": max_parity,
        "usd_path": str(usd_path) if usd_path else None,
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
    print(f"MUSHROOM VISUAL {scene}: PSNR={visual_res['psnr']:.2f} (exp={visual_res['psnr_exp']:.2f}) SSIM={visual_res['ssim']:.3f} LPIPS={visual_res['lpips']:.3f} FPS(224b1/b16/native)={visual_res['fps_224_b1']:.0f}/{visual_res['fps_224_b16']:.0f}/{visual_res['fps_960_b1']:.0f} testGMAE={test_gmae['gmae_median_cm']:.2f}cm 3Ddist={splat_mesh_dist['all_p50_cm']:.2f}cm", flush=True)
    return visual_res


def _run_probe_retry(cmd: list[str], out_dir: Path, sentinel_names: tuple[str, ...], log_path: Path, timeout_s: int = 360, clean_dir: bool = False):
    for attempt in (1, 2):
        if clean_dir:
            shutil.rmtree(out_dir, ignore_errors=True)
            out_dir.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            for s in sentinel_names:
                sp = out_dir / s
                if sp.exists():
                    sp.unlink()
        try:
            proc = subprocess.run(cmd, cwd=NAV_DIR, capture_output=True, text=True, timeout=timeout_s)
            log_path.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
            if proc.returncode == 0 and all((out_dir / s).exists() for s in sentinel_names):
                return
            err = f"rc={proc.returncode}"
        except subprocess.TimeoutExpired as exc:
            log_path.write_text(f"TIMEOUT {timeout_s}s\n")
            err = f"timeout {timeout_s}s"
        if attempt == 1:
            print(f"[RETRY] {out_dir.name} attempt 1 failed ({err}), retrying...", flush=True)
            time.sleep(5)
        else:
            raise RuntimeError(f"Failed {cmd} after 2 attempts ({err})")


def run_room_nav_eval(room: str, py_nav: str) -> dict:
    """Execute MuSHRoom collision mesh preparation, GT/quality metrics, P2, P3, and USD parity (PY_NAV)."""
    scene = f"mushroom_{room}"
    variant = "simsplat_li"
    mesh_path = OUT_ROOT / scene / variant / "mesh.ply"
    gt_dir = NAV_DIR / "assets/gt" / scene
    nav_dir = gt_dir / f"navigation_{variant}"
    plan_dir = gt_dir / "navigation_sim"
    pairs_file = gt_dir / "pairs_3_9m.json"
    out_dir = OUT_ROOT / scene / variant

    # 1. Prepare GT navigation (OMIT --already_aligned because mesh.ply is in Faro GT frame -> shifts -z0!)
    subprocess.run([py_nav, "scripts/prepare_gt_navigation.py", "--scene", scene, "--variant", variant, "--mesh", str(mesh_path), "--target_faces", "0"], cwd=NAV_DIR, check=True)
    # 2. GT nav metrics
    gt_m_path = out_dir / "gt_metrics.json"
    subprocess.run([py_nav, "scripts/gt_nav_metrics.py", "--scene", scene, "--output", str(gt_m_path), f"{variant}={mesh_path}"], cwd=NAV_DIR, check=True)
    gt_m = json.loads(gt_m_path.read_text())[f"{scene}/{variant}"]
    # 3. Standard & reference-free quality metrics
    q_m_path = out_dir / "qual_metrics.json"
    subprocess.run([py_nav, "scripts/mesh_quality_metrics.py", "--scene", scene, "--no_cameras", "--output", str(q_m_path), f"{variant}={mesh_path}"], cwd=NAV_DIR, check=True)
    qual_m = json.loads(q_m_path.read_text())[f"{scene}/{variant}"]

    # 4. P2 run & plan probes (strictly sequential, with retry & sentinel check)
    p2_run_dir = out_dir / "p2_run"
    p2_plan_dir = out_dir / "p2_plan"
    p2_run_dir.mkdir(parents=True, exist_ok=True)
    p2_plan_dir.mkdir(parents=True, exist_ok=True)
    _run_probe_retry([py_nav, "scripts/eval_planner_probe.py", "--physics_nav", str(nav_dir), "--plan_nav", str(plan_dir), "--pairs_file", str(pairs_file), "--output", str(p2_run_dir), "--timeout_s", "60"], p2_run_dir, ("results.json",), out_dir / "p2_run.log")
    _run_probe_retry([py_nav, "scripts/eval_planner_probe.py", "--physics_nav", str(plan_dir), "--plan_nav", str(nav_dir), "--pairs_file", str(pairs_file), "--output", str(p2_plan_dir), "--timeout_s", "60"], p2_plan_dir, ("results.json",), out_dir / "p2_plan.log")

    def _p2_counts(p: Path) -> dict:
        d = json.loads(p.read_text())
        s = d.get("summary", {})
        return {"success": int(s.get("success", 0)), "fall": int(s.get("fall", 0)), "timeout": int(s.get("timeout", 0)), "invalid": int(s.get("invalid", 0))}

    p2_run = _p2_counts(p2_run_dir / "results.json")
    p2_plan = _p2_counts(p2_plan_dir / "results.json")

    # 5. P3 zero-shot height-scan rollout
    p3_dir = OUT_ROOT / "p3_eval" / scene / variant
    p3_dir.parent.mkdir(parents=True, exist_ok=True)
    _run_probe_retry([
        py_nav, "scripts/capture_pointgoal_rollouts.py", "--checkpoint", str(DEFAULT_CKPT),
        "--output", str(p3_dir), "--pairs", "all", "--pairs_file", str(pairs_file),
        "--nav_directory", str(nav_dir), "--plan_directory", str(plan_dir),
        "--cross_scene", "--timeout_s", "60", "--headless",
    ], p3_dir, ("manifest.json", "invalid_pairs.json"), out_dir / "p3.log", clean_dir=True)
    eps = json.loads((p3_dir / "manifest.json").read_text())["episodes"]
    inv = int(json.loads((p3_dir / "invalid_pairs.json").read_text())["invalid"])
    succ = sum(bool(e["success"]) for e in eps)
    fall = sum(bool(e["fall"]) and not bool(e["success"]) for e in eps)
    p3_res = {"p3": [succ, fall, len(eps) - succ - fall, inv], "p3_success": succ, "p3_fall": fall, "p3_timeout": len(eps) - succ - fall, "p3_invalid": inv}

    # 6. USD parity check via pxr.Usd
    from pxr import Usd, UsdGeom
    st_s = Usd.Stage.Open(str(out_dir / "splats.usdc"))
    st_c = Usd.Stage.Open(str(nav_dir / "collision_mesh.usdc"))
    pf_prims = [p for p in st_s.Traverse() if p.GetTypeName() == "ParticleField3DGaussianSplat"]
    has_pf = len(pf_prims) > 0
    pos_np = np.asarray(pf_prims[0].GetAttribute("positions").Get(), dtype=np.float32) if has_pf else np.zeros((0, 3), dtype=np.float32)
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    bb_c = bc.ComputeWorldBound(st_c.GetPseudoRoot()).GetRange()
    c_min, c_max = list(bb_c.GetMin()), list(bb_c.GetMax())
    s_min = pos_np.min(0).tolist() if len(pos_np) else []
    s_max = pos_np.max(0).tolist() if len(pos_np) else []
    usd_info = {
        "has_ParticleField3DGaussianSplat": has_pf,
        "num_splats_usd": int(len(pos_np)),
        "splats_bounds_min": [float(x) for x in s_min],
        "splats_bounds_max": [float(x) for x in s_max],
        "collision_bounds_min": [float(x) for x in c_min],
        "collision_bounds_max": [float(x) for x in c_max],
        "floor_z_p05_diff_cm": abs(float(np.percentile(pos_np[:, 2], 5)) - float(c_min[2])) * 100.0 if len(pos_np) else float("nan"),
        "xy_min_diff_cm": [abs(float(s_min[k]) - float(c_min[k])) * 100.0 for k in (0, 1)] if len(pos_np) else [],
    }
    print(f"MUSHROOM NAV {scene}: P2={p2_run['success']}/40 P3={succ}/40 | ch={qual_m['chamfer_l1_m']*100:.2f}cm f5={qual_m['fscore_5cm']*100:.1f}% ffree={gt_m['false_free_ratio']*100:.2f}% fh95={gt_m['floor_height_err_p95_cm']:.2f}cm | USD pf={has_pf} n={usd_info['num_splats_usd']}", flush=True)
    return {"gt_metrics": gt_m, "qual_metrics": qual_m, "p2_run": p2_run, "p2_plan": p2_plan, "p3_res": p3_res, "usd_verify": usd_info}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["train", "eval_nav"])
    p.add_argument("--rooms", nargs="+", default=["honka", "classroom"])
    p.add_argument("--steps", type=int, default=18_000)
    p.add_argument("--output", type=Path, default=OUT_ROOT / "phase2_mushroom_metrics.json")
    args = p.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_res = json.loads(args.output.read_text()) if args.output.exists() else {}
    for rm in args.rooms:
        key = f"mushroom_{rm}/simsplat_li"
        entry = all_res.get(key, {})
        if args.mode == "train":
            entry["visual"] = run_room_train(rm, steps=args.steps)
        else:
            entry["nav"] = run_room_nav_eval(rm, sys.executable)
        all_res[key] = entry
        args.output.write_text(json.dumps(all_res, indent=2))


if __name__ == "__main__":
    main()
