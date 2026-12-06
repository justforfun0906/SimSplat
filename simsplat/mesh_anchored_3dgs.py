"""Stage A3: Collision-mesh-anchored, fast photorealistic 3D Gaussian Splatting.

Initializes Gaussians directly on the Stage-A2 collision mesh, jointly optimizes
photometric RGB (L1 + SSIM) with collision-mesh raycast depth alignment, normal
consistency, flatness, and periodic surface-proximity floater pruning. Exports:
- Standard 3DGS .ply in the ScanNet++ scanner frame (verified reload parity < 0.05 dB)
- Floor-aligned Isaac Sim native ParticleField3DGaussianSplat (.usdc) paired with collision_mesh.usdc.

Usage:
  python -m simsplat.mesh_anchored_3dgs \
    --scene 5f99900f09 --variant simsplat_da3
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy

from simsplat.paths import GT_ROOT, ISAAC_PY, OUT_ROOT, USD_CONVERTER, WORK_ROOT, WORKSPACE_ROOT as ROOT
SH_C0 = 0.28209479177387814


def ssim_loss_fn(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Differentiable SSIM on [B, C, H, W] tensors in [0, 1]."""
    channel = img1.size(1)
    coords = torch.arange(window_size, dtype=img1.dtype, device=img1.device) - window_size // 2
    g = torch.exp(-(coords**2) / (2.0 * 1.5**2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :]).view(1, 1, window_size, window_size).expand(channel, 1, -1, -1).contiguous()
    pad = window_size // 2
    mu1 = F.conv2d(img1, win, padding=pad, groups=channel)
    mu2 = F.conv2d(img2, win, padding=pad, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1 = F.conv2d(img1 * img1, win, padding=pad, groups=channel) - mu1_sq
    sig2 = F.conv2d(img2 * img2, win, padding=pad, groups=channel) - mu2_sq
    sig12 = F.conv2d(img1 * img2, win, padding=pad, groups=channel) - mu1_mu2
    c1, c2 = 0.01**2, 0.03**2
    val = ((2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sig1 + sig2 + c2))
    return val.mean()


def load_pinhole_views(scene: str, target_w: int = 960, target_h: int = 720) -> dict:
    """Load undistorted alpha=0 pinhole RGB images for both train and test splits."""
    work = WORK_ROOT / scene
    poses = json.loads((work / "poses.json").read_text())
    split = json.loads((work / "split.json").read_text())
    train_set = set(split["train"])
    test_set = set(split["test"])

    cam = poses["camera"]
    fx, fy, cx, cy, *dist = cam["params"]
    sx, sy = target_w / cam["width"], target_h / cam["height"]
    K_scaled = np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_arr = np.array(dist[:4], dtype=np.float64)
    newK, _ = cv2.getOptimalNewCameraMatrix(K_scaled, dist_arr, (target_w, target_h), 0, (target_w, target_h))
    map1, map2 = cv2.initUndistortRectifyMap(K_scaled, dist_arr, None, newK, (target_w, target_h), cv2.CV_32FC1)

    train_data, test_data = [], []
    for fr in poses["frames"]:
        name = fr["name"]
        img = cv2.imread(str(work / "images" / name))
        if img is None:
            continue
        if (img.shape[1], img.shape[0]) != (target_w, target_h):
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        undist = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(undist, cv2.COLOR_BGR2RGB)
        item = {
            "name": name,
            "w2c": np.asarray(fr["w2c"], dtype=np.float32),
            "rgb": rgb,  # uint8 [H, W, 3]
        }
        if name in train_set:
            train_data.append(item)
        elif name in test_set:
            test_data.append(item)

    return {
        "K": newK.astype(np.float32),
        "width": target_w,
        "height": target_h,
        "train": train_data,
        "test": test_data,
    }


def precompute_mesh_targets(mesh_path: Path, K: np.ndarray, width: int, height: int, views: list[dict]):
    """Raycast collision mesh from every camera to get z-depth [H, W] and camera-frame normals [H, W, 3]."""
    mesh_legacy = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh_legacy)
    scene_rc = o3d.t.geometry.RaycastingScene()
    scene_rc.add_triangles(mesh_t)

    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    dirs_cam = np.stack(
        [(xs + 0.5 - K[0, 2]) / K[0, 0], (ys + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(xs)],
        axis=-1,
    )
    ray_len = np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    dirs_cam_unit = (dirs_cam / ray_len).reshape(-1, 3)
    z_cos = dirs_cam_unit[:, 2]  # multiplies t_hit to obtain camera-z depth

    depths, normals_cam = [], []
    for fr in views:
        w2c = fr["w2c"]
        R, t = w2c[:3, :3], w2c[:3, 3]
        origin = (-R.T @ t).astype(np.float32)
        dirs_w = (dirs_cam_unit @ R).astype(np.float32)
        rays = np.concatenate([np.broadcast_to(origin, dirs_w.shape), dirs_w], axis=-1)
        ans = scene_rc.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.float32))
        t_hit = ans["t_hit"].numpy()
        n_w = ans["primitive_normals"].numpy()

        hit = np.isfinite(t_hit) & (t_hit > 0.05) & (t_hit < 30.0)
        d = np.where(hit, t_hit * z_cos, 0.0).astype(np.float16)

        # Ensure normal points toward camera, then express in camera coordinates
        flip = np.sum(n_w * dirs_w, axis=-1) > 0
        n_w[flip] *= -1.0
        n_c = (n_w @ R.T).astype(np.float16)
        n_c[~hit] = 0.0

        depths.append(d.reshape(height, width))
        normals_cam.append(n_c.reshape(height, width, 3))

    return depths, normals_cam


def normals_to_quats(normals: np.ndarray) -> np.ndarray:
    """Compute unit quaternions (w, x, y, z) rotating local +Z onto each normal."""
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    z = n[:, 2]
    quats = np.zeros((len(n), 4), dtype=np.float32)
    same = z > 0.99999
    opp = z < -0.99999
    other = ~(same | opp)
    quats[same, 0] = 1.0
    quats[opp, 2] = 1.0  # 180 deg around Y
    if other.any():
        axis = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float32), n[other])
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-8)
        angle = np.arccos(np.clip(z[other], -1.0, 1.0))
        half = 0.5 * angle
        quats[other, 0] = np.cos(half)
        quats[other, 1:] = axis * np.sin(half)[:, None]
    return quats


@torch.no_grad()
def init_gaussians_from_mesh(
    mesh_path: Path,
    dataset: dict,
    mesh_depths: list[np.ndarray],
    n_init: int = 350_000,
    device: str = "cuda",
) -> tuple[torch.nn.ParameterDict, np.ndarray]:
    """Sample Gaussians on the collision mesh and initialize colors from training views."""
    tm = trimesh.load_mesh(mesh_path, process=False)
    pts, fids = trimesh.sample.sample_surface(tm, n_init, seed=42)
    pts = pts.astype(np.float32)
    normals = tm.face_normals[fids].astype(np.float32)

    # Also keep dense surface anchor sample (500k) for periodic floater pruning
    anchor_pts, _ = trimesh.sample.sample_surface(tm, 500_000, seed=123)
    anchor_pts = anchor_pts.astype(np.float32)

    quats = normals_to_quats(normals)
    s_tan = float(math.sqrt(max(tm.area, 1.0) / n_init) * 1.4)
    s_norm = max(0.15 * s_tan, 1e-4)
    scales_log = np.tile(np.log([s_tan, s_tan, s_norm]).astype(np.float32), (n_init, 1))

    # Project surface points into train views to initialize SH DC color accurately
    K = dataset["K"]
    W, H = dataset["width"], dataset["height"]
    pts_t = torch.as_tensor(pts, device=device)
    rgb_sum = torch.zeros((n_init, 3), dtype=torch.float32, device=device)
    wt_sum = torch.zeros((n_init, 1), dtype=torch.float32, device=device)

    # Use up to 60 evenly spaced train views for fast color initialization
    stride = max(1, len(dataset["train"]) // 60)
    for idx in range(0, len(dataset["train"]), stride):
        fr = dataset["train"][idx]
        w2c = torch.as_tensor(fr["w2c"], device=device)
        pc = pts_t @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        u = K[0, 0] * pc[:, 0] / z.clamp(min=1e-4) + K[0, 2] - 0.5
        v = K[1, 1] * pc[:, 1] / z.clamp(min=1e-4) + K[1, 2] - 0.5
        inside = (z > 0.2) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        if not inside.any():
            continue
        ui = u[inside].round().long().clamp(0, W - 1)
        vi = v[inside].round().long().clamp(0, H - 1)
        dm = torch.as_tensor(mesh_depths[idx].astype(np.float32), device=device)[vi, ui]
        vis = (dm > 0.2) & (torch.abs(dm - z[inside]) < 0.05)
        if not vis.any():
            continue
        rgb_img = torch.as_tensor(fr["rgb"], device=device, dtype=torch.float32) / 255.0
        sel = torch.nonzero(inside, as_tuple=False).squeeze(-1)[vis]
        rgb_sum[sel] += rgb_img[vi[vis], ui[vis]]
        wt_sum[sel] += 1.0

    rgb_init = torch.where(wt_sum > 0, rgb_sum / wt_sum.clamp(min=1.0), torch.full_like(rgb_sum, 0.5))
    sh0 = ((rgb_init - 0.5) / SH_C0).unsqueeze(1)  # (N, 1, 3)
    shN = torch.zeros((n_init, 15, 3), dtype=torch.float32, device=device)
    opa_logit = torch.full((n_init,), 0.0, dtype=torch.float32, device=device)  # sigmoid(0)=0.5

    splats = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pts_t.clone()),
        "scales": torch.nn.Parameter(torch.as_tensor(scales_log, device=device)),
        "quats": torch.nn.Parameter(torch.as_tensor(quats, device=device)),
        "opacities": torch.nn.Parameter(opa_logit),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shN),
    })
    return splats, anchor_pts


def depth_to_normals_cam(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Compute camera-frame surface normals [B, H, W, 3] from depth [B, H, W]."""
    B, H, W = depth.shape
    ys, xs = torch.meshgrid(
        torch.arange(H, device=depth.device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=depth.device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    x3 = (xs[None] - K[0, 2]) / K[0, 0] * depth
    y3 = (ys[None] - K[1, 2]) / K[1, 1] * depth
    pts = torch.stack([x3, y3, depth], dim=-1)  # (B, H, W, 3)
    dx = pts[:, 1:-1, 2:, :] - pts[:, 1:-1, :-2, :]
    dy = pts[:, 2:, 1:-1, :] - pts[:, :-2, 1:-1, :]
    n = torch.cross(dy, dx, dim=-1)  # right-handed pointing toward -Z (camera) when dx right, dy down
    n = F.normalize(n, dim=-1, eps=1e-6)
    # Ensure normal faces camera (z < 0 in optical coords)
    flip = n[..., 2:3] > 0
    n = torch.where(flip, -n, n)
    out = torch.zeros_like(pts)
    out[:, 1:-1, 1:-1, :] = n
    return out


def save_standard_3dgs_ply(path: Path, splats: dict[str, torch.Tensor]):
    """Export standard 3DGS binary PLY matching Inria/gsplat convention."""
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = splats["means"].detach().cpu().numpy().astype(np.float32)
    normals = np.zeros_like(xyz)
    f_dc = splats["sh0"].detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy().astype(np.float32)
    f_rest = splats["shN"].detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy().astype(np.float32)
    opac = splats["opacities"].detach().unsqueeze(-1).cpu().numpy().astype(np.float32)
    scales = splats["scales"].detach().cpu().numpy().astype(np.float32)
    quats = splats["quats"].detach().cpu().numpy().astype(np.float32)
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8)

    cols = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(f_dc.shape[1])]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    arr = np.concatenate([xyz, normals, f_dc, f_rest, opac, scales, quats], axis=1)
    el_arr = np.empty(len(xyz), dtype=[(c, "<f4") for c in cols])
    for i, c in enumerate(cols):
        el_arr[c] = arr[:, i]
    PlyData([PlyElement.describe(el_arr, "vertex")]).write(str(path))


def load_standard_3dgs_ply(path: Path, device: str = "cuda") -> dict[str, torch.Tensor]:
    """Load standard 3DGS PLY back into tensors (for reload parity check & evaluation)."""
    ply = PlyData.read(str(path))["vertex"].data
    names = ply.dtype.names
    means = np.stack([ply["x"], ply["y"], ply["z"]], axis=1).astype(np.float32)
    opac = np.asarray(ply["opacity"], dtype=np.float32)
    scales = np.stack([ply["scale_0"], ply["scale_1"], ply["scale_2"]], axis=1).astype(np.float32)
    quats = np.stack([ply["rot_0"], ply["rot_1"], ply["rot_2"], ply["rot_3"]], axis=1).astype(np.float32)
    f_dc = np.stack([ply[f"f_dc_{i}"] for i in range(3)], axis=1).astype(np.float32).reshape(-1, 3, 1).transpose(0, 2, 1)
    rest_names = sorted([n for n in names if n.startswith("f_rest_")], key=lambda x: int(x.split("_")[-1]))
    if rest_names:
        f_rest = np.column_stack([ply[n] for n in rest_names]).astype(np.float32)
        k_rest = len(rest_names) // 3
        shN = f_rest.reshape(-1, 3, k_rest).transpose(0, 2, 1)
    else:
        shN = np.zeros((len(means), 0, 3), dtype=np.float32)
    return {
        "means": torch.as_tensor(means, device=device),
        "opacities": torch.as_tensor(opac, device=device),
        "scales": torch.as_tensor(scales, device=device),
        "quats": torch.as_tensor(quats, device=device),
        "sh0": torch.as_tensor(f_dc, device=device),
        "shN": torch.as_tensor(shN, device=device),
    }


def _prune_distant_floaters(splats: torch.nn.ParameterDict, optimizers: dict, state: dict, anchor_tree: cKDTree, max_dist: float = 0.06, min_opa: float = 0.55):
    """Prune Gaussians that drifted far from the collision mesh with low/moderate opacity."""
    with torch.no_grad():
        means_np = splats["means"].detach().cpu().numpy()
        opa = torch.sigmoid(splats["opacities"].detach()).cpu().numpy()
        dist, _ = anchor_tree.query(means_np, workers=4)
        bad = (dist > max_dist) & (opa < min_opa)
        keep_mask = torch.as_tensor(~bad, device=splats["means"].device, dtype=torch.bool)
        if keep_mask.all() or keep_mask.sum() < 10_000:
            return 0
        from gsplat.strategy.ops import remove
        remove(params=splats, optimizers=optimizers, state=state, mask=~keep_mask)
        return int(bad.sum())


def export_isaac_usd(scene: str, ply_path: Path, out_dir: Path) -> Path | None:
    """Shift scanner-frame 3DGS PLY to floor z=0 and convert to native Omniverse splats.usdc."""
    gt_info = GT_ROOT / scene / "gt_scene.json"
    if not gt_info.exists():
        return None
    z0 = float(json.loads(gt_info.read_text())["floor_level_z_in_source"])
    ply = PlyData.read(str(ply_path))
    data = ply["vertex"].data.copy()
    data["z"] = data["z"] - z0
    shifted_ply = out_dir / "splats_floor_aligned.ply"
    PlyData([PlyElement.describe(data, "vertex")]).write(str(shifted_ply))
    usdc_out = out_dir / "splats.usdc"
    subprocess.run(
        [str(ISAAC_PY), str(USD_CONVERTER), str(shifted_ply), str(usdc_out)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    shifted_ply.unlink()  # avoid storing duplicate ~100MB ply
    return usdc_out


def train_mesh_anchored_3dgs(
    scene: str,
    variant: str,
    mesh_path: Path | None = None,
    steps: int = 18_000,
    n_init: int = 350_000,
    max_splats: int = 1_100_000,
    lambda_depth: float = 0.15,
    lambda_normal: float = 0.03,
    lambda_flat: float = 0.05,
    lambda_sh: float = 0.01,
    lambda_scale_max: float = 0.05,
    lambda_anchor: float = 2.0,
    anchor_deadzone: float = 0.015,
    anchor_prune: bool = True,
) -> Path:
    t0 = time.time()
    device = "cuda"
    out_dir = OUT_ROOT / scene / variant
    mesh_path = mesh_path or (out_dir / "mesh.ply")
    assert mesh_path.exists(), f"Missing mesh: {mesh_path}"

    dataset = load_pinhole_views(scene, target_w=960, target_h=720)
    K_np = dataset["K"]
    W, H = dataset["width"], dataset["height"]
    K_t = torch.as_tensor(K_np, device=device)

    t_rc = time.time()
    mesh_depths, mesh_normals = precompute_mesh_targets(mesh_path, K_np, W, H, dataset["train"])
    print(f"[{scene}/{variant}] Raycasted {len(mesh_depths)} train views in {time.time() - t_rc:.1f}s", flush=True)

    splats, anchor_pts = init_gaussians_from_mesh(mesh_path, dataset, mesh_depths, n_init=n_init, device=device)
    anchor_tree = cKDTree(anchor_pts)
    anchor_pts_t = torch.as_tensor(anchor_pts, device=device, dtype=torch.float32)
    scene_scale = max(float(np.linalg.norm(anchor_pts.max(0) - anchor_pts.min(0))) * 0.5, 1.0)

    lrs = {
        "means": 1.2e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    optimizers = {
        k: torch.optim.Adam([{"params": v, "lr": lrs[k], "name": k}], eps=1e-15)
        for k, v in splats.items()
    }
    sched_means = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=0.01 ** (1.0 / max(steps, 1))
    )

    refine_stop = min(int(steps * 0.64), 11_500)
    strategy = DefaultStrategy(
        prune_opa=0.01,
        grow_grad2d=0.0008,
        grow_scale3d=0.012,
        prune_scale3d=0.15,
        refine_start_iter=500,
        refine_stop_iter=refine_stop,
        reset_every=3000,
        refine_every=100,
        absgrad=True,
    )
    strategy.check_sanity(splats, optimizers)
    strat_state = strategy.initialize_state(scene_scale=scene_scale)

    # Pre-move train tensors & zero-mean multiplicative log-gain exposure layer (train-only)
    n_train = len(dataset["train"])
    train_viewmats = torch.stack([torch.as_tensor(fr["w2c"], device=device) for fr in dataset["train"]], dim=0)
    train_rgbs = [torch.as_tensor(fr["rgb"], dtype=torch.float32, device=device) / 255.0 for fr in dataset["train"]]
    log_g = torch.nn.Parameter(torch.zeros((n_train, 3), dtype=torch.float32, device=device))
    opt_exp = torch.optim.Adam([log_g], lr=5e-4, eps=1e-15)

    rng = np.random.default_rng(42)
    order = rng.permutation(n_train)
    cursor = 0
    total_floater_pruned = 0
    target_anchor = None

    for step in range(steps):
        if cursor >= n_train:
            order = rng.permutation(n_train)
            cursor = 0
        idx = int(order[cursor])
        cursor += 1

        rgb_gt = train_rgbs[idx]  # (H, W, 3)
        d_mesh = torch.as_tensor(mesh_depths[idx].astype(np.float32), device=device)
        n_mesh = torch.as_tensor(mesh_normals[idx].astype(np.float32), device=device)
        viewmat = train_viewmats[idx : idx + 1]

        sh_deg = min(step // 1000, 3)
        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        scales = torch.exp(splats["scales"])
        opac = torch.sigmoid(splats["opacities"])

        renders, alphas, info = rasterization(
            means=splats["means"],
            quats=splats["quats"],
            scales=scales,
            opacities=opac,
            colors=colors,
            viewmats=viewmat,
            Ks=K_t[None],
            width=W,
            height=H,
            sh_degree=sh_deg,
            near_plane=0.05,
            far_plane=50.0,
            packed=True,
            absgrad=True,
            render_mode="RGB+ED",
        )
        rgb_raw = renders[0, ..., :3]
        d_pred = renders[0, ..., 3]
        alpha = alphas[0, ..., 0]

        strategy.step_pre_backward(splats, optimizers, strat_state, step, info)

        if step >= 1000:
            g_eff = torch.exp((log_g[idx] - log_g.mean(dim=0)).clamp(-0.20, 0.20))
            rgb_adj = rgb_raw * g_eff
        else:
            rgb_adj = rgb_raw
        rgb_pred = rgb_adj.clamp(0.0, 1.0)

        l1 = F.l1_loss(rgb_adj, rgb_gt)
        ssim_v = ssim_loss_fn(rgb_pred.permute(2, 0, 1)[None], rgb_gt.permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_v)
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
                cos_n = (n_pred[valid_n] * n_mesh[valid_n]).sum(dim=-1).clamp(-1.0, 1.0)
                loss = loss + lambda_normal * (1.0 - cos_n).mean()

        if lambda_flat > 0:
            loss = loss + lambda_flat * scales.min(dim=-1).values.mean()
        if lambda_scale_max > 0:
            loss = loss + lambda_scale_max * F.relu(scales.max(dim=-1).values - 0.08).mean()
        if lambda_sh > 0 and sh_deg > 0:
            loss = loss + lambda_sh * splats["shN"].square().mean()
        if lambda_anchor > 0:
            n_cur = splats["means"].shape[0]
            if target_anchor is None or target_anchor.shape[0] != n_cur or step % 500 == 0:
                with torch.no_grad():
                    _, nn_idx = anchor_tree.query(splats["means"].detach().cpu().numpy(), workers=4)
                    target_anchor = anchor_pts_t[torch.as_tensor(nn_idx, device=device, dtype=torch.long)]
            anchor_dist = torch.linalg.norm(splats["means"] - target_anchor, dim=-1)
            # Clamp penalty above 12 cm so truly unmeshed background/sky regions are not dragged onto foreground walls.
            excess = F.relu(anchor_dist - anchor_deadzone).clamp(max=0.12)
            loss = loss + lambda_anchor * excess.square().mean()

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step >= 1000:
            opt_exp.step()
        opt_exp.zero_grad(set_to_none=True)
        sched_means.step()

        # Cap splats below max_splats by dynamically throttling growth
        strategy.grow_grad2d = 1e9 if len(splats["means"]) >= max_splats else 0.0008
        strategy.step_post_backward(splats, optimizers, strat_state, step, info, packed=True)
        if anchor_prune and step in (1500, 2800, 4500, 5800, 7500, 8800, 11200):
            total_floater_pruned += _prune_distant_floaters(splats, optimizers, strat_state, anchor_tree)

        if (step + 1) % 3000 == 0 or step == steps - 1:
            print(
                f"  step {step+1:5d}/{steps} | loss={loss.item():.4f} | splats={len(splats['means']):,}",
                flush=True,
            )

    train_s = time.time() - t0
    ply_path = out_dir / "splats.ply"
    save_standard_3dgs_ply(ply_path, splats)

    # Verify PLY reload parity on first min(3, len(test)) views
    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    reloaded = load_standard_3dgs_ply(ply_path, device=device)
    parity_diffs = []
    with torch.inference_mode():
        for fr in dataset["test"][: min(3, len(dataset["test"]))]:
            gt_rgb = (torch.as_tensor(fr["rgb"], dtype=torch.float32, device=device) / 255.0).permute(2, 0, 1)[None]
            vm = torch.as_tensor(fr["w2c"], device=device)[None]
            r_mem, _, _ = rasterization(
                splats["means"], splats["quats"], torch.exp(splats["scales"]), torch.sigmoid(splats["opacities"]),
                torch.cat([splats["sh0"], splats["shN"]], dim=1), vm, K_t[None], W, H, sh_degree=3, packed=False, render_mode="RGB"
            )
            r_ply, _, _ = rasterization(
                reloaded["means"], reloaded["quats"], torch.exp(reloaded["scales"]), torch.sigmoid(reloaded["opacities"]),
                torch.cat([reloaded["sh0"], reloaded["shN"]], dim=1), vm, K_t[None], W, H, sh_degree=3, packed=False, render_mode="RGB"
            )
            p_mem = float(psnr_fn(r_mem[0].clamp(0, 1).permute(2, 0, 1)[None], gt_rgb).item())
            p_ply = float(psnr_fn(r_ply[0].clamp(0, 1).permute(2, 0, 1)[None], gt_rgb).item())
            parity_diffs.append(abs(p_mem - p_ply))

    max_parity = max(parity_diffs) if parity_diffs else 0.0
    usd_path = export_isaac_usd(scene, ply_path, out_dir)
    stats = {
        "scene": scene,
        "variant": variant,
        "steps": steps,
        "num_splats": int(len(splats["means"])),
        "floaters_pruned": total_floater_pruned,
        "train_seconds": train_s,
        "ply_reload_max_psnr_diff_db": max_parity,
        "ply_path": str(ply_path),
        "usd_path": str(usd_path) if usd_path else None,
    }
    (out_dir / "splats_train_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[{scene}/{variant}] DONE in {train_s:.1f}s | splats={stats['num_splats']:,} | reload_diff={max_parity:.5f} dB", flush=True)
    return ply_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--mesh", type=Path)
    p.add_argument("--steps", type=int, default=18_000)
    p.add_argument("--n_init", type=int, default=350_000)
    p.add_argument("--max_splats", type=int, default=1_100_000)
    p.add_argument("--lambda_depth", type=float, default=0.15)
    p.add_argument("--lambda_normal", type=float, default=0.03)
    p.add_argument("--lambda_flat", type=float, default=0.05)
    p.add_argument("--lambda_sh", type=float, default=0.01)
    p.add_argument("--lambda_scale_max", type=float, default=0.05)
    p.add_argument("--lambda_anchor", type=float, default=2.0)
    p.add_argument("--anchor_deadzone", type=float, default=0.015)
    p.add_argument("--no_anchor_prune", action="store_true")
    args = p.parse_args()
    train_mesh_anchored_3dgs(
        scene=args.scene,
        variant=args.variant,
        mesh_path=args.mesh,
        steps=args.steps,
        n_init=args.n_init,
        max_splats=args.max_splats,
        lambda_depth=args.lambda_depth,
        lambda_normal=args.lambda_normal,
        lambda_flat=args.lambda_flat,
        lambda_sh=args.lambda_sh,
        lambda_scale_max=args.lambda_scale_max,
        lambda_anchor=args.lambda_anchor,
        anchor_deadzone=args.anchor_deadzone,
        anchor_prune=not args.no_anchor_prune,
    )


if __name__ == "__main__":
    main()
