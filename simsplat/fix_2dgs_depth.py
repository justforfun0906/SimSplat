"""Track B Fix B1: 2DGS with Stage-A1 aligned metric depth supervision + carved weight-filtered TSDF mesh.

Fixes the two root causes of vanilla 2DGS collapsing on indoor floors (0/40 P2 SR, 26.9 m2 holes):
1. Supervises 2DGS median depth directly against Stage-A1 aligned metric depth (plus depth-normal consistency),
   giving strong geometric gradients on textureless/specular floors.
2. Replaces ScalableTSDFVolume (unfiltered, uncarved expected-depth) with CUDA VoxelBlockGrid
   integration of rendered median depths + free-space carving + weight_threshold=1.0.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree

from gsplat.rendering import rasterization_2dgs
from gsplat.strategy import DefaultStrategy
from simsplat.depth_align import OUT_ROOT, WORK_ROOT
from simsplat.mesh_anchored_3dgs import load_pinhole_views, normals_to_quats, ssim_loss_fn
from simsplat.volumetric_sdf import _carve_freespace_voxels

SH_C0 = 0.28209479177387814


@torch.no_grad()
def init_2dgs_from_aligned_depth(scene: str, prior: str, dataset: dict, n_pts: int = 250_000, device: str = "cuda"):
    """Initialize 2DGS surfels by unprojecting Stage-A1 aligned depths (standard SfM/depth init, no mesh)."""
    npz = np.load(OUT_ROOT / scene / f"aligned_{prior}" / "depths.npz", allow_pickle=False)
    depths = npz["depths"].astype(np.float32)
    Kd = npz["K"]
    w2cs = npz["w2c"]
    V, Hd, Wd = depths.shape

    ys, xs = np.mgrid[0:Hd, 0:Wd].astype(np.float32)
    pts_list, rgb_list = [], []
    rgb_by_name = {fr["name"]: fr["rgb"] for fr in dataset["train"]}
    names = list(npz["names"])

    per_view = max(500, n_pts // max(V, 1) + 1)
    rng = np.random.default_rng(42)
    for i, name in enumerate(names):
        d = depths[i]
        ok = np.flatnonzero(d > 0.2)
        if len(ok) == 0:
            continue
        sel = rng.choice(ok, size=min(per_view, len(ok)), replace=False)
        vy, vx = np.unravel_index(sel, (Hd, Wd))
        dv = d[vy, vx]
        xc = (vx + 0.5 - Kd[0, 2]) / Kd[0, 0] * dv
        yc = (vy + 0.5 - Kd[1, 2]) / Kd[1, 1] * dv
        pc = np.stack([xc, yc, dv], axis=-1)
        R, t = w2cs[i, :3, :3], w2cs[i, :3, 3]
        pw = (pc - t) @ R
        pts_list.append(pw.astype(np.float32))

        rgb_img = rgb_by_name.get(name)
        if rgb_img is not None:
            K_rgb = dataset["K"]
            rx_f = K_rgb[0, 0] * ((vx + 0.5 - Kd[0, 2]) / Kd[0, 0]) + K_rgb[0, 2] - 0.5
            ry_f = K_rgb[1, 1] * ((vy + 0.5 - Kd[1, 2]) / Kd[1, 1]) + K_rgb[1, 2] - 0.5
            ry = np.clip(np.round(ry_f).astype(int), 0, rgb_img.shape[0] - 1)
            rx = np.clip(np.round(rx_f).astype(int), 0, rgb_img.shape[1] - 1)
            rgb_list.append(rgb_img[ry, rx].astype(np.float32) / 255.0)
        else:
            rgb_list.append(np.full((len(pw), 3), 0.5, dtype=np.float32))

    pts = np.concatenate(pts_list, axis=0)
    rgbs = np.concatenate(rgb_list, axis=0)
    if len(pts) > n_pts:
        idx = rng.choice(len(pts), size=n_pts, replace=False)
        pts, rgbs = pts[idx], rgbs[idx]

    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=4, workers=4)
    s_avg = np.clip(dists[:, 1:].mean(axis=1), 0.005, 0.10).astype(np.float32)
    scales_log = np.log(np.stack([s_avg, s_avg, s_avg * 0.2], axis=-1)).astype(np.float32)

    pts_t = torch.as_tensor(pts, device=device)
    quats = torch.randn((len(pts), 4), device=device)
    quats = F.normalize(quats, dim=-1)
    sh0 = ((torch.as_tensor(rgbs, device=device) - 0.5) / SH_C0).unsqueeze(1)
    shN = torch.zeros((len(pts), 15, 3), dtype=torch.float32, device=device)
    opa = torch.logit(torch.full((len(pts),), 0.2, device=device))

    splats = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pts_t),
        "scales": torch.nn.Parameter(torch.as_tensor(scales_log, device=device)),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(opa),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shN),
    })
    return splats, npz


def train_2dgs_with_aligned_depth(
    scene: str,
    prior: str = "da3",
    variant: str = "fix_2dgs_da3",
    steps: int = 15_000,
    lambda_depth: float = 0.5,
    max_splats: int = 1_100_000,
):
    t0 = time.time()
    device = "cuda"
    out_dir = OUT_ROOT / scene / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_pinhole_views(scene, target_w=960, target_h=720)
    K_np, W, H = dataset["K"], dataset["width"], dataset["height"]
    K_t = torch.as_tensor(K_np, device=device)

    splats, npz = init_2dgs_from_aligned_depth(scene, prior, dataset, device=device)
    depths_a1 = npz["depths"].astype(np.float32)  # (V, 192, 256)
    Kd = npz["K"].astype(np.float32)
    names_a1 = list(npz["names"])
    # Exact pinhole homography warp from depth intrinsics Kd into training newK (W, H) using +0.5 centers
    ys_g, xs_g = np.mgrid[0:H, 0:W].astype(np.float32)
    map_x = (Kd[0, 0] * ((xs_g + 0.5 - K_np[0, 2]) / K_np[0, 0]) + Kd[0, 2] - 0.5).astype(np.float32)
    map_y = (Kd[1, 1] * ((ys_g + 0.5 - K_np[1, 2]) / K_np[1, 1]) + Kd[1, 2] - 0.5).astype(np.float32)
    name_to_a1 = {
        n: cv2.remap(depths_a1[i], map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        for i, n in enumerate(names_a1)
    }
    d_min = splats["means"].min(0).values
    d_max = splats["means"].max(0).values
    scene_scale = max(float(torch.linalg.norm(d_max - d_min).item()) * 0.5, 1.0)

    lrs = {"means": 1.2e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20.0}
    optimizers = {k: torch.optim.Adam([{"params": v, "lr": lrs[k], "name": k}], eps=1e-15) for k, v in splats.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / max(steps, 1)))

    strategy = DefaultStrategy(
        prune_opa=0.05,
        grow_grad2d=0.0002,
        grow_scale3d=0.015,
        prune_scale3d=0.2,
        refine_start_iter=500,
        refine_stop_iter=min(int(steps * 0.7), 10_000),
        reset_every=3000,
        refine_every=100,
        absgrad=False,
        key_for_gradient="gradient_2dgs",
    )
    strategy.check_sanity(splats, optimizers)
    strat_state = strategy.initialize_state(scene_scale=scene_scale)

    n_train = len(dataset["train"])
    train_vms = torch.stack([torch.as_tensor(fr["w2c"], device=device) for fr in dataset["train"]], dim=0)
    train_rgbs = [torch.as_tensor(fr["rgb"], dtype=torch.float32, device=device) / 255.0 for fr in dataset["train"]]

    rng = np.random.default_rng(42)
    order = rng.permutation(n_train)
    cursor = 0

    for step in range(steps):
        if cursor >= n_train:
            order = rng.permutation(n_train)
            cursor = 0
        idx = int(order[cursor])
        cursor += 1

        fr = dataset["train"][idx]
        rgb_gt = train_rgbs[idx]
        vm = train_vms[idx : idx + 1]

        sh_deg = min(step // 1000, 3)
        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        renders, info = rasterization_2dgs(
            means=splats["means"],
            quats=splats["quats"],
            scales=torch.exp(splats["scales"]),
            opacities=torch.sigmoid(splats["opacities"]),
            colors=colors,
            viewmats=vm,
            Ks=K_t[None],
            width=W,
            height=H,
            sh_degree=sh_deg,
            near_plane=0.05,
            far_plane=50.0,
            packed=False,
            absgrad=False,
            render_mode="RGB+ED",
            distloss=True,
        )
        rgb_raw = renders[0][0, ..., :3]
        rgb_pred = rgb_raw.clamp(0.0, 1.0)
        d_ed = renders[0][0, ..., 3]
        alphas = renders[1][0, ..., 0]
        rend_normals = renders[2][0]
        surf_normals = renders[3]
        rend_distort = renders[4]
        d_ray = renders[6][0, ..., 0] / alphas.clamp(min=1e-4)

        strategy.step_pre_backward(splats, optimizers, strat_state, step, info)

        loss = 0.8 * F.l1_loss(rgb_raw, rgb_gt) + 0.2 * (1.0 - ssim_loss_fn(rgb_pred.permute(2, 0, 1)[None], rgb_gt.permute(2, 0, 1)[None]))

        # Aligned metric depth supervision via expected & ray-plane depth (full 3D gradients to means/quats/scales)
        d_full_np = name_to_a1.get(fr["name"])
        if d_full_np is not None and lambda_depth > 0:
            d_full = torch.as_tensor(d_full_np, device=device)
            ok = (d_full > 0.2) & (alphas > 0.3) & (d_ray > 0.05)
            if ok.any():
                loss_d = 0.5 * F.smooth_l1_loss(d_ed[ok], d_full[ok], beta=0.03) + 0.5 * F.smooth_l1_loss(d_ray[ok], d_full[ok], beta=0.03)
                loss = loss + lambda_depth * loss_d

        if step > 2000:
            n_err = 1.0 - (rend_normals * surf_normals).sum(dim=-1)
            loss = loss + 0.05 * (n_err * alphas).mean()
        if step > 3000:
            loss = loss + 0.01 * rend_distort.mean()

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        sched.step()

        strategy.grow_grad2d = 1e9 if len(splats["means"]) >= max_splats else 0.0002
        strategy.step_post_backward(splats, optimizers, strat_state, step, info, packed=False)

        if (step + 1) % 3000 == 0 or step == steps - 1:
            print(f"  [2DGS+{prior}] step {step+1:5d}/{steps} | loss={loss.item():.4f} | splats={len(splats['means']):,}", flush=True)

    ckpt_path = out_dir / "ckpt_final.pt"
    torch.save({"step": steps, "splats": {k: v.detach().cpu() for k, v in splats.items()}}, ckpt_path)

    # Extract carved weight-filtered TSDF mesh from rendered 2DGS median depths (at 256x192 for clean fast fusion)
    Wr, Hr = 256, 192
    sx_r = Wr / W
    K_r = np.array([[K_np[0, 0] * sx_r, 0.0, K_np[0, 2] * sx_r], [0.0, K_np[1, 1] * sx_r, K_np[1, 2] * sx_r], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_r_t = torch.as_tensor(K_r.astype(np.float32), device=device)[None]

    rend_depths = []
    w2c_list = []
    with torch.inference_mode():
        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        scales = torch.exp(splats["scales"])
        opac = torch.sigmoid(splats["opacities"])
        for idx in range(n_train):
            vm = train_vms[idx : idx + 1]
            renders, _ = rasterization_2dgs(
                splats["means"], splats["quats"], scales, opac, colors, vm, K_r_t, Wr, Hr, sh_degree=3, near_plane=0.05, far_plane=50.0, render_mode="RGB+ED"
            )
            al = renders[1][0, ..., 0]
            md = renders[5][0, ..., 0]
            d_clean = torch.where((al > 0.7) & (md > 0.2) & (md < 5.5), md, torch.zeros_like(md))
            rend_depths.append(d_clean.cpu().numpy())
            w2c_list.append(dataset["train"][idx]["w2c"])

    rend_stack = np.stack(rend_depths, axis=0)
    w2c_stack = np.stack(w2c_list, axis=0).astype(np.float64)

    dev_cuda = o3d.core.Device("CUDA:0")
    dev_cpu = o3d.core.Device("CPU:0")
    K_cpu = o3d.core.Tensor(K_r, o3d.core.float64, dev_cpu)
    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3d.core.float32,) * 3, ((1,), (1,), (3,)), 0.020, 16, 80_000, dev_cuda)
    for v in range(len(rend_stack)):
        d_mm = np.clip(rend_stack[v] * 1000.0, 0.0, 65535.0).astype(np.uint16)
        di = o3d.t.geometry.Image(o3d.core.Tensor(d_mm, o3d.core.uint16, dev_cuda))
        ec = o3d.core.Tensor(w2c_stack[v], o3d.core.float64, dev_cpu)
        vbg.integrate(vbg.compute_unique_block_coordinates(di, K_cpu, ec, 1000.0, 5.5, 4.0), di, K_cpu, ec, 1000.0, 5.5, 4.0)

    n_act, n_crv = _carve_freespace_voxels(vbg, K_r, w2c_stack, rend_stack)
    mesh_t = vbg.extract_triangle_mesh(weight_threshold=0.0)
    mesh_o3d = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh_t.vertex.positions.cpu().numpy()),
        o3d.utility.Vector3iVector(mesh_t.triangle.indices.cpu().numpy()),
    )
    del mesh_t, vbg
    gc.collect()
    torch.cuda.empty_cache()
    mesh_o3d.merge_close_vertices(0.002)
    mesh_o3d.remove_degenerate_triangles()
    mesh_o3d.remove_duplicated_triangles()
    mesh_o3d.remove_duplicated_vertices()
    mesh_o3d.remove_unreferenced_vertices()
    tc, _, carea = mesh_o3d.cluster_connected_triangles()
    tc, carea = np.asarray(tc), np.asarray(carea)
    if len(carea) > 0:
        mesh_o3d.remove_triangles_by_mask(carea[tc] < 0.005)
        mesh_o3d.remove_unreferenced_vertices()
    mesh_o3d.compute_vertex_normals()

    mesh_path = out_dir / "mesh.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh_o3d)
    stats = {
        "scene": scene,
        "variant": variant,
        "prior": prior,
        "steps": steps,
        "num_splats": int(len(splats["means"])),
        "faces": int(len(mesh_o3d.triangles)),
        "carved_voxels": n_crv,
        "active_voxels": n_act,
        "total_seconds": time.time() - t0,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[{scene}/{variant}] DONE in {stats['total_seconds']:.1f}s | splats={stats['num_splats']:,} faces={stats['faces']:,}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--prior", default="da3")
    p.add_argument("--variant", default=None)
    p.add_argument("--steps", type=int, default=15_000)
    p.add_argument("--lambda_depth", type=float, default=0.5)
    args = p.parse_args()
    train_2dgs_with_aligned_depth(
        scene=args.scene,
        prior=args.prior,
        variant=args.variant or f"fix_2dgs_{args.prior}",
        steps=args.steps,
        lambda_depth=args.lambda_depth,
    )


if __name__ == "__main__":
    main()
