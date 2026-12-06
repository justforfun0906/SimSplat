"""Stage A2: Free-space-carved, weight-filtered volumetric SDF collision mesh extraction.

Builds a CUDA VoxelBlockGrid TSDF from Stage-A1 aligned & consistency-filtered depth maps,
explicitly carves stale/floating near-surface voxels contradicted by multi-view empty rays
before Marching Cubes, and extracts a clean, scanner-frame collision mesh.

Usage:
  python -m simsplat.volumetric_sdf \
    --scene 5f99900f09 --prior da3 --variant simsplat_da3
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh

from simsplat.depth_align import OUT_ROOT, load_train_depth_stack


@torch.inference_mode()
def _carve_freespace_voxels(
    vbg: o3d.t.geometry.VoxelBlockGrid,
    K_np: np.ndarray,
    w2c_np: np.ndarray,
    depths_np: np.ndarray,
    min_free: int = 3,
    free_ratio: float = 1.5,
    bias: float = 0.04,
    chunk: int = 300_000,
) -> tuple[int, int]:
    """Carve near-surface TSDF voxels contradicted by closer-range free-space rays (1/z^2 weighted)."""
    device = torch.device("cuda")
    V, H, W = depths_np.shape
    K = torch.as_tensor(K_np, dtype=torch.float32, device=device)
    w2c = torch.as_tensor(w2c_np, dtype=torch.float32, device=device)
    depths = torch.as_tensor(depths_np.astype(np.float32), dtype=torch.float32, device=device)

    valid_all = depths > 0.2
    valid_pad = torch.nn.functional.pad(valid_all.float().unsqueeze(1), (1, 1, 1, 1), value=0.0)
    all_3x3_valid = torch.nn.functional.max_pool2d(-valid_pad, 3, stride=1).squeeze(1) < -0.5
    d_for_min = torch.where(valid_all, depths, torch.full_like(depths, 1e6))
    min_3x3 = -torch.nn.functional.max_pool2d(-d_for_min.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)

    vc, fl = vbg.voxel_coordinates_and_flattened_indices()
    tsdf_t = torch.utils.dlpack.from_dlpack(vbg.attribute("tsdf").to_dlpack()).view(-1)
    wt_t = torch.utils.dlpack.from_dlpack(vbg.attribute("weight").to_dlpack()).view(-1)
    vc_t = torch.utils.dlpack.from_dlpack(vc.to_dlpack())
    fl_t = torch.utils.dlpack.from_dlpack(fl.to_dlpack()).view(-1)

    active_mask = (wt_t[fl_t] > 0.0) & (tsdf_t[fl_t].abs() < 0.85)
    active_ids = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
    n_active = int(active_ids.numel())
    n_carved = 0

    if n_active > 0:
        pts_all = vc_t[active_ids]  # (N_act, 3) already in metric world coordinates
        carve_flags = torch.zeros(n_active, dtype=torch.bool, device=device)

        for start in range(0, n_active, chunk):
            pts = pts_all[start : start + chunk]
            m = pts.shape[0]
            n_free = torch.zeros(m, dtype=torch.int16, device=device)
            w_free = torch.zeros(m, dtype=torch.float32, device=device)
            w_hit = torch.zeros(m, dtype=torch.float32, device=device)

            for v in range(V):
                pc = pts @ w2c[v, :3, :3].T + w2c[v, :3, 3]
                z = pc[:, 2]
                u = K[0, 0] * pc[:, 0] / z.clamp(min=1e-4) + K[0, 2] - 0.5
                vv = K[1, 1] * pc[:, 1] / z.clamp(min=1e-4) + K[1, 2] - 0.5
                inside = (z > 0.20) & (u >= 1.0) & (u < W - 2.0) & (vv >= 1.0) & (vv < H - 2.0)
                ui = u.round().long().clamp(1, W - 2)
                vi = vv.round().long().clamp(1, H - 2)

                d_val = depths[v, vi, ui]
                d_ok = valid_all[v, vi, ui]
                tol_hit = torch.maximum(torch.full_like(z, 0.05), 0.03 * z)
                is_hit = inside & d_ok & (torch.abs(d_val - z) <= tol_hit)

                d_min3 = min_3x3[v, vi, ui]
                ok3 = all_3x3_valid[v, vi, ui]
                tol_free = torch.maximum(torch.full_like(z, 0.06), 0.03 * z)
                is_free = inside & ok3 & (d_min3 > z + tol_free)

                wz = 1.0 / z.clamp(min=0.5).square()
                w_hit += torch.where(is_hit, wz, torch.zeros_like(z))
                w_free += torch.where(is_free, wz, torch.zeros_like(z))
                n_free += is_free.short()

            carve_chunk = (n_free >= min_free) & (w_free >= free_ratio * (w_hit + bias))
            carve_flags[start : start + chunk] = carve_chunk

        carved_active = active_ids[carve_flags]
        n_carved = int(carved_active.numel())
        if n_carved > 0:
            fl_carve = fl_t[carved_active]
            tsdf_t[fl_carve] = 1.0
            wt_t[fl_carve] = 0.0

    # Release every DLPack view before returning control to Open3D
    del tsdf_t, wt_t, vc_t, fl_t, vc, fl, active_mask, active_ids
    gc.collect()
    return n_active, n_carved


def build_sdf_mesh(
    scene: str,
    prior: str,
    variant: str | None = None,
    voxel_size: float = 0.020,
    trunc_mul: float = 4.0,
    weight_threshold: float = 0.0,
    depth_max: float | None = None,
    carve: bool = True,
    use_aligned: bool = True,
    smooth_iters: int = 0,
    block_count: int = 80_000,
) -> Path:
    t0 = time.time()
    variant = variant or f"simsplat_{prior}"
    if depth_max is None:
        depth_max = 5.5 if prior == "da3" else 5.0

    if use_aligned:
        npz = np.load(OUT_ROOT / scene / f"aligned_{prior}" / "depths.npz", allow_pickle=False)
        depths = npz["depths"].astype(np.float32)
        K = npz["K"].astype(np.float64)
        w2c = npz["w2c"].astype(np.float64)
    else:
        stack = load_train_depth_stack(scene, prior)
        depths = stack["raw_depths"].astype(np.float32)
        K = stack["K"].astype(np.float64)
        w2c = stack["w2c"].astype(np.float64)

    dev_cuda = o3d.core.Device("CUDA:0")
    dev_cpu = o3d.core.Device("CPU:0")
    K_cpu = o3d.core.Tensor(K, o3d.core.float64, dev_cpu)

    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,), (3,)),
        voxel_size=voxel_size,
        block_resolution=16,
        block_count=block_count,
        device=dev_cuda,
    )

    V = len(depths)
    for v in range(V):
        d_mm = np.clip(depths[v] * 1000.0, 0.0, 65535.0).astype(np.uint16)
        d_img = o3d.t.geometry.Image(o3d.core.Tensor(d_mm, o3d.core.uint16, dev_cuda))
        ext_cpu = o3d.core.Tensor(w2c[v], o3d.core.float64, dev_cpu)
        coords = vbg.compute_unique_block_coordinates(d_img, K_cpu, ext_cpu, 1000.0, depth_max, trunc_mul)
        vbg.integrate(coords, d_img, K_cpu, ext_cpu, 1000.0, depth_max, trunc_mul)

    t_int = time.time() - t0
    n_active, n_carved = 0, 0
    if carve:
        n_active, n_carved = _carve_freespace_voxels(vbg, K, w2c, depths)
    t_carve = time.time() - t0 - t_int

    mesh_t = vbg.extract_triangle_mesh(weight_threshold=weight_threshold)
    verts = mesh_t.vertex.positions.cpu().numpy().astype(np.float64)
    tris = mesh_t.triangle.indices.cpu().numpy().astype(np.int32)

    del mesh_t, vbg
    gc.collect()
    torch.cuda.empty_cache()

    mesh_o3d = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts),
        o3d.utility.Vector3iVector(tris),
    )
    mesh_o3d.merge_close_vertices(0.002)
    mesh_o3d.remove_degenerate_triangles()
    mesh_o3d.remove_duplicated_triangles()
    mesh_o3d.remove_duplicated_vertices()
    mesh_o3d.remove_unreferenced_vertices()
    # Remove isolated single-voxel Marching Cubes dust specks (< 0.005 m^2)
    tri_clusters, _, cluster_area = mesh_o3d.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_area = np.asarray(cluster_area)
    if len(cluster_area) > 0:
        mesh_o3d.remove_triangles_by_mask(cluster_area[tri_clusters] < 0.005)
        mesh_o3d.remove_unreferenced_vertices()
    if smooth_iters > 0:
        mesh_o3d = mesh_o3d.filter_smooth_taubin(number_of_iterations=smooth_iters)
    mesh_o3d.compute_vertex_normals()

    out_dir = OUT_ROOT / scene / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = out_dir / "mesh.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), mesh_o3d)

    # Check mesh components via trimesh for diagnostics
    tm = trimesh.Trimesh(np.asarray(mesh_o3d.vertices), np.asarray(mesh_o3d.triangles), process=False)
    stats = {
        "scene": scene,
        "prior": prior,
        "variant": variant,
        "voxel_size": voxel_size,
        "trunc_mul": trunc_mul,
        "weight_threshold": weight_threshold,
        "depth_max": depth_max,
        "carve": carve,
        "use_aligned": use_aligned,
        "smooth_iters": smooth_iters,
        "views": V,
        "active_near_voxels": n_active,
        "carved_voxels": n_carved,
        "carved_pct": 100.0 * n_carved / max(n_active, 1),
        "vertices": int(len(tm.vertices)),
        "faces": int(len(tm.faces)),
        "surface_area_m2": float(tm.area),
        "integrate_s": t_int,
        "carve_s": t_carve,
        "total_s": time.time() - t0,
    }
    (out_dir / "mesh_stats.json").write_text(json.dumps(stats, indent=2))
    print(
        f"[{scene}/{variant}] {stats['faces']:,} faces | carved {n_carved:,}/{n_active:,} ({stats['carved_pct']:.1f}%) | {stats['total_s']:.1f}s -> {mesh_path}",
        flush=True,
    )
    return mesh_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--prior", required=True, choices=["da3", "promptda", "lidar"])
    p.add_argument("--variant", default=None)
    p.add_argument("--voxel_size", type=float, default=0.020)
    p.add_argument("--trunc_mul", type=float, default=4.0)
    p.add_argument("--weight_threshold", type=float, default=0.0)
    p.add_argument("--depth_max", type=float, default=None)
    p.add_argument("--no_carve", action="store_true")
    p.add_argument("--no_align", action="store_true")
    p.add_argument("--smooth_iters", type=int, default=0)
    args = p.parse_args()
    build_sdf_mesh(
        scene=args.scene,
        prior=args.prior,
        variant=args.variant,
        voxel_size=args.voxel_size,
        trunc_mul=args.trunc_mul,
        weight_threshold=args.weight_threshold,
        depth_max=args.depth_max,
        carve=not args.no_carve,
        use_aligned=not args.no_align,
        smooth_iters=args.smooth_iters,
    )


if __name__ == "__main__":
    main()
