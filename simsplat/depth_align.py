"""Stage A1: Edge-clean, self-supervised multi-view depth alignment & consistency filtering.

Eliminates three upstream defects before TSDF/3DGS fusion without using any GT:
1. Nearest-neighbor undistortion (for LiDAR) + depth-discontinuity edge masking (eliminates flying pixels).
2. Covisibility-graph Huber IRLS alignment of per-view scales (eliminates DA3 cross-chunk jumps & LiDAR frame jitter).
3. Multi-view free-space consistency filtering (removes per-frame depth noise/outliers contradicted by other views).

Usage:
  python -m simsplat.depth_align \
    --scene 5f99900f09 --prior da3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from simsplat.paths import OUT_ROOT, WORK_ROOT, WORKSPACE_ROOT as ROOT


def load_train_depth_stack(
    scene: str,
    prior: str,
    lap_thresh: float = 0.04,
    cliff_thresh: float = 0.18,
    d_min: float = 0.20,
    d_max: float | None = None,
) -> dict:
    """Load training RGB-aligned camera poses, intrinsics, and edge-cleaned depths."""
    work = WORK_ROOT / scene
    poses = json.loads((work / "poses.json").read_text())
    split = json.loads((work / "split.json").read_text())
    train_set = set(split["train"])

    cam = poses["camera"]
    fx, fy, cx, cy, *dist = cam["params"]
    dw, dh = int(poses["depth_size"][0]), int(poses["depth_size"][1])
    s = dw / cam["width"]
    K = np.array([[fx * s, 0.0, cx * s], [0.0, fy * s, cy * s], [0.0, 0.0, 1.0]], dtype=np.float32)
    dist_arr = np.array(dist[:4], dtype=np.float64)

    if d_max is None:
        d_max = 6.5 if prior == "da3" else 5.0

    map1, map2 = None, None
    if prior == "lidar":
        map1, map2 = cv2.initUndistortRectifyMap(K.astype(np.float64), dist_arr, None, K.astype(np.float64), (dw, dh), cv2.CV_32FC1)

    k3 = np.ones((3, 3), np.uint8)
    raw_depths, clean_depths, w2cs, names = [], [], [], []
    total_valid_px, total_clean_px = 0, 0

    for fr in poses["frames"]:
        name = fr["name"]
        if name not in train_set:
            continue
        if prior == "lidar":
            p = work / "depth" / name.replace(".jpg", ".png")
            d_raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
            d = cv2.remap(d_raw, map1, map2, cv2.INTER_NEAREST)
        else:
            p = work / f"prior_{prior}" / name.replace(".jpg", ".npy")
            if not p.exists():
                print(f"[{scene}/{prior}] WARN: missing depth prior {p.name}, skipping", flush=True)
                continue
            d = np.load(p).astype(np.float32)

        valid = np.isfinite(d) & (d >= d_min) & (d <= d_max)
        d_val = np.where(valid, d, 0.0).astype(np.float32)

        # Reject 4-connected neighbors of interior invalid holes (not image frame edges)
        pad_v = np.pad(valid, 1, mode="edge")
        nbr_valid = pad_v[:-2, 1:-1] & pad_v[2:, 1:-1] & pad_v[1:-1, :-2] & pad_v[1:-1, 2:]

        # 4-neighbor cliff guard (keeps tilted planes up to 18%/px slope, drops silhouette jumps)
        pad_d = np.pad(d_val, 1, mode="edge")
        cliff = np.maximum.reduce([
            np.abs(pad_d[:-2, 1:-1] - d_val),
            np.abs(pad_d[2:, 1:-1] - d_val),
            np.abs(pad_d[1:-1, :-2] - d_val),
            np.abs(pad_d[1:-1, 2:] - d_val),
        ]) / np.maximum(d_val, 0.1)

        # 2nd-order inverse-depth (disparity) Laplacian: zero on any tilted planar surface,
        # large only at depth-discontinuity edges and bilinear flying pixels.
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

        total_valid_px += int(valid.sum())
        total_clean_px += int(clean_mask.sum())
        raw_depths.append(d_val)
        clean_depths.append(d_clean)
        w2cs.append(np.asarray(fr["w2c"], dtype=np.float32))
        names.append(name)

    return {
        "scene": scene,
        "prior": prior,
        "K": K,
        "width": dw,
        "height": dh,
        "names": names,
        "w2c": np.stack(w2cs, axis=0),
        "raw_depths": np.stack(raw_depths, axis=0),
        "clean_depths": np.stack(clean_depths, axis=0),
        "edge_kept_ratio": total_clean_px / max(total_valid_px, 1),
    }


@torch.inference_mode()
def build_covisibility_neighbors(
    K: torch.Tensor,
    w2c: torch.Tensor,
    depths: torch.Tensor,
    max_neighbors: int = 14,
) -> list[list[int]]:
    """Find visibility-verified overlapping neighbor views per frame."""
    V, H, W = depths.shape
    device = depths.device
    K_inv = torch.linalg.inv(K)
    c2w = torch.linalg.inv(w2c)

    # Subsample 16x12 grid per view (+0.5 pixel centers) for fast visibility-verified overlap
    ys = torch.linspace(8, H - 9, 12, device=device).long()
    xs = torch.linspace(8, W - 9, 16, device=device).long()
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    uv1 = torch.stack([gx.reshape(-1).float() + 0.5, gy.reshape(-1).float() + 0.5, torch.ones(12 * 16, device=device)], dim=-1)
    rays_cam = uv1 @ K_inv.T  # (M, 3)

    d_sub = depths[:, gy, gx].reshape(V, -1)  # (V, M)
    pts_cam = rays_cam.unsqueeze(0) * d_sub.unsqueeze(-1)  # (V, M, 3)
    R_c2w = c2w[:, :3, :3]
    t_c2w = c2w[:, :3, 3]
    pts_w = torch.bmm(pts_cam, R_c2w.transpose(1, 2)) + t_c2w.unsqueeze(1)  # (V, M, 3)
    valid_src = d_sub > 0.2

    pts_flat = pts_w.reshape(-1, 3)
    M = rays_cam.shape[0]
    overlap = torch.zeros((V, V), dtype=torch.float32, device=device)

    for j in range(V):
        pj = pts_flat @ w2c[j, :3, :3].T + w2c[j, :3, 3]
        zj = pj[:, 2]
        uj = K[0, 0] * pj[:, 0] / zj.clamp(min=1e-4) + K[0, 2] - 0.5
        vj = K[1, 1] * pj[:, 1] / zj.clamp(min=1e-4) + K[1, 2] - 0.5
        inside = (zj > 0.2) & (uj >= 0) & (uj < W - 1) & (vj >= 0) & (vj < H - 1)
        u_idx = uj.round().long().clamp(0, W - 1)
        v_idx = vj.round().long().clamp(0, H - 1)
        dj = depths[j, v_idx, u_idx]
        vis = inside & (dj > 0.2) & (torch.abs(zj - dj) < torch.maximum(torch.full_like(zj, 0.08), 0.05 * zj))
        vis = vis.reshape(V, M) & valid_src
        overlap[:, j] = vis.float().mean(dim=1)

    centers = t_c2w
    fwd = R_c2w[:, :, 2]  # (V, 3) camera forward Z axis in world
    view_cos = (fwd @ fwd.T).cpu().numpy()
    baselines = torch.cdist(centers, centers).cpu().numpy()
    overlap_np = overlap.cpu().numpy()

    neighbors = []
    for i in range(V):
        # Symmetric visibility-verified overlap + facing-direction agreement (no through-wall matches)
        sym_ov = 0.5 * (overlap_np[i] + overlap_np[:, i])
        sym_ov[i] = 0.0
        cand = np.flatnonzero((sym_ov >= 0.08) & (baselines[i] >= 0.04) & (view_cos[i] > 0.20))
        if len(cand) > max_neighbors:
            order = cand[np.argsort(-sym_ov[cand])]
            chosen = list(order[: max_neighbors // 2])
            loop_cands = [j for j in order if abs(j - i) > 10 and j not in chosen]
            chosen.extend(loop_cands[: max_neighbors - len(chosen)])
            if len(chosen) < max_neighbors:
                for j in order:
                    if j not in chosen:
                        chosen.append(int(j))
                        if len(chosen) >= max_neighbors:
                            break
            nbrs = sorted(int(x) for x in chosen)
        else:
            nbrs = sorted(int(x) for x in cand)
        for dt in (-2, -1, 1, 2):
            j = i + dt
            if 0 <= j < V and j not in nbrs and sym_ov[j] > 0.03 and view_cos[i, j] > 0.20:
                nbrs.append(j)
        neighbors.append(sorted(set(nbrs)))
    return neighbors


def _bilinear_clean_sample(depth_img: torch.Tensor, mask_img: torch.Tensor, u: torch.Tensor, v: torch.Tensor):
    """Bilinear depth sampling strictly inside valid clean mask corners."""
    H, W = depth_img.shape
    u0 = torch.floor(u).long()
    v0 = torch.floor(v).long()
    inside = (u0 >= 0) & (u0 < W - 1) & (v0 >= 0) & (v0 < H - 1)
    u0c = u0.clamp(0, W - 2)
    v0c = v0.clamp(0, H - 2)
    du = (u - u0c.float()).clamp(0.0, 1.0)
    dv = (v - v0c.float()).clamp(0.0, 1.0)

    m00 = mask_img[v0c, u0c]
    m10 = mask_img[v0c, u0c + 1]
    m01 = mask_img[v0c + 1, u0c]
    m11 = mask_img[v0c + 1, u0c + 1]
    ok = inside & m00 & m10 & m01 & m11

    d00 = depth_img[v0c, u0c]
    d10 = depth_img[v0c, u0c + 1]
    d01 = depth_img[v0c + 1, u0c]
    d11 = depth_img[v0c + 1, u0c + 1]
    val = (
        (1 - dv) * ((1 - du) * d00 + du * d10)
        + dv * ((1 - du) * d01 + du * d11)
    )
    return val, ok


@torch.inference_mode()
def align_per_view_scales(
    K: torch.Tensor,
    w2c: torch.Tensor,
    clean_depths: torch.Tensor,
    neighbors: list[list[int]],
    mode: str = "scale",
    irls_iters: int = 6,
    tukey_c_init: float = 0.06,
    tukey_c_final: float = 0.04,
    prior_reg: float = 0.02,
    anchor_median: bool = True,
    samples_per_view: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve globally consistent per-view depth scale (and optional shift) via Tukey-biweight IRLS."""
    V, H, W = clean_depths.shape
    device = clean_depths.device
    K_inv = torch.linalg.inv(K)
    clean_masks = clean_depths > 0.2

    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    uv1_grid = torch.stack([xs, ys, torch.ones_like(xs)], dim=-1)
    rays_grid = uv1_grid @ K_inv.T

    src_rays, src_d = [], []
    for i in range(V):
        idx = torch.nonzero(clean_masks[i], as_tuple=False)
        if len(idx) == 0:
            src_rays.append(torch.zeros((0, 3), device=device))
            src_d.append(torch.zeros((0,), device=device))
            continue
        if len(idx) > samples_per_view:
            step = torch.linspace(0, len(idx) - 1, samples_per_view, device=device).long()
            idx = idx[step]
        vy, vx = idx[:, 0], idx[:, 1]
        src_rays.append(rays_grid[vy, vx])
        src_d.append(clean_depths[i, vy, vx])

    scales = torch.ones(V, dtype=torch.float64, device=device)
    shifts = torch.zeros(V, dtype=torch.float64, device=device)

    for it in range(irls_iters):
        dim = 2 * V if mode == "affine" else V
        H_mat = torch.zeros((dim, dim), dtype=torch.float64, device=device)
        g_vec = torch.zeros((dim,), dtype=torch.float64, device=device)
        c_thresh = tukey_c_init if it < 2 else tukey_c_final

        for i in range(V):
            ri = src_rays[i]
            di = src_d[i]
            if len(di) == 0:
                continue
            d_aligned_i = scales[i].float() * di + shifts[i].float()
            Xi_raw = ri * di.unsqueeze(-1)
            Xi_cur = ri * d_aligned_i.unsqueeze(-1)
            Ri, ti = w2c[i, :3, :3], w2c[i, :3, 3]

            for j in neighbors[i]:
                Rj, tj = w2c[j, :3, :3], w2c[j, :3, 3]
                R_ij = Rj @ Ri.T
                dt_ij = tj - R_ij @ ti

                Xj_cur = Xi_cur @ R_ij.T + dt_ij
                zj_cur = Xj_cur[:, 2]
                uj = K[0, 0] * Xj_cur[:, 0] / zj_cur.clamp(min=1e-4) + K[0, 2] - 0.5
                vj = K[1, 1] * Xj_cur[:, 1] / zj_cur.clamp(min=1e-4) + K[1, 2] - 0.5

                dj_raw, ok_j = _bilinear_clean_sample(clean_depths[j], clean_masks[j], uj, vj)
                dj_cur = scales[j].float() * dj_raw + shifts[j].float()
                in_target = ok_j & (zj_cur > 0.2) & (dj_cur > 0.2)
                n_in_target = int(in_target.sum().item())
                if n_in_target < 60:
                    continue

                gate = torch.minimum(torch.full_like(zj_cur, 0.08), 0.04 * torch.maximum(zj_cur, dj_cur))
                ok = in_target & (torch.abs(zj_cur - dj_cur) < gate)
                n_ok = int(ok.sum().item())
                # Reject heavily occluded / cross-wall pairs
                if n_ok < 40 or (n_ok / n_in_target) < 0.30:
                    continue

                A_ij_z = ((Xi_raw[ok] @ R_ij.T)[:, 2]).double()
                b_j = dj_raw[ok].double()
                c_z = dt_ij[2].double()

                if mode == "scale":
                    r = scales[i] * A_ij_z - scales[j] * b_j + c_z
                else:
                    Ao_z = ((ri[ok] @ R_ij.T)[:, 2]).double()
                    r = scales[i] * A_ij_z + shifts[i] * Ao_z - scales[j] * b_j - shifts[j] + c_z

                u_t = r.abs() / c_thresh
                w = torch.where(u_t < 1.0, (1.0 - u_t * u_t) ** 2, torch.zeros_like(u_t))
                if w.sum() < 5.0:
                    continue
                # Edge-balanced weight normalization (scales linearly with overlap fraction, independent of sample density)
                w = w / max(float(n_ok) ** 0.5, 1.0)

                if mode == "scale":
                    wa = w * A_ij_z
                    wb = w * b_j
                    H_mat[i, i] += (wa * A_ij_z).sum()
                    H_mat[j, j] += (wb * b_j).sum()
                    cross = -(wa * b_j).sum()
                    H_mat[i, j] += cross
                    H_mat[j, i] += cross
                    g_vec[i] -= (wa * c_z).sum()
                    g_vec[j] += (wb * c_z).sum()
                else:
                    cols = torch.stack([A_ij_z, Ao_z, -b_j, -torch.ones_like(b_j)], dim=1)
                    idx_vars = [i, V + i, j, V + j]
                    H_blk = (cols * w.unsqueeze(1)).T @ cols
                    g_blk = -(cols * w.unsqueeze(1)).T @ torch.full_like(b_j, c_z)
                    for a_idx, va in enumerate(idx_vars):
                        g_vec[va] += g_blk[a_idx]
                        for b_idx, vb in enumerate(idx_vars):
                            H_mat[va, vb] += H_blk[a_idx, b_idx]

        idx_v = torch.arange(V, device=device)
        avg_diag = max(float(H_mat[idx_v, idx_v].mean().item()), 1e-3)
        reg_s = prior_reg * avg_diag
        H_mat[idx_v, idx_v] += reg_s
        g_vec[:V] += reg_s * 1.0
        if mode == "affine":
            reg_o = prior_reg * avg_diag * 10.0
            H_mat[V + idx_v, V + idx_v] += reg_o

        sol = torch.linalg.solve(H_mat, g_vec)
        scales = sol[:V].clamp(0.80, 1.25)
        if mode == "affine":
            shifts = sol[V:].clamp(-0.20, 0.20)

    if anchor_median and mode == "scale":
        med = torch.median(scales)
        if med > 0:
            scales = scales / med

    return scales.cpu().numpy().astype(np.float32), shifts.cpu().numpy().astype(np.float32)


@torch.inference_mode()
def filter_multiview_consistency(
    K: torch.Tensor,
    w2c: torch.Tensor,
    aligned_depths: torch.Tensor,
    neighbors: list[list[int]],
    confirm_abs: float = 0.03,
    confirm_rel: float = 0.025,
    free_abs: float = 0.06,
    free_rel: float = 0.04,
) -> tuple[torch.Tensor, dict]:
    """Filter out pixels contradicted by other views seeing clearly behind them (free-space violation)."""
    V, H, W = aligned_depths.shape
    device = aligned_depths.device
    K_inv = torch.linalg.inv(K)

    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    uv1 = torch.stack([xs, ys, torch.ones_like(xs)], dim=-1).reshape(-1, 3)
    rays = uv1 @ K_inv.T

    valid_all = aligned_depths > 0.2
    valid_pad = torch.nn.functional.pad(valid_all.float().unsqueeze(1), (1, 1, 1, 1), value=0.0)
    all_3x3_valid = torch.nn.functional.max_pool2d(-valid_pad, 3, stride=1).squeeze(1) < -0.5
    d_for_min = torch.where(valid_all, aligned_depths, torch.full_like(aligned_depths, 1e6))
    min_3x3 = -torch.nn.functional.max_pool2d(-d_for_min.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)

    filtered = aligned_depths.clone()
    total_before = int(valid_all.sum().item())
    total_removed = 0

    for i in range(V):
        d_i = aligned_depths[i].reshape(-1)
        m_i = d_i > 0.2
        if not m_i.any():
            continue
        pts_i = rays[m_i] * d_i[m_i].unsqueeze(-1)
        Ri, ti = w2c[i, :3, :3], w2c[i, :3, 3]
        N = pts_i.shape[0]
        n_confirm = torch.zeros(N, dtype=torch.int16, device=device)
        n_free = torch.zeros(N, dtype=torch.int16, device=device)

        for j in neighbors[i]:
            Rj, tj = w2c[j, :3, :3], w2c[j, :3, 3]
            R_ij = Rj @ Ri.T
            dt_ij = tj - R_ij @ ti
            pj = pts_i @ R_ij.T + dt_ij
            zj = pj[:, 2]
            uj = K[0, 0] * pj[:, 0] / zj.clamp(min=1e-4) + K[0, 2] - 0.5
            vj = K[1, 1] * pj[:, 1] / zj.clamp(min=1e-4) + K[1, 2] - 0.5
            inside = (zj > 0.2) & (uj >= 1) & (uj < W - 2) & (vj >= 1) & (vj < H - 2)
            u_idx = uj.round().long().clamp(1, W - 2)
            v_idx = vj.round().long().clamp(1, H - 2)

            dj = aligned_depths[j, v_idx, u_idx]
            vj_ok = valid_all[j, v_idx, u_idx]
            tol_c = torch.maximum(torch.full_like(zj, confirm_abs), confirm_rel * zj)
            is_conf = inside & vj_ok & (torch.abs(dj - zj) <= tol_c)

            dj_min3 = min_3x3[j, v_idx, u_idx]
            all3_ok = all_3x3_valid[j, v_idx, u_idx]
            tol_f = torch.maximum(torch.full_like(zj, free_abs), free_rel * zj)
            is_free = inside & all3_ok & (dj_min3 > zj + tol_f)

            n_confirm += is_conf.short()
            n_free += is_free.short()

        bad = ((n_free >= 3) & (n_free > 2 * n_confirm)) | ((n_confirm < 1) & (n_free >= 2))
        if bad.any():
            total_removed += int(bad.sum().item())
            flat = filtered[i].reshape(-1)
            bad_full = torch.zeros_like(m_i)
            bad_full[m_i] = bad
            flat[bad_full] = 0.0

    stats = {
        "pixels_before_mv_filter": total_before,
        "pixels_removed_mv_filter": total_removed,
        "mv_removed_pct": 100.0 * total_removed / max(total_before, 1),
    }
    return filtered, stats


def run_depth_alignment(
    scene: str,
    prior: str,
    mode: str = "scale",
    lap_thresh: float = 0.04,
    cliff_thresh: float = 0.18,
    anchor_median: bool = True,
    skip_mv_filter: bool = False,
    output_dir: Path | None = None,
    device: str = "cuda",
) -> Path:
    t0 = time.time()
    stack = load_train_depth_stack(scene, prior, lap_thresh=lap_thresh, cliff_thresh=cliff_thresh)
    K = torch.as_tensor(stack["K"], device=device)
    w2c = torch.as_tensor(stack["w2c"], device=device)
    clean_d = torch.as_tensor(stack["clean_depths"], device=device)

    neighbors = build_covisibility_neighbors(K, w2c, clean_d)
    scales, shifts = align_per_view_scales(
        K, w2c, clean_d, neighbors, mode=mode, anchor_median=anchor_median
    )

    s_t = torch.as_tensor(scales, device=device).view(-1, 1, 1)
    o_t = torch.as_tensor(shifts, device=device).view(-1, 1, 1)
    aligned = torch.where(clean_d > 0.2, clean_d * s_t + o_t, torch.zeros_like(clean_d))
    aligned = aligned.clamp(min=0.0)

    if skip_mv_filter:
        filtered = aligned
        mv_stats = {"pixels_before_mv_filter": int((aligned > 0.2).sum().item()), "pixels_removed_mv_filter": 0, "mv_removed_pct": 0.0}
    else:
        filtered, mv_stats = filter_multiview_consistency(K, w2c, aligned, neighbors)

    out = output_dir or (OUT_ROOT / scene / f"aligned_{prior}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "depths.npz",
        depths=filtered.cpu().numpy().astype(np.float16),
        K=stack["K"],
        w2c=stack["w2c"],
        names=np.array(stack["names"]),
        scales=scales,
        shifts=shifts,
    )
    info = {
        "scene": scene,
        "prior": prior,
        "mode": mode,
        "anchor_median": anchor_median,
        "lap_thresh": lap_thresh,
        "cliff_thresh": cliff_thresh,
        "views": len(stack["names"]),
        "avg_neighbors": float(np.mean([len(n) for n in neighbors])),
        "edge_kept_pct": 100.0 * stack["edge_kept_ratio"],
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
        "scale_std_pct": float(np.std(np.log(scales)) * 100.0),
        "shift_std_cm": float(np.std(shifts) * 100.0),
        **mv_stats,
        "seconds": time.time() - t0,
    }
    (out / "alignment_stats.json").write_text(json.dumps(info, indent=2))
    print(f"[{scene}/{prior}] aligned {info['views']} views in {info['seconds']:.1f}s | edge_kept={info['edge_kept_pct']:.1f}% mv_drop={info['mv_removed_pct']:.2f}% scale_std={info['scale_std_pct']:.2f}%", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--prior", required=True, choices=["da3", "promptda", "lidar"])
    p.add_argument("--mode", default="scale", choices=["scale", "affine"])
    p.add_argument("--lap_thresh", type=float, default=0.04)
    p.add_argument("--cliff_thresh", type=float, default=0.18)
    p.add_argument("--no_anchor_median", action="store_true")
    p.add_argument("--skip_mv_filter", action="store_true")
    p.add_argument("--output_dir", type=Path)
    args = p.parse_args()
    run_depth_alignment(
        scene=args.scene,
        prior=args.prior,
        mode=args.mode,
        lap_thresh=args.lap_thresh,
        cliff_thresh=args.cliff_thresh,
        anchor_median=not args.no_anchor_median,
        skip_mv_filter=args.skip_mv_filter,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
