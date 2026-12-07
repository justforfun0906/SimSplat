"""Generate publication-grade English benchmark charts and demo image galleries for SimSplat."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simsplat.paths import ISAAC_NAV_DIR, OUT_ROOT, RESULTS_DIR  # noqa: E402


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fafbfc",
    }
)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def _split_tiles(img_path: Path, n_rows: int = 3, n_cols: int = 4) -> list[list[np.ndarray]]:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise FileNotFoundError(f"Missing visual figure: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    th, tw = h // n_rows, w // n_cols
    rows = []
    for r in range(n_rows):
        cols = []
        for c in range(n_cols):
            cols.append(rgb[r * th : (r + 1) * th, c * tw : (c + 1) * tw])
        rows.append(cols)
    return rows


def generate_charts(assets_dir: Path) -> None:
    p2 = json.loads((RESULTS_DIR / "phase2_final_summary.json").read_text())
    s4g = json.loads((RESULTS_DIR / "step4_gt_metrics.json").read_text())
    s4v = json.loads((RESULTS_DIR / "step4_visual_metrics.json").read_text())
    s3v = json.loads((RESULTS_DIR / "step3_visual_metrics.json").read_text())
    e2e = json.loads((RESULTS_DIR / "isaaclab_e2e_test.json").read_text())

    # ------------------------------------------------------------------
    # Chart 1: ScanNet++ 15-Scene Collision & Geometry Benchmark
    # ------------------------------------------------------------------
    paired_da3 = p2["scannetpp_paired_stats"]["simsplat_da3"]
    paired_pda = p2["scannetpp_paired_stats"]["simsplat_pda"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=240)
    methods_15 = [
        ("SimSplat-PDA\n(14 obs)", paired_pda["tsdf_da3"]["metrics"]["p2_run_ep"]["ours_mean"] / 40.0 * 100.0, "#0f766e", paired_pda["tsdf_da3"]["metrics"]["p2_run_ep"]["wilcoxon_p"]),
        ("SimSplat-PDA\n(All 15)", paired_pda["tsdf_simple"]["metrics"]["p2_run_ep"]["ours_mean"] / 40.0 * 100.0, "#14b8a6", paired_pda["tsdf_simple"]["metrics"]["p2_run_ep"]["wilcoxon_p"]),
        ("SimSplat-DA3\n(All 15)", paired_da3["tsdf_simple"]["metrics"]["p2_run_ep"]["ours_mean"] / 40.0 * 100.0, "#2563eb", paired_da3["tsdf_simple"]["metrics"]["p2_run_ep"]["wilcoxon_p"]),
        ("TSDF-DA3\n(14 obs)", paired_da3["tsdf_da3"]["metrics"]["p2_run_ep"]["base_mean"] / 40.0 * 100.0, "#64748b", None),
        ("TSDF Simple\n(All 15)", paired_pda["tsdf_simple"]["metrics"]["p2_run_ep"]["base_mean"] / 40.0 * 100.0, "#94a3b8", None),
        ("TSDF Ref-PDA\n(All 15)", paired_pda["tsdf_ref_pda"]["metrics"]["p2_run_ep"]["base_mean"] / 40.0 * 100.0, "#94a3b8", None),
        ("TSDF d523\n(All 15)", paired_pda["tsdf_d523"]["metrics"]["p2_run_ep"]["base_mean"] / 40.0 * 100.0, "#cbd5e1", None),
        ("TSDF LiDAR\n(All 15)", paired_pda["tsdf_lidar"]["metrics"]["p2_run_ep"]["base_mean"] / 40.0 * 100.0, "#cbd5e1", None),
    ]
    labels_1 = [m[0] for m in methods_15]
    vals_1 = [m[1] for m in methods_15]
    cols_1 = [m[2] for m in methods_15]
    bars = ax1.bar(range(len(labels_1)), vals_1, color=cols_1, edgecolor="#1e293b", linewidth=0.6, width=0.66)
    for idx, b in enumerate(bars):
        ep = vals_1[idx] * 40.0 / 100.0
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{vals_1[idx]:.1f}%\n({ep:.1f}/40)", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if idx < 3 else "normal")
    ax1.set_xticks(range(len(labels_1)))
    ax1.set_xticklabels(labels_1, fontsize=8.3, rotation=18, ha="right")
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Closed-Loop P2 Success Rate (%)")
    ax1.set_title("ScanNet++ Closed-Loop PhysX Navigation (0.27 m Clearance)")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.annotate(
        "Paired Wilcoxon p vs. baselines:\np = 0.018 (DA3) | 0.0046 (Simple) | 0.0014 (Ref/LiDAR)",
        xy=(1.0, 99.5),
        xytext=(2.6, 104),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfeff", edgecolor="#0f766e", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.0),
    )

    # Panel B: Chamfer (cm), fh95 (cm), False Free (%) across All-15
    geo_methods = ["SimSplat-PDA", "SimSplat-DA3", "TSDF Simple", "TSDF Ref-PDA", "TSDF LiDAR"]
    chamfer = [
        paired_pda["tsdf_simple"]["metrics"]["chamfer_cm"]["ours_mean"],
        paired_da3["tsdf_simple"]["metrics"]["chamfer_cm"]["ours_mean"],
        paired_pda["tsdf_simple"]["metrics"]["chamfer_cm"]["base_mean"],
        paired_pda["tsdf_ref_pda"]["metrics"]["chamfer_cm"]["base_mean"],
        paired_pda["tsdf_lidar"]["metrics"]["chamfer_cm"]["base_mean"],
    ]
    fh95 = [
        paired_pda["tsdf_simple"]["metrics"]["fh95_cm"]["ours_mean"],
        paired_da3["tsdf_simple"]["metrics"]["fh95_cm"]["ours_mean"],
        paired_pda["tsdf_simple"]["metrics"]["fh95_cm"]["base_mean"],
        paired_pda["tsdf_ref_pda"]["metrics"]["fh95_cm"]["base_mean"],
        paired_pda["tsdf_lidar"]["metrics"]["fh95_cm"]["base_mean"],
    ]
    ffree = [
        paired_pda["tsdf_simple"]["metrics"]["false_free_pct"]["ours_mean"],
        paired_da3["tsdf_simple"]["metrics"]["false_free_pct"]["ours_mean"],
        paired_pda["tsdf_simple"]["metrics"]["false_free_pct"]["base_mean"],
        paired_pda["tsdf_ref_pda"]["metrics"]["false_free_pct"]["base_mean"],
        paired_pda["tsdf_lidar"]["metrics"]["false_free_pct"]["base_mean"],
    ]
    x = np.arange(len(geo_methods))
    w = 0.25
    b1 = ax2.bar(x - w, chamfer, width=w, label="Chamfer L1 (cm, lower better)", color="#2563eb", edgecolor="#1e293b", lw=0.5)
    b2 = ax2.bar(x, fh95, width=w, label="Floor Height p95 Err (cm, lower better)", color="#f59e0b", edgecolor="#1e293b", lw=0.5)
    b3 = ax2.bar(x + w, ffree, width=w, label="False Free Space (%, fall risk)", color="#ef4444", edgecolor="#1e293b", lw=0.5)
    for bar_set in (b1, b2, b3):
        for b in bar_set:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.45, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(geo_methods, fontsize=8.8)
    ax2.set_ylim(0, 39)
    ax2.set_ylabel("Error / Risk Magnitude")
    ax2.set_title("15-Scene Surface Accuracy, Floor Fidelity & Fall Safety")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout(pad=1.6)
    fig.savefig(assets_dir / "chart_scannetpp_collision.png", dpi=240)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 2: Root-Cause Floor Tearing & Speed-Collision-Visual Pareto
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=240)
    rc_labels = ["Stage A2\nClean Init", "OMeGa Clean-Init\n(Joint, 71.4m)", "Fix-2DGS\n(Track B1, 4.3m)", "SimSplat-DA3\n(Ours, 4.5m)", "SimSplat-PDA\n(Ours, ~4.2m)"]
    rc_sr = [
        p2["scannetpp_simsplat_rows"]["3db0a1c8f3/simsplat_da3"]["p2_run_ep"],
        6.0,
        33.0,
        p2["scannetpp_simsplat_rows"]["3db0a1c8f3/simsplat_da3"]["p2_run_ep"],
        p2["scannetpp_simsplat_rows"]["3db0a1c8f3/simsplat_pda"]["p2_run_ep"],
    ]
    rc_holes = [
        p2["scannetpp_simsplat_rows"]["3db0a1c8f3/simsplat_da3"]["hole_m2"],
        s4g["3db0a1c8f3/omega_cleaninit"]["floor_hole_area_m2"],
        s4g["3db0a1c8f3/fix_2dgs_da3"]["floor_hole_area_m2"],
        p2["scannetpp_simsplat_rows"]["3db0a1c8f3/simsplat_da3"]["hole_m2"],
        p2["scannetpp_simsplat_rows"]["3db0a1c8f3/simsplat_pda"]["hole_m2"],
    ]
    x = np.arange(len(rc_labels))
    ax1_r = ax1.twinx()
    bars_sr = ax1.bar(x - 0.18, rc_sr, width=0.35, color=["#64748b", "#dc2626", "#f59e0b", "#2563eb", "#0f766e"], label="P2 Success (/40)", edgecolor="#1e293b", lw=0.6)
    bars_hl = ax1_r.bar(x + 0.18, rc_holes, width=0.35, color="#fb7185", alpha=0.82, hatch="//", label="Floor Hole Area (m²)", edgecolor="#881337", lw=0.6)
    for b in bars_sr:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{int(b.get_height())}/40", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    for b in bars_hl:
        ax1_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}m²", ha="center", va="bottom", fontsize=8, color="#881337", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(rc_labels, fontsize=8.3)
    ax1.set_ylim(0, 52)
    ax1_r.set_ylim(0, 5.2)
    ax1.set_ylabel("Closed-Loop P2 Success (/40)")
    ax1_r.set_ylabel("Floor Hole Area (m²)", color="#881337")
    ax1.set_title("Root-Cause Proof (3db0a1c8f3): Joint Mesh Deformation Tears Holes")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.annotate(
        "Joint optimization on clean 34/40 mesh tears\n2x more holes (3.46 m²) & collapses P2 to 6/40",
        xy=(1.05, 36.5),
        xytext=(0.15, 44.5),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#dc2626"),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
    )

    # Panel B: Speed vs P2 Success Pareto on 5f99900f09 & 3db0a1c8f3
    pareto_pts = [
        (s3v["5f99900f09/omega_raw"]["fps_224_b16"], 15 / 40 * 100, s3v["5f99900f09/omega_raw"]["psnr"], "OMeGa Raw (5f9, 3-5h)", "#94a3b8", "s", 45, -4),
        (s4v["3db0a1c8f3/omega_cleaninit"]["fps_224_b16"], 6 / 40 * 100, s4v["3db0a1c8f3/omega_cleaninit"]["psnr"], "OMeGa Clean-Init (3db0, 71m)", "#dc2626", "X", 45, 2),
        (s3v["5f99900f09/gs2d"]["fps_224_b16"], 0 / 40 * 100, s3v["5f99900f09/gs2d"]["psnr"], "2DGS Raw (5f9, 20m)", "#f97316", "v", 45, 2),
        (s4v["5f99900f09/fix_2dgs_da3"]["fps_224_b16"], 39 / 40 * 100, s4v["5f99900f09/fix_2dgs_da3"]["psnr"], "Fix-2DGS (5f9, 4.8m)", "#eab308", "D", 40, -10),
        (s4v["3db0a1c8f3/fix_2dgs_da3"]["fps_224_b16"], 33 / 40 * 100, s4v["3db0a1c8f3/fix_2dgs_da3"]["psnr"], "Fix-2DGS (3db0, 4.3m)", "#ca8a04", "D", 40, -11),
        (p2["scannetpp_visual_and_usd"]["per_scene"]["5f99900f09"]["fps_224_b16"], 40 / 40 * 100, p2["scannetpp_visual_and_usd"]["per_scene"]["5f99900f09"]["psnr"], "SimSplat-DA3 (5f9, 4.9m)", "#2563eb", "*", -40, -13),
        (s3v["3db0a1c8f3/simsplat_pda"]["fps_224_b16"], 38 / 40 * 100, s3v["3db0a1c8f3/simsplat_pda"]["psnr"], "SimSplat-PDA (3db0, 4.2m)", "#0f766e", "*", -440, 1),
        (p2["scannetpp_visual_and_usd"]["per_scene"]["3db0a1c8f3"]["fps_224_b16"], 34 / 40 * 100, p2["scannetpp_visual_and_usd"]["per_scene"]["3db0a1c8f3"]["psnr"], "SimSplat-DA3 (3db0, 4.5m)", "#1d4ed8", "*", -430, -13),
    ]
    for fps_v, sr_v, psnr_v, lbl, c, mk, dx, dy in pareto_pts:
        sz = 230 if mk == "*" else 95
        ax2.scatter([fps_v], [sr_v], c=c, marker=mk, s=sz, edgecolors="#0f172a", linewidths=0.8, zorder=5)
        ax2.annotate(f"{lbl}\nPSNR {psnr_v:.2f} dB", xy=(fps_v, sr_v), xytext=(fps_v + dx, sr_v + dy), fontsize=7.6, fontweight="bold" if mk == "*" else "normal")
    ax2.set_xlim(0, 2240)
    ax2.set_ylim(-6, 118)
    ax2.set_xlabel("224×224 Batched Rendering Speed on RTX 5090 (Batch-16 FPS)")
    ax2.set_ylabel("Closed-Loop P2 Navigation Success (%)")
    ax2.set_title("Speed vs. Collision & Visual Quality Pareto Frontier")
    ax2.axvspan(1150, 2240, ymin=0.70, ymax=1.0, color="#ecfeff", alpha=0.65, zorder=0)
    ax2.text(1700, 114, "SimSplat Pareto Optimal (1,259–2,002 FPS, <5 min)", ha="center", va="top", fontsize=8.3, color="#0f766e", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.45)

    fig.tight_layout(pad=1.6)
    fig.savefig(assets_dir / "chart_root_cause_pareto.png", dpi=240)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 3: Zero-Shot P3 Transfer (6 Scenes) & MuSHRoom Generalization
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.7), dpi=240)
    p3 = p2["p3_zero_shot_6scenes"]
    p3_scenes = p3["scenes"] + ["Mean"]
    p3_methods = [
        ("gt", "GT Oracle (38.5)", "#334155"),
        ("simsplat_pda", "SimSplat-PDA (34.5 / 86.2%)", "#0f766e"),
        ("simsplat_da3", "SimSplat-DA3 (34.0 / 85.0%)", "#2563eb"),
        ("tsdf_simple", "TSDF Simple (20.8)", "#f59e0b"),
        ("tsdf_da3", "TSDF-DA3 (14.8)", "#94a3b8"),
        ("tsdf_lidar", "TSDF-LiDAR (14.0)", "#cbd5e1"),
    ]
    x = np.arange(len(p3_scenes))
    bw = 0.13
    for idx, (mkey, mlbl, mcol) in enumerate(p3_methods):
        vals = [p3["by_method"][mkey][sc]["succ"] for sc in p3["scenes"]] + [p3["mean_success_of_40"][mkey]]
        offset = (idx - (len(p3_methods) - 1) / 2) * bw
        ax1.bar(x + offset, vals, width=bw, label=mlbl, color=mcol, edgecolor="#1e293b", lw=0.45)
        if mkey in ("simsplat_pda", "gt"):
            ax1.text(x[-1] + offset, vals[-1] + 0.8, f"{vals[-1]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[:4] if s != "Mean" else "6-Scene\nMean" for s in p3_scenes], fontsize=8.8)
    ax1.set_ylim(0, 45)
    ax1.set_ylabel("Zero-Shot P3 Success (/40 Episodes)")
    ax1.set_title("Zero-Shot Height-Scan RL Transfer (6 ScanNet++ Scenes)", pad=38)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.9, ncol=3, frameon=True, framealpha=0.95)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)

    # Panel B: MuSHRoom Zero-Tuning Cross-Dataset Generalization
    mr = p2["mushroom_generalization"]
    groups = ["honka\nP2 PhysX", "honka\nP3 Zero-Shot", "classroom\nP2 PhysX", "classroom\nP3 Zero-Shot"]
    m_series = [
        ("GT Oracle", [
            mr["mushroom_honka"]["baselines"]["gt"]["p2_run_ep"],
            mr["mushroom_honka"]["baselines"]["gt"]["p3_succ"],
            mr["mushroom_classroom"]["baselines"]["gt"]["p2_run_ep"],
            mr["mushroom_classroom"]["baselines"]["gt"]["p3_succ"],
        ], "#334155"),
        ("SimSplat (Ours, 0-Tune)", [
            mr["mushroom_honka"]["simsplat_li"]["nav"]["p2_run"]["success"],
            mr["mushroom_honka"]["simsplat_li"]["nav"]["p3_res"]["p3_success"],
            mr["mushroom_classroom"]["simsplat_li"]["nav"]["p2_run"]["success"],
            mr["mushroom_classroom"]["simsplat_li"]["nav"]["p3_res"]["p3_success"],
        ], "#0f766e"),
        ("Denoised Baseline", [
            mr["mushroom_honka"]["baselines"]["denoised"]["p2_run_ep"],
            mr["mushroom_honka"]["baselines"]["denoised"]["p3_succ"],
            mr["mushroom_classroom"]["baselines"]["denoised"]["p2_run_ep"],
            mr["mushroom_classroom"]["baselines"]["denoised"]["p3_succ"],
        ], "#f59e0b"),
        ("Raw Baseline", [
            mr["mushroom_honka"]["baselines"]["raw"]["p2_run_ep"],
            mr["mushroom_honka"]["baselines"]["raw"]["p3_succ"],
            mr["mushroom_classroom"]["baselines"]["raw"]["p2_run_ep"],
            mr["mushroom_classroom"]["baselines"]["raw"]["p3_succ"],
        ], "#ef4444"),
        ("Raw Ref LiDAR", [
            mr["mushroom_honka"]["baselines"]["raw_ref_li"]["p2_run_ep"],
            mr["mushroom_honka"]["baselines"]["raw_ref_li"]["p3_succ"],
            mr["mushroom_classroom"]["baselines"]["raw_ref_li"]["p2_run_ep"],
            mr["mushroom_classroom"]["baselines"]["raw_ref_li"]["p3_succ"],
        ], "#94a3b8"),
    ]
    x2 = np.arange(len(groups))
    bw2 = 0.16
    for idx, (lbl, vals, col) in enumerate(m_series):
        offset = (idx - (len(m_series) - 1) / 2) * bw2
        bars = ax2.bar(x2 + offset, vals, width=bw2, label=lbl, color=col, edgecolor="#1e293b", lw=0.5)
        for b in bars:
            v = int(round(b.get_height()))
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, str(v), ha="center", va="bottom", fontsize=7.6, fontweight="bold" if lbl.startswith("SimSplat") else "normal")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=9)
    ax2.set_ylim(0, 45)
    ax2.set_ylabel("Navigation / RL Success (/40)")
    ax2.set_title("MuSHRoom Zero-Tuning Cross-Dataset Generalization (iPhone)", pad=38)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.9, ncol=3, frameon=True, framealpha=0.95)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout(pad=1.6)
    fig.savefig(assets_dir / "chart_p3_and_mushroom.png", dpi=240)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Chart 4: Live Isaac Lab PPO Throughput & Synthetic Expected-Depth Proof
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=240)
    t1 = e2e["test1_visual_3dgs_5f99900f09_train"]
    t1r = e2e["test1_visual_3dgs_5f99900f09_resume_eval"]
    t2 = e2e["test2_height_scan_5f99900f09_train"]
    t3 = e2e["test3_visual_3dgs_mushroom_honka_train"]

    e2e_labels = [
        "5f99900f09\nheight_scan (16 envs)",
        "5f99900f09\nvisual_3dgs (16 envs)",
        "5f99900f09\nresume eval (16 envs)",
        "mushroom_honka\nvisual_3dgs (4 envs)",
    ]
    ppo_fps = [t2["mean_ppo_fps"], t1["mean_ppo_fps"], 0.0, t3["mean_ppo_fps"]]
    rend_fps = [0.0, t1["provider_metrics"]["renderer/fps"], t1r["provider_metrics"]["renderer/fps"], t3["provider_metrics"]["renderer/fps"]]
    mem_entries = [None, t1, t1r, t3]

    x = np.arange(len(e2e_labels))
    ax1_r = ax1.twinx()
    b_ppo = ax1.bar(x - 0.17, ppo_fps, width=0.33, color="#2563eb", label="PPO Throughput (steps/s)", edgecolor="#1e293b", lw=0.6)
    b_rnd = ax1_r.bar(x + 0.17, rend_fps, width=0.33, color="#10b981", label="3DGS Renderer (FPS)", edgecolor="#064e3b", lw=0.6)
    for idx, b in enumerate(b_ppo):
        if ppo_fps[idx] > 0:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{ppo_fps[idx]:.2f}\nsteps/s", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1e3a8a")
    for idx, b in enumerate(b_rnd):
        if rend_fps[idx] > 0 and mem_entries[idx] is not None:
            mem_mib = mem_entries[idx]["provider_metrics"]["system/gpu_memory"] / (1024 ** 2)
            ax1_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 12, f"{rend_fps[idx]:.0f} FPS\n({mem_mib:.0f} MiB)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")
    ax1.set_xticks(x)
    ax1.set_xticklabels(e2e_labels, fontsize=8.3)
    ax1.set_ylim(0, 82)
    ax1_r.set_ylim(0, 820)
    ax1.set_ylabel("PPO Simulation Throughput (steps/s)", color="#1e3a8a")
    ax1_r.set_ylabel("In-Loop 3DGS Renderer Speed (FPS)", color="#065f46")
    ax1.set_title("Live Isaac Lab Unitree G1 29-DoF PPO + 3DGS + DINOv3 E2E")
    ax1.annotate(
        f"Visual 3DGS reaches {t1['mean_ppo_fps']/t2['mean_ppo_fps']*100:.1f}% of blind\nheight_scan speed (physics-bound!)",
        xy=(1 - 0.17, t1["mean_ppo_fps"] + 5.5),
        xytext=(0.72, 70),
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eff6ff", edgecolor="#2563eb"),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.0),
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: First-principles zero-error synthetic proof (3DGS Expected Depth vs 2DGS Ray-Plane)
    radii = np.array([0.5, 1.5, 3.0])
    ed_bias_signed = np.array([-0.31, -1.45, -5.13])
    ed_abs_med = np.array([0.69, 1.48, 5.13])
    dg2_bias_signed = np.array([-0.37, -0.97, -0.24])
    ax2.axhline(0.0, color="#64748b", lw=1.0, linestyle=":")
    ax2.plot(radii, ed_bias_signed, "o-", color="#dc2626", lw=2.3, markersize=8, label="3DGS Expected Depth Signed Bias (cm)")
    ax2.plot(radii, ed_abs_med, "s--", color="#f97316", lw=1.8, markersize=6, label="3DGS Expected Depth Abs Median (cm)")
    ax2.plot(radii, dg2_bias_signed, "^-", color="#0f766e", lw=2.3, markersize=8, label="2DGS Ray-Plane Signed Bias (cm)")
    for idx, (r, y1, y2) in enumerate(zip(radii, ed_bias_signed, dg2_bias_signed)):
        ax2.text(r, y1 - 0.55, f"{y1:+.2f} cm", ha="center", va="top", fontsize=8.3, color="#b91c1c", fontweight="bold")
        y2_txt = 0.25 if idx == 0 else y2 + 0.35
        ax2.text(r, y2_txt, f"{y2:+.2f} cm", ha="center", va="bottom", fontsize=8.3, color="#0f766e", fontweight="bold")
    ax2.set_xticks(radii)
    ax2.set_xticklabels(["0.5 cm\n(Fine)", "1.5 cm\n(Medium)", "3.0 cm\n(Floor Disc)"])
    ax2.set_xlim(0.25, 3.25)
    ax2.set_ylim(-6.5, 6.8)
    ax2.set_ylabel("Depth Residual vs Exact Mesh (cm)")
    ax2.set_title("Zero-Error Synthetic Proof (500k Co-Planar Disks, 90° Robot FOV)")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.95)
    ax2.grid(True, linestyle="--", alpha=0.45)

    fig.tight_layout(pad=1.6)
    fig.savefig(assets_dir / "chart_isaaclab_throughput.png", dpi=240)
    plt.close(fig)
    print("Charts generated cleanly.")


def _render_mesh_topdown_view(mesh_path: Path, cam_eye: np.ndarray, cam_target: np.ndarray, width: int = 840, height: int = 620) -> np.ndarray:
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh.compute_vertex_normals()
    # Filter ceiling triangles > 2.2 m above min floor z so room interior is cleanly visible from above!
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    norms = np.asarray(mesh.triangle_normals) if len(mesh.triangle_normals) else np.zeros((len(tris), 3))
    if len(norms) == 0:
        mesh.compute_triangle_normals()
        norms = np.asarray(mesh.triangle_normals)

    v_tri_z = verts[tris, 2].mean(axis=1)
    z_floor_est = np.percentile(verts[:, 2], 5)
    keep = v_tri_z < (z_floor_est + 1.85)
    sub_mesh = o3d.geometry.TriangleMesh()
    sub_mesh.vertices = o3d.utility.Vector3dVector(verts)
    sub_mesh.triangles = o3d.utility.Vector3iVector(tris[keep])
    sub_mesh.compute_triangle_normals()

    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(sub_mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        fov_deg=55.0,
        center=cam_target.tolist(),
        eye=cam_eye.tolist(),
        up=[0.0, 1.0, 0.0],
        width_px=width,
        height_px=height,
    )
    ans = scene.cast_rays(rays)
    hit_dist = ans["t_hit"].numpy()
    p_normals = ans["primitive_normals"].numpy()
    valid = np.isfinite(hit_dist) & (hit_dist < 50.0)

    # Shade nicely: warm neutral architectural shading with blue-green floor vs wall contrast & directional sun
    img = np.full((height, width, 3), 24, dtype=np.uint8)
    light_dir = np.array([0.35, -0.45, 0.82], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    n_valid = p_normals[valid]
    ndotl = np.clip((n_valid * light_dir).sum(axis=1), 0.15, 1.0)
    # Normal-tinted architectural material
    base_col = np.zeros_like(n_valid)
    up_weight = np.clip(n_valid[:, 2], 0.0, 1.0)
    # Floor gets slate-teal tint so missing holes (dark void background #18181b) pop out clearly!
    base_col[:, 0] = 95 + 115 * (1 - up_weight)
    base_col[:, 1] = 175 + 40 * (1 - up_weight)
    base_col[:, 2] = 195 + 30 * (1 - up_weight)
    shaded = np.clip(base_col * ndotl[:, None], 0, 255).astype(np.uint8)
    img[valid] = shaded
    return img


def _make_gallery(rows: list[tuple[str, list[np.ndarray]]], col_headers: list[str], out_path: Path, tile_w: int = 400, tile_h: int = 300) -> None:
    hdr_h = 44
    left_w = 190
    pad = 6
    n_cols = len(col_headers)
    n_rows = len(rows)
    canvas_w = left_w + n_cols * tile_w + (n_cols + 1) * pad
    canvas_h = hdr_h + n_rows * tile_h + (n_rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 29))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(17, bold=True)
    f_row = _load_font(16, bold=True)

    for c_idx, title in enumerate(col_headers):
        cx = left_w + pad + c_idx * (tile_w + pad) + tile_w // 2
        draw.text((cx, hdr_h // 2), title, fill=(241, 245, 249), font=f_hdr, anchor="mm")

    for r_idx, (row_lbl, tiles) in enumerate(rows):
        ry = hdr_h + pad + r_idx * (tile_h + pad)
        draw.multiline_text((left_w // 2, ry + tile_h // 2), row_lbl, fill=(226, 232, 240), font=f_row, anchor="mm", align="center")
        for c_idx, tile in enumerate(tiles):
            resized = Image.fromarray(tile).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            cx = left_w + pad + c_idx * (tile_w + pad)
            canvas.paste(resized, (cx, ry))

    canvas.save(out_path, quality=88, optimize=True)


def generate_galleries(assets_dir: Path) -> None:
    fig_dir = OUT_ROOT / "figures"

    # 1. ScanNet++ gallery (3 clean scenes)
    s5 = _split_tiles(fig_dir / "5f99900f09_simsplat_da3_visual.png", 3, 4)
    s3 = _split_tiles(fig_dir / "3db0a1c8f3_simsplat_pda_visual.png", 3, 4)
    s0 = _split_tiles(fig_dir / "09c1414f1b_simsplat_da3_visual.png", 3, 4)
    _make_gallery(
        [
            ("ScanNet++\n5f99900f09\nP2: 40/40", s5[0]),
            ("ScanNet++\n3db0a1c8f3\nP2: 38/40", s3[1]),
            ("ScanNet++\n09c1414f1b\nP2: 38/40", s0[1]),
        ],
        ["Ground Truth RGB", "SimSplat 3DGS Render", "Depth Err (0-10 cm)", "2 cm Collision Normals"],
        assets_dir / "visual_gallery_scannetpp.jpg",
    )

    # 2. MuSHRoom gallery (Zero-tuning smartphone captures)
    mh = _split_tiles(fig_dir / "mushroom_honka_simsplat_li_visual.png", 3, 4)
    mc = _split_tiles(fig_dir / "mushroom_classroom_simsplat_li_visual.png", 3, 4)
    _make_gallery(
        [
            ("MuSHRoom\nhonka (room)\nP2: 40/40", mh[2]),
            ("MuSHRoom\nhonka (hall)\nP3: 27/40", mh[1]),
            ("MuSHRoom\nclassroom\nP2: 36/40", mc[2]),
            ("MuSHRoom\nclassroom\nP3: 31/40", mc[1]),
        ],
        ["Ground Truth (iPhone)", "SimSplat 3DGS Render", "Depth Err (0-10 cm)", "2 cm Collision Normals"],
        assets_dir / "visual_gallery_mushroom.jpg",
        tile_w=380,
        tile_h=285,
    )

    # 3. Baseline Side-by-Side Comparison (5f99900f09 RGB + Depth Error across 4 methods vs GT)
    f_om_raw = _split_tiles(fig_dir / "5f99900f09_omega_raw_visual.png", 3, 4)
    f_gs2d = _split_tiles(fig_dir / "5f99900f09_gs2d_visual.png", 3, 4)
    f_fix2d = _split_tiles(fig_dir / "5f99900f09_fix_2dgs_da3_visual.png", 3, 4)
    f_ours = _split_tiles(fig_dir / "5f99900f09_simsplat_da3_visual.png", 3, 4)
    row_i = 1  # Kitchenette fridge + table (exposes milky fog & wall drift dramatically)
    _make_gallery(
        [
            ("Rendered RGB\nComparison\n(5f99900f09)", [f_ours[row_i][0], f_om_raw[row_i][1], f_gs2d[row_i][1], f_fix2d[row_i][1], f_ours[row_i][1]]),
            ("Alignment Depth\nError (0-10 cm)\nDark Blue = <2cm", [f_ours[row_i][3], f_om_raw[row_i][2], f_gs2d[row_i][2], f_fix2d[row_i][2], f_ours[row_i][2]]),
        ],
        [
            "GT RGB / SimSplat Normals",
            "OMeGa Raw (15/40, 154 FPS)",
            "2DGS Raw (0/40, 557 FPS)",
            "Fix-2DGS (39/40, 661 FPS)",
            "SimSplat Ours (40/40, 1259 FPS)",
        ],
        assets_dir / "visual_comparison_baselines.jpg",
        tile_w=340,
        tile_h=255,
    )

    # 4. Top-Down Collision Mesh Comparison (3db0a1c8f3: OMeGa Clean-Init vs SimSplat-PDA)
    mesh_om_path = ISAAC_NAV_DIR / "assets/gt/3db0a1c8f3/navigation_omega_cleaninit/collision_mesh.ply"
    mesh_ours_path = ISAAC_NAV_DIR / "assets/gt/3db0a1c8f3/navigation_simsplat_pda/collision_mesh.ply"
    mesh_tmp = o3d.io.read_triangle_mesh(str(mesh_ours_path))
    center = mesh_tmp.get_axis_aligned_bounding_box().get_center()
    cam_target = np.array([center[0], center[1], center[2] - 0.3], dtype=np.float64)
    cam_eye = np.array([center[0] - 0.1, center[1] - 0.1, center[2] + 6.4], dtype=np.float64)
    img_om = _render_mesh_topdown_view(mesh_om_path, cam_eye, cam_target, width=780, height=580)
    img_ours = _render_mesh_topdown_view(mesh_ours_path, cam_eye, cam_target, width=780, height=580)

    hdr_h = 56
    pad = 12
    cw = 780 * 2 + pad * 3
    ch = hdr_h + 580 + pad * 2
    canvas = Image.new("RGB", (cw, ch), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20, bold=True)
    f_sub = _load_font(15, bold=False)

    canvas.paste(Image.fromarray(img_om), (pad, hdr_h + pad))
    canvas.paste(Image.fromarray(img_ours), (pad * 2 + 780, hdr_h + pad))
    draw.text((pad + 390, 20), "OMeGa Clean-Init (Joint Mesh Deformation, 71.4 min)", fill=(248, 113, 113), font=f_title, anchor="mm")
    draw.text((pad + 390, 42), "3.46 m² Torn Floor Holes | 16.71% False Occupancy | P2 Collapses: 34/40 -> 6/40", fill=(254, 202, 202), font=f_sub, anchor="mm")
    draw.text((pad * 2 + 780 + 390, 20), "SimSplat-PDA Collision Mesh (Decoupled 1/z² Carving, 4.2 min)", fill=(52, 211, 153), font=f_title, anchor="mm")
    draw.text((pad * 2 + 780 + 390, 42), "0.14 m² Floor Holes | 0.05% False Free | P2 Success: 38/40 (Zero Falls!)", fill=(209, 250, 229), font=f_sub, anchor="mm")
    canvas.save(assets_dir / "collision_carving_ablation.jpg", quality=88, optimize=True)
    print("Galleries generated cleanly.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets_dir", type=Path, default=REPO_ROOT / "docs/assets")
    args = p.parse_args()
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    generate_charts(args.assets_dir)
    generate_galleries(args.assets_dir)


if __name__ == "__main__":
    main()
