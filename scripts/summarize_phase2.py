"""Step 5D Aggregator: Full 15-Scene ScanNet++, 6-Scene P3, Visual/USD, and 2-Room MuSHRoom Statistical Summary."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from simsplat.paths import ISAAC_NAV_DIR, OUT_ROOT, WORKSPACE_ROOT as ROOT
NAV_OUT = ISAAC_NAV_DIR / "outputs"

SCENES_15 = [
    "09c1414f1b", "1ada7a0617", "21d970d8de", "27dd4da69e", "3db0a1c8f3",
    "578511c8a9", "5942004064", "5f99900f09", "7831862f02", "9071e139d9",
    "99fa5c25e1", "a8bf42d646", "ac48a9b736", "bde1e479ad", "c5439f4607",
]
P3_SCENES_6 = ["5f99900f09", "578511c8a9", "5942004064", "7831862f02", "9071e139d9", "a8bf42d646"]
BASELINES_SCANNET = ["tsdf_da3", "tsdf_da3_ref_da3", "tsdf_lidar", "tsdf_ref_pda", "tsdf_d523", "tsdf_simple", "milo", "omega", "omega_d1523", "gs2d", "tsurf"]


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 10_000, seed: int = 42) -> tuple[float, float, float]:
    """Return mean(diff) and 95% bootstrap percentile CI [lo, hi]."""
    if len(diff) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value handling all-zero differences cleanly."""
    diff = x - y
    if len(diff) < 2 or np.allclose(diff, 0.0):
        return 1.0
    stat = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return float(stat.pvalue)


def load_simsplat_r027_rows() -> dict[str, dict]:
    """Merge phase2_gt_metrics, phase2_quality_metrics, and p2_{run,plan}/results.json into unified schema."""
    gt = json.loads((OUT_ROOT / "phase2_gt_metrics.json").read_text())
    qual = json.loads((OUT_ROOT / "phase2_quality_metrics.json").read_text())
    rows = {}
    for s in SCENES_15:
        for v in ("simsplat_da3", "simsplat_pda"):
            k = f"{s}/{v}"
            g = gt[k]
            q = qual[k]
            r_run = json.loads((OUT_ROOT / s / v / "p2_run/results.json").read_text())["summary"]
            r_plan = json.loads((OUT_ROOT / s / v / "p2_plan/results.json").read_text())["summary"]
            tot_run = max(int(r_run["success"]) + int(r_run["fall"]) + int(r_run["timeout"]) + int(r_run["invalid"]), 1)
            tot_plan = max(int(r_plan["success"]) + int(r_plan["fall"]) + int(r_plan["timeout"]) + int(r_plan["invalid"]), 1)
            rows[k] = {
                "p2_run_ep": float(r_run["success"]),
                "p2_run_sr_pct": 100.0 * float(r_run["success"]) / tot_run,
                "p2_run_fall": float(r_run["fall"]),
                "p2_run_timeout": float(r_run["timeout"]),
                "p2_run_invalid": float(r_run["invalid"]),
                "p2_plan_ep": float(r_plan["success"]),
                "p2_plan_sr_pct": 100.0 * float(r_plan["success"]) / tot_plan,
                "chamfer_cm": float(q["chamfer_l1_m"]) * 100.0,
                "accuracy_cm": float(q["accuracy_m"]) * 100.0,
                "completeness_cm": float(q["completeness_m"]) * 100.0,
                "fscore_5cm_pct": float(q["fscore_5cm"]) * 100.0,
                "normal_consistency": float(q["normal_consistency"]),
                "false_free_pct": float(g["false_free_ratio"]) * 100.0,
                "false_occ_pct": float(g["false_occupied_ratio"]) * 100.0,
                "traversable_iou_pct": float(g["traversable_iou"]) * 100.0,
                "fh95_cm": float(g["floor_height_err_p95_cm"]),
                "hole_m2": float(g["floor_hole_area_m2"]),
            }
    return rows


def _opt_float(r: dict, key: str, scale: float = 1.0) -> float:
    v = r.get(key)
    return float("nan") if v is None else float(v) * scale


def extract_p1_row(r: dict) -> dict:
    return {
        "p2_run_ep": _opt_float(r, "p2_run_sr", 40.0),
        "p2_run_sr_pct": _opt_float(r, "p2_run_sr", 100.0),
        "p2_plan_ep": _opt_float(r, "p2_plan_sr", 40.0),
        "p2_plan_sr_pct": _opt_float(r, "p2_plan_sr", 100.0),
        "chamfer_cm": _opt_float(r, "chamfer_l1_m", 100.0),
        "fscore_5cm_pct": _opt_float(r, "fscore_5cm", 100.0),
        "false_free_pct": _opt_float(r, "false_free_ratio", 100.0),
        "false_occ_pct": _opt_float(r, "false_occupied_ratio", 100.0),
        "traversable_iou_pct": _opt_float(r, "traversable_iou", 100.0),
        "fh95_cm": _opt_float(r, "floor_height_err_p95_cm", 1.0),
        "hole_m2": _opt_float(r, "floor_hole_area_m2", 1.0),
    }


def summarize_paired_stats(sim_rows: dict, p1_rows: dict) -> dict:
    """Paired means, 10k-resample bootstrap 95% CIs, and Wilcoxon signed-rank tests on exact common finite sets."""
    metrics = ["p2_run_ep", "chamfer_cm", "fscore_5cm_pct", "false_free_pct", "fh95_cm", "hole_m2"]
    out = {}
    for ours in ("simsplat_da3", "simsplat_pda"):
        out[ours] = {}
        for base in BASELINES_SCANNET:
            common = [s for s in SCENES_15 if f"{s}/{base}" in p1_rows]
            if not common:
                continue
            comp = {"n_scenes": len(common), "scenes": common, "metrics": {}}
            for m in metrics:
                x_all = np.array([sim_rows[f"{s}/{ours}"][m] for s in common], dtype=np.float64)
                y_all = np.array([extract_p1_row(p1_rows[f"{s}/{base}"])[m] for s in common], dtype=np.float64)
                valid = np.isfinite(x_all) & np.isfinite(y_all)
                x, y = x_all[valid], y_all[valid]
                diff = x - y
                mean_d, lo, hi = paired_bootstrap_ci(diff)
                pval = safe_wilcoxon(x, y)
                comp["metrics"][m] = {
                    "n_valid": int(valid.sum()),
                    "ours_mean": float(x.mean()) if len(x) else float("nan"),
                    "ours_median": float(np.median(x)) if len(x) else float("nan"),
                    "base_mean": float(y.mean()) if len(y) else float("nan"),
                    "base_median": float(np.median(y)) if len(y) else float("nan"),
                    "diff_mean": mean_d,
                    "diff_ci95_lo": lo,
                    "diff_ci95_hi": hi,
                    "wilcoxon_p": pval,
                }
            out[ours][base] = comp
    return out


def summarize_visual_and_usd() -> dict:
    vis = json.loads((OUT_ROOT / "phase2_visual_metrics.json").read_text())
    usd = json.loads((OUT_ROOT / "phase2_usd_verify.json").read_text())
    per_scene = {}
    for s in SCENES_15:
        v = vis[f"{s}/simsplat_da3"]
        u = usd[f"{s}/simsplat_da3"]
        a1 = json.loads((OUT_ROOT / s / "aligned_da3/alignment_stats.json").read_text())
        a2 = json.loads((OUT_ROOT / s / "simsplat_da3/mesh_stats.json").read_text())
        a3 = json.loads((OUT_ROOT / s / "simsplat_da3/splats_train_stats.json").read_text())
        total_min = (float(a1["seconds"]) + float(a2["total_s"]) + float(a3["train_seconds"])) / 60.0
        per_scene[s] = {
            "psnr": float(v["psnr"]),
            "psnr_exp": float(v["psnr_exp"]),
            "ssim": float(v["ssim"]),
            "ssim_exp": float(v["ssim_exp"]),
            "lpips": float(v["lpips"]),
            "lpips_exp": float(v["lpips_exp"]),
            "num_splats": int(v["num_splats"]),
            "fps_224_b1": float(v["fps_224_b1"]),
            "fps_224_b16": float(v["fps_224_b16"]),
            "fps_960_b1": float(v["fps_960_b1"]),
            "test_gmae_med_cm": float(v["test_gmae"]["gmae_median_cm"]),
            "test_gmae_over5_pct": float(v["test_gmae"]["gmae_over5cm_pct"]),
            "robot_gmae_med_cm": float(v["robot_gmae"]["gmae_median_cm"]),
            "robot_gmae_over5_pct": float(v["robot_gmae"]["gmae_over5cm_pct"]),
            "dist3d_all_p50_cm": float(v["splat_mesh_dist"]["all_p50_cm"]),
            "dist3d_opa03_p50_cm": float(v["splat_mesh_dist"]["opa03_p50_cm"]),
            "dist3d_all_over5_pct": float(v["splat_mesh_dist"]["all_over5cm_pct"]),
            "reload_diff_db": float(a3["ply_reload_max_psnr_diff_db"]),
            "a1_s": float(a1["seconds"]),
            "a2_s": float(a2["total_s"]),
            "a3_s": float(a3["train_seconds"]),
            "total_min": total_min,
            "splats_usdc_mb": float(u["splats_usdc_mb"]),
            "xy_in_pct": float(u["splats_in_collision_xy_pct"]),
        }

    agg = {}
    keys = list(next(iter(per_scene.values())).keys())
    for k in keys:
        arr = np.array([per_scene[s][k] for s in SCENES_15], dtype=np.float64)
        agg[k] = {"mean": float(arr.mean()), "median": float(np.median(arr)), "min": float(arr.min()), "max": float(arr.max())}
    return {"per_scene": per_scene, "aggregate": agg}


def summarize_p3() -> dict:
    p3_ours = json.loads((OUT_ROOT / "phase2_p3_metrics.json").read_text())
    p3_base = json.loads((NAV_OUT / "p3_table_v2_s0.json").read_text())["rows"]
    methods = ["gt", "simsplat_da3", "simsplat_pda", "tsdf_da3", "tsdf_da3_ref_da3", "tsdf_lidar", "tsdf_ref_pda", "tsdf_d523", "tsdf_simple"]
    table = {m: {} for m in methods}
    for s in P3_SCENES_6:
        for v in ("simsplat_da3", "simsplat_pda"):
            r = p3_ours[f"{s}/{v}"]
            table[v][s] = {"succ": r["p3_success"], "fall": r["p3_fall"], "timeout": r["p3_timeout"], "invalid": r["p3_invalid"]}
        for b in methods:
            if b.startswith("simsplat_"):
                continue
            arr = p3_base[f"{s}/{b}"]["p3"]
            table[b][s] = {"succ": int(arr[0]), "fall": int(arr[1]), "timeout": int(arr[2]), "invalid": int(arr[3])}
    means = {m: float(np.mean([table[m][s]["succ"] for s in P3_SCENES_6])) for m in methods}
    return {"scenes": P3_SCENES_6, "by_method": table, "mean_success_of_40": means}


def summarize_mushroom() -> dict:
    m_ours = json.loads((OUT_ROOT / "phase2_mushroom_metrics.json").read_text())
    p3_base = json.loads((NAV_OUT / "p3_table_v2_s0.json").read_text())["rows"]
    out = {}
    for rm in ("honka", "classroom"):
        scene = f"mushroom_{rm}"
        gt_b = json.loads((NAV_OUT / "gt_metrics_mushroom" / f"{rm}.json").read_text())
        gt_r = json.loads((NAV_OUT / "gt_metrics_mushroom" / f"{scene}.json").read_text())
        q_b = json.loads((NAV_OUT / "quality_mushroom" / f"{rm}.json").read_text())
        p2_dir = NAV_OUT / "p2" / scene
        baselines = {}
        for lbl in ("raw", "floor", "denoised", "raw_ref_li"):
            g = gt_r[f"{scene}/{lbl}"] if lbl == "raw_ref_li" else gt_b[f"{scene}/{lbl}"]
            q = q_b[f"{scene}/{lbl}"]
            p2s = json.loads((p2_dir / f"gt_plan_{lbl}_run/results.json").read_text())["summary"]
            p3_arr = p3_base[f"{scene}/{lbl}"]["p3"]
            baselines[lbl] = {
                "p2_run_ep": int(p2s["success"]),
                "p2_fall": int(p2s["fall"]),
                "p2_invalid": int(p2s["invalid"]),
                "p3_succ": int(p3_arr[0]),
                "p3_fall": int(p3_arr[1]),
                "p3_invalid": int(p3_arr[3]),
                "chamfer_cm": float(q["chamfer_l1_m"]) * 100.0,
                "fscore_5cm_pct": float(q["fscore_5cm"]) * 100.0,
                "false_free_pct": float(g["false_free_ratio"]) * 100.0,
                "fh95_cm": float(g["floor_height_err_p95_cm"]),
                "hole_m2": float(g["floor_hole_area_m2"]),
            }
        gt_p2 = json.loads((p2_dir / "gt_on_gt/results.json").read_text())["summary"]
        gt_p3 = p3_base[f"{scene}/gt"]["p3"]
        baselines["gt"] = {
            "p2_run_ep": int(gt_p2["success"]),
            "p3_succ": int(gt_p3[0]),
        }
        out[scene] = {"simsplat_li": m_ours[f"{scene}/simsplat_li"], "baselines": baselines}
    return out


def disk_audit() -> dict:
    du = shutil.disk_usage("/")
    return {
        "root_total_gb": du.total / (1024**3),
        "root_free_gb": du.free / (1024**3),
        "root_used_pct": 100.0 * du.used / du.total,
    }


def main():
    p1_rows = json.loads((NAV_OUT / "r027/phase1_table.json").read_text())["rows"]
    sim_rows = load_simsplat_r027_rows()
    paired = summarize_paired_stats(sim_rows, p1_rows)
    vis = summarize_visual_and_usd()
    p3 = summarize_p3()
    mush = summarize_mushroom()
    disk = disk_audit()

    summary = {
        "scannetpp_simsplat_rows": sim_rows,
        "scannetpp_paired_stats": paired,
        "scannetpp_visual_and_usd": vis,
        "p3_zero_shot_6scenes": p3,
        "mushroom_generalization": mush,
        "disk": disk,
    }
    out_path = OUT_ROOT / "phase2_final_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")

    print("\n=== 15-SCENE COLLISION MEANS & WILCOXON vs BASELINES ===")
    for ours in ("simsplat_da3", "simsplat_pda"):
        for base in ("tsdf_da3", "tsdf_ref_pda", "tsdf_lidar", "tsdf_simple", "milo", "omega", "gs2d"):
            if base not in paired[ours]:
                continue
            c = paired[ours][base]
            m_sr = c["metrics"]["p2_run_ep"]
            m_ch = c["metrics"]["chamfer_cm"]
            m_f5 = c["metrics"]["fscore_5cm_pct"]
            m_ff = c["metrics"]["false_free_pct"]
            print(
                f"{ours:13s} vs {base:13s} (N={c['n_scenes']:2d}): "
                f"P2={m_sr['ours_mean']:.2f} vs {m_sr['base_mean']:.2f} (diff={m_sr['diff_mean']:+.2f}, 95%CI=[{m_sr['diff_ci95_lo']:+.2f},{m_sr['diff_ci95_hi']:+.2f}], p={m_sr['wilcoxon_p']:.4g}) | "
                f"ch={m_ch['ours_mean']:.1f} vs {m_ch['base_mean']:.1f}cm (p={m_ch['wilcoxon_p']:.4g}) | "
                f"f5={m_f5['ours_mean']:.1f} vs {m_f5['base_mean']:.1f}% | ffree={m_ff['ours_mean']:.2f} vs {m_ff['base_mean']:.2f}%"
            )

    print("\n=== 15-SCENE VISUAL & USD AGGREGATE (simsplat_da3) ===")
    va = vis["aggregate"]
    print(
        f"PSNR={va['psnr']['mean']:.2f} (exp={va['psnr_exp']['mean']:.2f}) | SSIM={va['ssim']['mean']:.3f} (exp={va['ssim_exp']['mean']:.3f}) | "
        f"LPIPS={va['lpips']['mean']:.3f} (exp={va['lpips_exp']['mean']:.3f}) | FPS(224b1/b16/960)={va['fps_224_b1']['mean']:.0f}/{va['fps_224_b16']['mean']:.0f}/{va['fps_960_b1']['mean']:.0f} | "
        f"testGMAE med={va['test_gmae_med_cm']['median']:.2f} (mean={va['test_gmae_med_cm']['mean']:.2f}) | "
        f"3Ddist p50={va['dist3d_all_p50_cm']['mean']:.2f}cm | time={va['total_min']['mean']:.2f}min | xy_in={va['xy_in_pct']['min']:.1f}%"
    )

    print("\n=== 6-SCENE P3 ZERO-SHOT TRANSFER MEAN /40 ===")
    for m, v in p3["mean_success_of_40"].items():
        print(f"  {m:18s}: {v:.2f} / 40 ({v/40*100:.1f}%)")
    print(f"\nDisk: {disk['root_free_gb']:.1f} GB free ({100 - disk['root_used_pct']:.1f}% free)")


if __name__ == "__main__":
    main()
