"""Evaluate reconstructed meshes on the exact Isaac Lab r027 (0.27 m clearance) benchmark.

Runs (from isaaclab_rgb_nav working directory with PY_NAV):
1. prepare_gt_navigation.py -> assets/gt/<scene>/navigation_<variant>
2. helper/make_r027_assets.sh <scene> -> assets/gt27/<scene>/navigation_<variant>
3. gt_nav_metrics.py (--footprint_radius 0.22 --already_aligned)
4. mesh_quality_metrics.py (--already_aligned)
5. eval_planner_probe.py for both p2_run (plan GT, run mesh) and p2_plan (plan mesh, run GT)
6. failure_attribution on p2_run using scripts/failure_attribution.py logic.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from simsplat.paths import ISAAC_NAV_DIR as ISAAC_DIR, ISAAC_PY as PY_NAV, OUT_ROOT, WORKSPACE_ROOT as ROOT, resolve_cuda_home


def run_cmd(cmd: list[str], cwd: Path = ISAAC_DIR, log_path: Path | None = None, timeout_s: int = 1800):
    env = os.environ.copy()
    cuda_home = resolve_cuda_home()
    env["CUDA_HOME"] = str(cuda_home)
    env["PATH"] = f"{ISAAC_DIR / '.venv/bin'}:{cuda_home / 'bin'}:{env.get('PATH', '')}"
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            res = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s)
    else:
        res = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout_s)
    if res.returncode != 0:
        tail = log_path.read_text()[-1500:] if log_path and log_path.exists() else ""
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{tail}")


def attribute_p2_run(scene: str, variant: str, p2_dir: Path) -> dict:
    sys.path.insert(0, str(ISAAC_DIR / "scripts"))
    from failure_attribution import Caster, classify

    A = ISAAC_DIR / "assets/gt27" / scene
    gt = Caster(A / "navigation_sim")
    rec_dir = A / f"navigation_{variant}"
    res_file = p2_dir / "results.json"
    if not res_file.exists() or not (rec_dir / "collision_mesh.ply").exists():
        return {}
    rec = Caster(rec_dir)
    pairs = json.loads((A / "pairs_3_9m.json").read_text())
    pairs = pairs["pairs"] if isinstance(pairs, dict) else pairs
    res = json.loads(res_file.read_text())["episodes"]
    traj = np.load(p2_dir / "trajectories.npz", allow_pickle=True) if (p2_dir / "trajectories.npz").exists() else None
    counts, outcome = Counter(), Counter()
    for e in res:
        outcome[e["status"]] += 1
        if e["status"] == "success":
            continue
        p = pairs[e["pair"]]
        if e["status"] == "invalid" or traj is None or f"pair_{e['pair']}" not in traj.files:
            where = [p["goal_xy"]] if "goal" in (e.get("reason") or "") else [p["start_xy"]]
        else:
            path = traj[f"pair_{e['pair']}"]
            seg = np.linalg.norm(np.diff(path, axis=0), axis=1)[::-1].cumsum()[::-1] if len(path) > 1 else np.zeros(0)
            tail = path[1:][seg <= 0.75] if len(seg) else path
            where = np.vstack([path[-1:], tail])
        cat, _ = classify(gt, rec, np.asarray(where, float))
        counts[(e["status"], cat)] += 1
    return {"outcome": dict(outcome), "causes": {f"{k[0]}:{k[1]}": v for k, v in counts.items()}}


def _run_probe_with_retry(
    physics_nav: Path,
    plan_nav: Path,
    pairs_file: Path,
    out_dir: Path,
    log_path: Path,
    timeout_s: int = 360,
):
    """Run eval_planner_probe with explicit results.json check and 1 startup-hang/crash retry."""
    cmd = [
        str(PY_NAV), "scripts/eval_planner_probe.py",
        "--physics_nav", str(physics_nav),
        "--plan_nav", str(plan_nav),
        "--pairs_file", str(pairs_file),
        "--output", str(out_dir),
        "--timeout_s", "60",
    ]
    last_err = None
    for attempt in (1, 2):
        try:
            run_cmd(cmd, log_path=log_path, timeout_s=timeout_s)
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            last_err = exc
        if (out_dir / "results.json").exists():
            return
        log_txt = log_path.read_text() if log_path.exists() else ""
        is_transient = (
            isinstance(last_err, subprocess.TimeoutExpired)
            or len(log_txt) == 0
            or "breakpad" in log_txt
            or "SUMMARY" not in log_txt and "Traceback" not in log_txt
        )
        if attempt == 1 and is_transient:
            print(f"  [retry {attempt}] Probe incomplete for {out_dir.name} (hang/crash), retrying once...", flush=True)
            continue
        tail = log_txt[-1500:]
        raise RuntimeError(f"Probe failed without results.json for {out_dir} (attempt {attempt}; err={last_err}):\n{tail}")


def evaluate_one(scene: str, variant: str, mesh_path: Path, gt_json: Path, qual_json: Path, skip_plan_dir: bool = False):
    v_out = OUT_ROOT / scene / variant
    v_out.mkdir(parents=True, exist_ok=True)

    nav_dir = ISAAC_DIR / "assets/gt" / scene / f"navigation_{variant}"
    nav27_dir = ISAAC_DIR / "assets/gt27" / scene / f"navigation_{variant}"
    if not (nav_dir / "navmap.npz").exists():
        print(f"[{scene}/{variant}] Preparing GT navigation assets...", flush=True)
        run_cmd(
            [str(PY_NAV), "scripts/prepare_gt_navigation.py", "--scene", scene, "--variant", variant, "--mesh", str(mesh_path)],
            log_path=v_out / "prepare_nav.log",
        )
    if not (nav27_dir / "navmap.npz").exists():
        print(f"[{scene}/{variant}] Building r027 navmap...", flush=True)
        run_cmd(["bash", "../helper/make_r027_assets.sh", scene], log_path=v_out / "make_r027.log")

    rec_ply = ISAAC_DIR / "assets/gt27" / scene / f"rec_{variant}.ply"
    gt_data = json.loads(gt_json.read_text()) if gt_json.exists() else {}
    if f"{scene}/{variant}" not in gt_data:
        print(f"[{scene}/{variant}] Computing GT nav metrics...", flush=True)
        run_cmd(
            [
                str(PY_NAV), "scripts/gt_nav_metrics.py",
                "--scene", scene, "--footprint_radius", "0.22", "--already_aligned",
                "--output", str(gt_json), f"{variant}={rec_ply}",
            ],
            log_path=v_out / "gt_metrics.log",
        )

    qual_data = json.loads(qual_json.read_text()) if qual_json.exists() else {}
    if f"{scene}/{variant}" not in qual_data:
        print(f"[{scene}/{variant}] Computing standard/ref-free mesh metrics (uncut scanner-frame mesh)...", flush=True)
        run_cmd(
            [
                str(PY_NAV), "scripts/mesh_quality_metrics.py",
                "--scene", scene,
                "--output", str(qual_json), f"{variant}={mesh_path}",
            ],
            log_path=v_out / "qual_metrics.log",
        )

    pairs_file = ISAAC_DIR / "assets/gt27" / scene / "pairs_3_9m.json"
    p2_run_dir = v_out / "p2_run"
    if not (p2_run_dir / "results.json").exists():
        print(f"[{scene}/{variant}] Running P2 probe (plan GT, run mesh)...", flush=True)
        if not (nav27_dir / "navmap.npz").exists():
            run_cmd([str(PY_NAV), "scripts/write_invalid_results.py", "--pairs_file", str(pairs_file), "--output", str(p2_run_dir)])
        else:
            _run_probe_with_retry(
                physics_nav=nav27_dir,
                plan_nav=ISAAC_DIR / "assets/gt27" / scene / "navigation_sim",
                pairs_file=pairs_file,
                out_dir=p2_run_dir,
                log_path=v_out / "p2_run.log",
                timeout_s=360,
            )

    p2_plan_dir = v_out / "p2_plan"
    if not skip_plan_dir and not (p2_plan_dir / "results.json").exists():
        print(f"[{scene}/{variant}] Running P2 probe (plan mesh, run GT)...", flush=True)
        if not (nav27_dir / "navmap.npz").exists():
            run_cmd([str(PY_NAV), "scripts/write_invalid_results.py", "--pairs_file", str(pairs_file), "--output", str(p2_plan_dir)])
        else:
            _run_probe_with_retry(
                physics_nav=ISAAC_DIR / "assets/gt27" / scene / "navigation_sim",
                plan_nav=nav27_dir,
                pairs_file=pairs_file,
                out_dir=p2_plan_dir,
                log_path=v_out / "p2_plan.log",
                timeout_s=360,
            )

    attr_file = v_out / "p2_attribution.json"
    if not attr_file.exists():
        attr = attribute_p2_run(scene, variant, p2_run_dir)
        attr_file.write_text(json.dumps(attr, indent=2))
    else:
        attr = json.loads(attr_file.read_text())

    p2_res = json.loads((p2_run_dir / "results.json").read_text())["summary"]
    p2_plan_res = json.loads((p2_plan_dir / "results.json").read_text())["summary"] if (p2_plan_dir / "results.json").exists() else {}
    gt_m = json.loads(gt_json.read_text())[f"{scene}/{variant}"]
    qu_m = json.loads(qual_json.read_text())[f"{scene}/{variant}"]
    print(
        f"RESULT {scene}/{variant:20s}: p2_run={p2_res['success']:2d}/40 (f={p2_res['fall']},to={p2_res['timeout']},inv={p2_res['invalid']}) "
        f"p2_plan={p2_plan_res.get('success', -1):2d}/40 | ch={qu_m['chamfer_l1_m']*100:4.1f}cm f5={qu_m['fscore_5cm']*100:4.1f}% "
        f"| ffree={gt_m['false_free_ratio']*100:4.2f}% focc={gt_m['false_occupied_ratio']*100:4.1f}% fh95={gt_m.get('floor_height_err_p95_cm', float('nan')):4.1f}cm hole={gt_m['floor_hole_area_m2']:4.1f}m2 | attr={attr.get('causes', {})}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--items", nargs="+", required=True, help="scene:variant[:mesh_path]")
    p.add_argument("--gt_json", type=Path, default=OUT_ROOT / "step2_gt_metrics.json")
    p.add_argument("--qual_json", type=Path, default=OUT_ROOT / "step2_quality_metrics.json")
    p.add_argument("--skip_plan_dir", action="store_true")
    args = p.parse_args()

    for item in args.items:
        parts = item.split(":", 2)
        scene, variant = parts[0], parts[1]
        mesh_path = Path(parts[2]) if len(parts) == 3 else (OUT_ROOT / scene / variant / "mesh.ply")
        evaluate_one(scene, variant, mesh_path, args.gt_json, args.qual_json, skip_plan_dir=args.skip_plan_dir)


if __name__ == "__main__":
    main()
