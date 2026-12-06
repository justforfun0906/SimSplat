"""Unified SimSplat End-to-End Pipeline: Raw Capture -> SDF Mesh + 3DGS + Isaac Lab RL."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from simsplat.paths import (
    GT_ROOT,
    ISAAC_NAV_DIR,
    ISAAC_PY,
    OUT_ROOT,
    RECON_PY,
    REPO_ROOT,
    build_subprocess_env,
)


def _run_step(cmd: list[str], cwd: Path, with_isaac_venv: bool = False):
    print(f"[PIPELINE] Running: {' '.join(cmd)}", flush=True)
    env = build_subprocess_env(with_isaac_venv=with_isaac_venv)
    res = subprocess.run(cmd, cwd=cwd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed (rc={res.returncode}): {' '.join(cmd)}")


def _read_floor_z(scene: str) -> float:
    gt_info = GT_ROOT / scene / "gt_scene.json"
    if gt_info.exists():
        return float(json.loads(gt_info.read_text())["floor_level_z_in_source"])
    return 0.0


def run_pipeline(args) -> dict:
    variant = args.variant or f"simsplat_{'li' if args.prior == 'lidar' else 'pda' if args.prior == 'promptda' else 'da3'}"
    out_dir = OUT_ROOT / args.scene / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = set(args.only_stages.split(",")) if args.only_stages else {"a1", "a2", "a3", "nav", "rl"}

    # Stage A1: Depth Alignment & Filtering
    a1_npz = OUT_ROOT / args.scene / f"aligned_{args.prior}/depths.npz"
    if "a1" in stages:
        if args.skip_existing and a1_npz.exists():
            print(f"[PIPELINE] Skipping Stage A1 (exists: {a1_npz})", flush=True)
        else:
            _run_step([str(RECON_PY), "-u", "-m", "simsplat.depth_align", "--scene", args.scene, "--prior", args.prior], cwd=REPO_ROOT)

    # Stage A2: Volumetric Carved SDF Collision Mesh
    mesh_ply = out_dir / "mesh.ply"
    if "a2" in stages:
        if args.skip_existing and mesh_ply.exists():
            print(f"[PIPELINE] Skipping Stage A2 (exists: {mesh_ply})", flush=True)
        else:
            _run_step([str(RECON_PY), "-u", "-m", "simsplat.volumetric_sdf", "--scene", args.scene, "--prior", args.prior, "--variant", variant], cwd=REPO_ROOT)

    # Stage A3: Mesh-Anchored Standard 3DGS + USDC
    splats_ply = out_dir / "splats.ply"
    splats_usdc = out_dir / "splats.usdc"
    if "a3" in stages:
        if args.skip_existing and splats_ply.exists() and splats_usdc.exists():
            print(f"[PIPELINE] Skipping Stage A3 (exists: {splats_ply})", flush=True)
        else:
            _run_step([str(RECON_PY), "-u", "-m", "simsplat.mesh_anchored_3dgs", "--scene", args.scene, "--variant", variant], cwd=REPO_ROOT)

    # Stage 4: Isaac Lab Collision USD + Walkable Navmap Preparation
    has_gt = (GT_ROOT / args.scene / "gt_scene.json").exists()
    if has_gt:
        nav_dir = GT_ROOT / args.scene / f"navigation_{variant}"
        prep_cmd = [str(ISAAC_PY), "scripts/prepare_gt_navigation.py", "--scene", args.scene, "--variant", variant, "--mesh", str(mesh_ply), "--target_faces", "0"]
    else:
        nav_dir = OUT_ROOT / args.scene / variant / "navigation_simsplat"
        prep_cmd = [str(ISAAC_PY), "scripts/prepare_navigation.py", "--mesh", str(mesh_ply), "--output", str(nav_dir), "--target_faces", "0"]

    if "nav" in stages:
        required_nav = [nav_dir / f for f in ("collision_mesh.usdc", "navmap.npz", "evaluation_pairs.json", "scene_config.json")]
        if args.skip_existing and all(p.exists() for p in required_nav):
            print(f"[PIPELINE] Skipping Stage 4 nav prep (exists: {nav_dir})", flush=True)
        else:
            _run_step(prep_cmd, cwd=ISAAC_NAV_DIR, with_isaac_venv=True)

    floor_z = _read_floor_z(args.scene) if has_gt else 0.0
    manifest = {
        "scene": args.scene,
        "prior": args.prior,
        "variant": variant,
        "mesh_ply": str(mesh_ply),
        "splats_ply": str(splats_ply),
        "splats_usdc": str(splats_usdc) if splats_usdc.exists() else None,
        "nav_directory": str(nav_dir),
        "floor_z": floor_z,
    }
    manifest_path = out_dir / "simsplat_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    # Stage 5: Isaac Lab Vectorized RL Training (+ optional resume/eval verification)
    if "rl" in stages:
        run_dir = args.run_dir or (out_dir / f"rl_{args.obs_mode}")
        summary_json = args.summary_json or (run_dir / "summary.json")
        rl_cmd = [
            str(ISAAC_PY),
            str(REPO_ROOT / "scripts/train_isaaclab_simsplat.py"),
            "--obs_mode", args.obs_mode,
            "--manifest", str(manifest_path),
            "--num_envs", str(args.num_envs),
            "--iterations", str(args.iterations),
            "--eval_interval", str(args.eval_interval),
            "--save_interval", str(args.save_interval),
            "--renderer_chunk", str(args.renderer_chunk),
            "--seed", str(args.seed),
            "--logger", args.logger,
            "--run_dir", str(run_dir),
            "--summary_json", str(summary_json),
            "--headless",
        ]
        if args.dump_ego_rgb:
            rl_cmd.extend(["--dump_ego_rgb", str(args.dump_ego_rgb)])
        _run_step(rl_cmd, cwd=ISAAC_NAV_DIR, with_isaac_venv=True)
        assert summary_json.exists(), f"Missing RL summary JSON: {summary_json}"

        if args.verify_resume_eval:
            eval_sum = summary_json.with_name(summary_json.stem + "_eval_only.json")
            eval_cmd = [
                str(ISAAC_PY),
                str(REPO_ROOT / "scripts/train_isaaclab_simsplat.py"),
                "--obs_mode", args.obs_mode,
                "--manifest", str(manifest_path),
                "--num_envs", str(args.num_envs),
                "--eval_only",
                "--resume", str(run_dir / "latest.pt"),
                "--run_dir", str(run_dir),
                "--summary_json", str(eval_sum),
                "--headless",
            ]
            _run_step(eval_cmd, cwd=ISAAC_NAV_DIR, with_isaac_venv=True)
            assert eval_sum.exists(), f"Missing resume eval summary JSON: {eval_sum}"

    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--prior", default="da3", choices=["da3", "promptda", "lidar"])
    p.add_argument("--variant", default=None)
    p.add_argument("--obs_mode", default="visual_3dgs", choices=["visual_3dgs", "height_scan", "geometry_only"])
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--eval_interval", type=int, default=5)
    p.add_argument("--save_interval", type=int, default=5)
    p.add_argument("--renderer_chunk", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--logger", default="tensorboard", choices=["tensorboard", "wandb"])
    p.add_argument("--run_dir", type=Path, default=None)
    p.add_argument("--summary_json", type=Path, default=None)
    p.add_argument("--dump_ego_rgb", type=Path, default=None)
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--verify_resume_eval", action="store_true")
    p.add_argument("--only_stages", default=None, help="Comma-separated subset of {a1,a2,a3,nav,rl}")
    args = p.parse_args()
    res = run_pipeline(args)
    print("PIPELINE_COMPLETE:", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
