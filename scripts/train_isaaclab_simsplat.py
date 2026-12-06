"""Isaac Lab Unitree G1 PointGoal RL Trainer supporting SimSplat 3DGS + PhysX Collision."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from simsplat.paths import ISAAC_NAV_DIR

if str(ISAAC_NAV_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_NAV_DIR))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--obs_mode", choices=["visual_3dgs", "height_scan", "geometry_only"], default="visual_3dgs")
parser.add_argument("--splat_ply", type=Path, help="Standard 3DGS PLY asset (required for visual_3dgs unless --manifest sets it)")
parser.add_argument("--nav_directory", type=Path, help="Prepared navigation_* directory (collision_mesh.usdc + navmap.npz)")
parser.add_argument("--floor_z", type=float, default=None, help="Floor Z offset subtracted during nav preparation (auto-read from manifest/gt_scene if omitted)")
parser.add_argument("--manifest", type=Path, help="Optional simsplat_manifest.json filling splat_ply, nav_directory, floor_z")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--iterations", type=int, default=10)
parser.add_argument("--eval_interval", type=int, default=5)
parser.add_argument("--save_interval", type=int, default=5)
parser.add_argument("--renderer_chunk", type=int, default=16)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--logger", choices=["tensorboard", "wandb"], default="tensorboard")
parser.add_argument("--run_dir", type=Path, required=True)
parser.add_argument("--resume", type=Path)
parser.add_argument("--eval_only", action="store_true")
parser.add_argument("--locomotion_backend", choices=["unitree_velocity", "agile"], default="unitree_velocity")
parser.add_argument("--encoder_model", default="facebook/dinov3-vits16-pretrain-lvd1689m")
parser.add_argument("--encoder_revision", default="114c1379950215c8b35dfcd4e90a5c251dde0d32")
parser.add_argument("--dump_ego_rgb", type=Path, help="Save live egocentric 3DGS RGB grid PNG after evaluation")
parser.add_argument("--summary_json", type=Path, help="Write structured RL training/benchmark summary JSON")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.eval_only and not args.resume:
    parser.error("--eval_only requires --resume CHECKPOINT")
if min(args.num_envs, args.iterations, args.eval_interval, args.save_interval, args.renderer_chunk) <= 0:
    parser.error("num_envs, iterations, eval_interval, save_interval, and renderer_chunk must be positive")

launcher = AppLauncher(args)
app = launcher.app

import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from omega_nav.environment import PointGoalEnv, PointGoalEnvCfg
from omega_nav.geometry import sha256
from omega_nav.observations import HeightScanObservation, visual_contract
from omega_nav.training import NavigationRunner, agent_config
from omega_nav.unitree_velocity import configure_robot
from omega_nav.visual_encoder import VisualEncoderCfg
from simsplat.isaac_renderer import SimSplatRendererCfg, SimSplatVisualObservation


def _resolve_inputs() -> tuple[Path, Path | None, float]:
    manifest = json.loads(args.manifest.read_text()) if args.manifest else {}
    nav_dir = args.nav_directory or (Path(manifest["nav_directory"]) if manifest.get("nav_directory") else None)
    if nav_dir is None:
        raise ValueError("--nav_directory (or --manifest with nav_directory) is required")
    nav_dir = nav_dir.resolve()
    splat_ply = args.splat_ply or (Path(manifest["splats_ply"]) if manifest.get("splats_ply") else None)
    if args.obs_mode == "visual_3dgs" and (splat_ply is None or not splat_ply.exists()):
        raise FileNotFoundError(f"Missing --splat_ply for visual_3dgs mode: {splat_ply}")
    floor_z = args.floor_z
    if floor_z is None:
        if "floor_z" in manifest:
            floor_z = float(manifest["floor_z"])
        elif (nav_dir.parent / "gt_scene.json").exists():
            floor_z = float(json.loads((nav_dir.parent / "gt_scene.json").read_text())["floor_level_z_in_source"])
        else:
            floor_z = 0.0
    return nav_dir, (splat_ply.resolve() if splat_ply else None), float(floor_z)


def _file_hashes(root: Path, globs: list[str]) -> dict[str, str]:
    out = {}
    for pat in globs:
        for p in sorted(root.glob(pat)):
            if p.is_file():
                out[str(p.relative_to(root))] = sha256(p)
    return out


def main():
    t0 = time.perf_counter()
    nav_dir, splat_ply, floor_z = _resolve_inputs()

    cfg = PointGoalEnvCfg()
    cfg.locomotion_backend = args.locomotion_backend
    if args.locomotion_backend == "unitree_velocity":
        cfg.low_level_policy = str(ISAAC_NAV_DIR / "assets/unitree_g1_velocity/policy.pt")
        cfg.velocity_limits = (0.4, 0.2, 0.2)
        configure_robot(
            cfg.scene.robot,
            Path(cfg.low_level_policy).with_name("contract.json"),
            ISAAC_NAV_DIR / "assets/unitree_model/G1/29dof/usd/g1_29dof_rev_1_0/g1_29dof_rev_1_0.usd",
        )
    cfg.nav_directory = str(nav_dir)
    cfg.scene.room.spawn.usd_path = str(nav_dir / "collision_mesh.usdc")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.sim.device = args.device

    provider = None
    visual_config = None
    if args.obs_mode == "height_scan":
        provider = HeightScanObservation(device=args.device)
        visual_config = {"kind": "height_scan", "half": provider.half, "spacing": provider.spacing}
        cfg.observation_space = 73 + provider.feature_dim
        cfg.state_space = 85 + provider.feature_dim
    elif args.obs_mode == "visual_3dgs":
        provider = SimSplatVisualObservation(
            renderer_cfg=SimSplatRendererCfg(splat_ply=str(splat_ply), camera_chunk=args.renderer_chunk),
            encoder_cfg=VisualEncoderCfg(model=args.encoder_model, revision=args.encoder_revision),
            device=args.device,
            scene_config=nav_dir / "scene_config.json",
            floor_z=floor_z,
        )
        visual_config = json.loads(json.dumps(provider.config()))
        cfg.observation_space = 73 + provider.feature_dim
        cfg.state_space = 85 + provider.feature_dim

    agent = agent_config(args.logger, provider.feature_dim if provider else 0)
    agent["evaluation_only"] = args.eval_only
    agent["save_interval"] = args.save_interval
    if visual_config:
        agent["visual_config"] = visual_config

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "latest.pt").exists() and args.resume is None:
        raise ValueError(f"Run already exists in {run_dir}; pass --resume or use a fresh --run_dir")

    if args.resume:
        recorded = json.loads((run_dir / "provenance.json").read_text())
        if recorded["collision_sha256"] != sha256(nav_dir / "collision_mesh.ply"):
            raise ValueError("Resume collision mesh differs from original run")
        if recorded["navmap_sha256"] != sha256(nav_dir / "navmap.npz"):
            raise ValueError("Resume navmap differs from original run")
        if recorded["collision_usd_sha256"] != sha256(nav_dir / "collision_mesh.usdc"):
            raise ValueError("Resume collision USD differs from original run")
        if visual_config and recorded.get("splat_ply_sha256") and splat_ply and recorded["splat_ply_sha256"] != sha256(splat_ply):
            raise ValueError("Resume splats.ply differs from original run")
        vis_p = run_dir / "visual_config.json"
        rec_vis = json.loads(vis_p.read_text()) if vis_p.exists() else None
        if visual_contract(rec_vis) != visual_contract(visual_config):
            raise ValueError("Resume visual configuration differs from original run")
        prov_name = "evaluation_provenance.json" if args.eval_only else "resume_provenance.json"
        prefix = "evaluation" if args.eval_only else "resume"
        (run_dir / f"{prefix}_agent_config.json").write_text(json.dumps(agent, indent=2))
        (run_dir / f"{prefix}_env_config.json").write_text(json.dumps(cfg.to_dict(), default=str, indent=2))
    else:
        for fname in ("navmap_config.json", "scene_config.json", "evaluation_pairs.json"):
            shutil.copy2(nav_dir / fname, run_dir / fname)
        (run_dir / "env_config.json").write_text(json.dumps(cfg.to_dict(), default=str, indent=2))
        (run_dir / "agent_config.json").write_text(json.dumps(agent, indent=2))
        if visual_config:
            (run_dir / "visual_config.json").write_text(json.dumps(visual_config, indent=2))
        prov_name = "provenance.json"

    prov = {
        "pipeline": "simsplat_isaaclab_rl",
        "obs_mode": args.obs_mode,
        "simsplat_files": _file_hashes(_REPO, ["simsplat/*.py", "scripts/*.py"]),
        "low_level_sha256": sha256(Path(cfg.low_level_policy)),
        "navmap_sha256": sha256(nav_dir / "navmap.npz"),
        "collision_sha256": sha256(nav_dir / "collision_mesh.ply"),
        "collision_usd_sha256": sha256(nav_dir / "collision_mesh.usdc"),
        "splat_ply_sha256": sha256(splat_ply) if splat_ply else None,
        "floor_z": floor_z,
        "visual_config": visual_config,
    }
    (run_dir / prov_name).write_text(json.dumps(prov, indent=2))

    env = PointGoalEnv(cfg, observation_provider=provider)
    wrapped = RslRlVecEnvWrapper(env)
    runner = NavigationRunner(wrapped, agent, str(run_dir), args.device)
    if args.eval_only:
        runner.logger.init_logging_writer()
        try:
            runner.resume(args.resume)
            runner.evaluate(select_best=False)
        finally:
            runner.logger.stop_logging_writer()
    else:
        runner.train(args.iterations, args.eval_interval, args.resume)

    ego_img_saved = None
    if args.dump_ego_rgb and isinstance(provider, SimSplatVisualObservation):
        saved = provider.save_ego_grid(args.dump_ego_rgb)
        ego_img_saved = str(saved) if saved else None

    eval_files = [p for p in sorted(run_dir.glob("evaluation_[0-9]*.json")) if p.is_file()]
    eval_history = [json.loads(p.read_text()) for p in eval_files]
    last_eval = eval_history[-1].get("summary", {}) if eval_history and isinstance(eval_history[-1], dict) else {}
    summary = {
        "obs_mode": args.obs_mode,
        "eval_only": args.eval_only,
        "nav_directory": str(nav_dir),
        "splat_ply": str(splat_ply) if splat_ply else None,
        "floor_z": floor_z,
        "num_envs": args.num_envs,
        "iterations": args.iterations,
        "wall_seconds": time.perf_counter() - t0,
        "feature_dim": provider.feature_dim if provider else 0,
        "render_calls": getattr(provider, "render_calls", 0),
        "provider_metrics": getattr(provider, "metrics", {}),
        "mean_ppo_fps": float(sum(h["fps"] for h in runner.history) / max(len(runner.history), 1)),
        "last_losses": runner.history[-1]["losses"] if runner.history else {},
        "best_success": None if runner.best_success == -float("inf") else float(runner.best_success),
        "best_spl": None if runner.best_spl == -float("inf") else float(runner.best_spl),
        "last_eval_summary": last_eval,
        "latest_checkpoint": str(run_dir / "latest.pt") if (run_dir / "latest.pt").exists() else None,
        "ego_rgb_grid": ego_img_saved,
    }
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2))
    print("ISAAC_E2E_SUMMARY:", json.dumps(summary), flush=True)

    env.close()
    app.close()


if __name__ == "__main__":
    main()
