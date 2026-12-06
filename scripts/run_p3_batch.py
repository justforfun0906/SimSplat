"""Step 5C.1 Evaluator: Frozen P3 Height-Scan Policy Zero-Shot Transfer Benchmark.

Runs `capture_pointgoal_rollouts.py` strictly sequentially across target scenes/variants
with retry safety and explicit `manifest.json` + `invalid_pairs.json` verification,
writing outputs under `unified_real2sim/outputs/p3_eval/` without modifying `isaaclab_rgb_nav/outputs/`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from simsplat.paths import ISAAC_NAV_DIR as NAV_DIR, ISAAC_PY, OUT_ROOT, WORKSPACE_ROOT as ROOT
DEFAULT_CKPT = NAV_DIR / "outputs/p3_height_scan_s0/best_success.pt"

DEFAULT_ITEMS = [
    f"{s}:{v}"
    for s in ["5f99900f09", "578511c8a9", "5942004064", "7831862f02", "9071e139d9", "a8bf42d646"]
    for v in ["simsplat_da3", "simsplat_pda"]
]


def _run_p3_with_retry(cmd: list[str], dest: Path, log_path: Path, timeout_s: int = 360, max_attempts: int = 2):
    """Run P3 rollout subprocess with transient crash/hang retry and output verification."""
    manifest_p = dest / "manifest.json"
    invalid_p = dest / "invalid_pairs.json"
    for attempt in range(1, max_attempts + 1):
        shutil.rmtree(dest, ignore_errors=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(cmd, cwd=NAV_DIR, capture_output=True, text=True, timeout=timeout_s)
            log_path.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
            if proc.returncode == 0 and manifest_p.exists() and invalid_p.exists():
                return
            err_msg = f"rc={proc.returncode}, manifest={manifest_p.exists()}, invalid={invalid_p.exists()}"
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode(errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode(errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            log_path.write_text(f"TIMEOUT after {timeout_s}s\n" + out_s + "\n--- STDERR ---\n" + err_s)
            err_msg = f"timeout after {timeout_s}s"

        if attempt < max_attempts:
            print(f"[P3] Attempt {attempt} failed for {dest.parent.name}/{dest.name} ({err_msg}), retrying...", flush=True)
            time.sleep(5)
        else:
            raise RuntimeError(f"P3 failed after {max_attempts} attempts for {dest}: {err_msg}")


def eval_p3_item(scene: str, variant: str, ckpt: Path) -> dict:
    """Run one scene/variant P3 rollout against GT planner navmap and return counts dict."""
    gt_dir = NAV_DIR / "assets/gt" / scene
    phys_dir = gt_dir / f"navigation_{variant}"
    plan_dir = gt_dir / "navigation_sim"
    pairs_file = gt_dir / "pairs_3_9m.json"
    if not (phys_dir / "navmap.npz").exists():
        raise FileNotFoundError(f"Missing navmap: {phys_dir / 'navmap.npz'}")
    if not pairs_file.exists():
        raise FileNotFoundError(f"Missing pairs file: {pairs_file}")

    dest = OUT_ROOT / "p3_eval" / scene / variant
    dest.parent.mkdir(parents=True, exist_ok=True)
    log_path = dest.parent / f"{variant}.log"

    cmd = [
        str(ISAAC_PY),
        "scripts/capture_pointgoal_rollouts.py",
        "--checkpoint",
        str(ckpt),
        "--output",
        str(dest),
        "--pairs",
        "all",
        "--pairs_file",
        str(pairs_file),
        "--nav_directory",
        str(phys_dir),
        "--plan_directory",
        str(plan_dir),
        "--cross_scene",
        "--timeout_s",
        "60",
        "--headless",
    ]
    _run_p3_with_retry(cmd, dest, log_path)

    episodes = json.loads((dest / "manifest.json").read_text())["episodes"]
    invalid = int(json.loads((dest / "invalid_pairs.json").read_text())["invalid"])
    succ = sum(bool(e["success"]) for e in episodes)
    fall = sum(bool(e["fall"]) and not bool(e["success"]) for e in episodes)
    timeout = len(episodes) - succ - fall
    res = {
        "scene": scene,
        "variant": variant,
        "p3": [succ, fall, timeout, invalid],
        "p3_success": succ,
        "p3_fall": fall,
        "p3_timeout": timeout,
        "p3_invalid": invalid,
        "total_pairs": succ + fall + timeout + invalid,
    }
    print(f"P3 {scene}/{variant:14s}: SR={succ}/{res['total_pairs']} (f={fall}, to={timeout}, inv={invalid})", flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--items", nargs="+", default=DEFAULT_ITEMS, help="List of SCENE:VARIANT pairs")
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--output", type=Path, default=OUT_ROOT / "phase2_p3_metrics.json")
    args = p.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.output.read_text()) if args.output.exists() else {}
    for item in args.items:
        scene, variant = item.split(":", 1)
        rows[f"{scene}/{variant}"] = eval_p3_item(scene, variant, args.ckpt)
        args.output.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
