"""Centralized environment-overridable path resolution for SimSplat."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(os.environ.get("SIMSPLAT_WORKSPACE", str(REPO_ROOT.parent)))
DATA_ROOT = Path(os.environ.get("SIMSPLAT_DATA_ROOT", str(WORKSPACE_ROOT / "dataset")))
WORK_ROOT = Path(os.environ.get("SIMSPLAT_WORK_ROOT", str(DATA_ROOT / "scannetpp_work")))
OUT_ROOT = Path(os.environ.get("SIMSPLAT_OUTPUT_ROOT", str(WORKSPACE_ROOT / "unified_real2sim/outputs")))
RESULTS_DIR = REPO_ROOT / "results"

ISAAC_NAV_DIR = Path(os.environ.get("SIMSPLAT_ISAAC_NAV_DIR", str(WORKSPACE_ROOT / "isaaclab_rgb_nav")))
GT_ROOT = Path(os.environ.get("SIMSPLAT_GT_ROOT", str(ISAAC_NAV_DIR / "assets/gt")))
GT27_ROOT = Path(os.environ.get("SIMSPLAT_GT27_ROOT", str(ISAAC_NAV_DIR / "assets/gt27")))
OMEGA_DIR = Path(os.environ.get("SIMSPLAT_OMEGA_DIR", str(WORKSPACE_ROOT / "OMeGa")))


def resolve_cuda_home() -> Path:
    if "CUDA_HOME" in os.environ and Path(os.environ["CUDA_HOME"]).exists():
        return Path(os.environ["CUDA_HOME"])
    home_cuda = Path.home() / "cuda-12.8"
    if home_cuda.exists():
        return home_cuda
    return Path("/usr/local/cuda")


def resolve_recon_python() -> Path:
    if "SIMSPLAT_RECON_PYTHON" in os.environ:
        return Path(os.environ["SIMSPLAT_RECON_PYTHON"])
    cand = WORKSPACE_ROOT / ".venv/omega-3.10/bin/python"
    return cand if cand.exists() else Path(sys.executable)


def resolve_isaac_python() -> Path:
    if "SIMSPLAT_ISAAC_PYTHON" in os.environ:
        return Path(os.environ["SIMSPLAT_ISAAC_PYTHON"])
    return ISAAC_NAV_DIR / ".venv/bin/python"


RECON_PY = resolve_recon_python()
ISAAC_PY = resolve_isaac_python()
USD_CONVERTER = ISAAC_NAV_DIR / "tools/convert_3dgs_ply_to_usd.py"


def build_subprocess_env(extra_pythonpaths: list[Path] | None = None, with_isaac_venv: bool = False) -> dict[str, str]:
    """Build clean environment with CUDA_HOME, TORCH_CUDA_ARCH_LIST, and PYTHONPATH."""
    env = os.environ.copy()
    cuda_home = resolve_cuda_home()
    if cuda_home.exists():
        env["CUDA_HOME"] = str(cuda_home)
    path_parts = []
    if with_isaac_venv and ISAAC_PY.parent.exists():
        path_parts.append(str(ISAAC_PY.parent))
    if (cuda_home / "bin").exists():
        path_parts.append(str(cuda_home / "bin"))
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = ":".join(path_parts)
    env.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")

    py_parts = [str(REPO_ROOT)]
    if extra_pythonpaths:
        py_parts.extend(str(p) for p in extra_pythonpaths)
    if OMEGA_DIR.exists():
        py_parts.append(str(OMEGA_DIR))
    if ISAAC_NAV_DIR.exists():
        py_parts.append(str(ISAAC_NAV_DIR))
    if env.get("PYTHONPATH"):
        py_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(dict.fromkeys(py_parts))
    return env
