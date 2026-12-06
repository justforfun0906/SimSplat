# Contributing to SimSplat

Thank you for your interest in contributing to **SimSplat**.

## Development Guidelines
1. Keep reconstruction (`simsplat/depth_align.py`, `simsplat/volumetric_sdf.py`, `simsplat/mesh_anchored_3dgs.py`) decoupled from the simulation runtime bridge (`simsplat/isaac_renderer.py`), avoiding unnecessary cross-dependencies (for example, `isaac_renderer.py` must remain pure NumPy + PyTorch + `gsplat` with no `plyfile` requirement).
2. All workspace/dataset/simulator directories must flow through `simsplat/paths.py` environment overrides — do not hardcode user-specific home paths.
3. Verify code before submitting:
   - Syntax check: `python3 -m py_compile simsplat/*.py scripts/*.py tests/*.py`
   - Unit tests: `python -m unittest -v tests.test_ply_io_and_camera` and `python -m unittest -v tests.test_isaac_renderer`
4. Keep large binaries (`.ply`, `.usdc`, `.pt`, `.npz`) out of Git commits; add reproducible summary metrics under `results/` or `docs/`.
