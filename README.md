# SimSplat

**Decoupled Volumetric Free-Space Carving SDF Collision + Mesh-Anchored 3D Gaussian Splatting for Real-to-Sim Humanoid Reinforcement Learning**

[![Project Page](https://img.shields.io/badge/Project%20Page-SimSplat-0f766e?style=for-the-badge)](https://justforfun0906.github.io/SimSplat/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)
[![Python 3.10 / 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.12-green.svg?style=for-the-badge)](pyproject.toml)
[![NVIDIA Isaac Lab E2E](https://img.shields.io/badge/NVIDIA-Isaac%20Lab%20E2E-76B900.svg?style=for-the-badge)](docs/reports/step6_isaaclab_e2e_integration.md)

**Interactive Videos, Flythroughs & Full Comparison Charts:** **[https://justforfun0906.github.io/SimSplat/](https://justforfun0906.github.io/SimSplat/)**

![SimSplat Overview Teaser](docs/assets/teaser_banner.jpg)

**SimSplat** converts raw indoor RGB or RGB-D captures into **simulation-ready digital twins in `~4.88 min/scene`** on a single RTX 5090 by decoupling **metric PhysX collision geometry** (2 cm GPU TSDF + inverse-variance free-space voxel carving) from **photorealistic, high-throughput visual rendering** (mesh-anchored standard 3DGS + canonical train-time exposure disentanglement), and streams live egocentric observations directly into **NVIDIA Isaac Lab** Unitree G1 29-DoF PPO training (`559–579 FPS` live in-loop, `1,284 FPS` standalone batch-16) with zero third-party `plyfile` dependency inside the simulator runtime.

---

## Demo Gallery: Unitree G1 29-DoF Inside Reconstructed 3DGS Rooms

Full MP4 playback of third-person humanoid navigation + synchronized live chest-camera 3DGS PiP + 3DGS↔Mesh wipe flythroughs are available on the **[Project Page](https://justforfun0906.github.io/SimSplat/)**.

### Live Humanoid Navigation in Photorealistic 3DGS + 2 cm PhysX Collision

| ScanNet++ `5f99900f09` (8.3 m Route, Monocular DA3) | ScanNet++ `9071e139d9` (6.7 m Route, 40/40 P3) | MuSHRoom `honka` (iPhone LiDAR, Zero Tuning) |
| :---: | :---: | :---: |
| ![Unitree G1 navigation in ScanNet++ 5f99900f09](docs/assets/demo_g1_5f99900f09.jpg) | ![Unitree G1 navigation in ScanNet++ 9071e139d9](docs/assets/demo_g1_9071e139d9.jpg) | ![Unitree G1 navigation in MuSHRoom honka](docs/assets/demo_g1_mushroom_honka.jpg) |

### Live Isaac Lab Egocentric Chest-Camera Observations (During Active PPO Loops)

| ScanNet++ `5f99900f09` (16-Env Visual PPO @ `559.31 FPS`) | MuSHRoom `mushroom_honka` (Cross-Dataset @ `579.09 FPS`) |
| :---: | :---: |
| ![Live Unitree G1 16-env ego RGB in ScanNet++ 5f99900f09](docs/assets/ego_rgb_5f99900f09.png) | ![Live Unitree G1 ego RGB in MuSHRoom honka](docs/assets/ego_rgb_mushroom_honka.png) |

---

## Visual Quality & Collision Failure Diagnosis Showcase

### Side-by-Side Comparison vs. Prior Real2Sim Methods (`ScanNet++ 5f99900f09`)

![Baseline visual and depth-alignment comparison](docs/assets/visual_comparison_baselines.jpg)

### Root-Cause Proof: Joint Mesh Deformation Tears Holes vs. Decoupled `1/z²` Free-Space Carving (`3db0a1c8f3`)

![Top-down collision mesh comparison OMeGa Clean-Init vs SimSplat-PDA](docs/assets/collision_carving_ablation.jpg)

### ScanNet++ & Zero-Tuning MuSHRoom Reconstructions (`RGB | 3DGS | Depth Error | 2 cm Collision Normals`)

![ScanNet++ visual and geometric alignment gallery](docs/assets/visual_gallery_scannetpp.jpg)

![MuSHRoom zero-tuning smartphone visual and geometric gallery](docs/assets/visual_gallery_mushroom.jpg)

---

## Architecture Overview

```mermaid
flowchart TD
    I["Inputs: Multi-View RGB + Poses + Monocular/Prompt Depth or iPhone LiDAR"] --> A1["Stage A1: Nearest-Neighbor Undistort + 2nd-Order Disparity Laplacian + Tukey IRLS Scale Align + Multi-View Prune"]
    A1 --> A2["Stage A2: 2 cm GPU VoxelBlockGrid TSDF + 1/z² Free-Space Voxel Carving + 2 mm Weld"]
    A2 --> MESH["PhysX Collision Mesh: collision_mesh.ply / .usdc"]
    A2 --> A3["Stage A3: 350k Mesh-Anchored 3DGS Init + Canonical Exposure + SH/Scale/Anchor Reg"]
    A3 --> SPLAT["Radiance Assets: splats.ply + ParticleField3DGaussianSplat .usdc"]
    MESH --> ISAAC["Isaac Lab Bridge: Ground-Truth Collision + Height/Goal Sensors"]
    SPLAT --> ISAAC
    ISAAC --> RL["Zero-Dependency SimSplat3DGSRenderer (224×224) + Frozen DINOv3 ViT-S/16 + RSL-RL PPO (Unitree G1 29-DoF)"]
```

Why decouple collision and rendering? Controlled root-cause experiments (`omega_cleaninit`, synthetic expected-depth test) demonstrated:
1. Optimizing unstructured mesh vertices via photometric gradients tears twice as many floor holes across low-texture rooms (`1.68 m² -> 3.46 m²`, collapsing navigation from `34/40` to `6/40`).
2. Standard 3DGS expected depth exhibits up to `-5.13 cm` oblique foreshortening bias at `90° FOV` grazing floor angles even at `0.000 cm` geometric error, whereas routing PhysX contact/height queries to the aligned TSDF mesh and RGB observations to mesh-anchored 3DGS preserves both millimeter-accurate physics (`2.12 cm` median 3D surface alignment) and `1,284 FPS` batch-16 visual throughput.

---

## Benchmark Comparison Charts & Verified Results

![ScanNet++ 15-Scene Collision & Geometry Benchmark](docs/assets/chart_scannetpp_collision.png)

![Root-Cause Floor Tearing Proof and Speed-Collision-Visual Pareto Frontier](docs/assets/chart_root_cause_pareto.png)

![Zero-Shot P3 Transfer and MuSHRoom Generalization](docs/assets/chart_p3_and_mushroom.png)

![Live Isaac Lab PPO Throughput and Synthetic Expected-Depth Bias Proof](docs/assets/chart_isaaclab_throughput.png)

### 1. ScanNet++ Full 15-Scene Paired Collision Benchmark (`0.27 m` Humanoid Clearance, 600 Episodes / Method)

| Paired Comparison (`Ours` vs. `Baseline`) | Matched Scenes | `P2 SR (/40)` Ours vs. Base | Mean Diff `[95% Bootstrap CI]` (`Wilcoxon p`) | `Chamfer (cm)` Ours vs. Base | `F-Score@5cm (%)` | `False Free (%)` | `fh95 (cm)` (`p`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `simsplat_da3` vs. `tsdf_da3` | `14` *(excl. `ac48`)* | **`37.43`** vs. `32.36` | **`+5.07`** `[+1.93, +8.86]` (**`0.0180`**) | **`12.4`** vs. `14.7` | **`76.7%`** vs. `71.9%` | `0.72%` vs. `0.20%` | **`2.64`** vs. `3.06` (**`0.0031`**) |
| `simsplat_pda` vs. `tsdf_da3` | `14` *(excl. `ac48`)* | **`37.43`** vs. `32.36` | **`+5.07`** `[+1.64, +9.43]` (**`0.0177`**) | **`11.7`** vs. `14.7` | **`76.7%`** vs. `71.9%` | `0.54%` vs. `0.20%` | **`2.22`** vs. `3.06` (**`0.0031`**) |
| `simsplat_pda` vs. `tsdf_ref_pda` | `15` *(all)* | **`35.47`** vs. `24.47` | **`+11.00`** `[+6.00, +16.20]` (**`0.00136`**) | **`12.6`** vs. `16.5` | **`75.5%`** vs. `68.9%` | `0.50%` vs. `0.13%` | `2.26` vs. `2.15` (`0.135`) |
| `simsplat_pda` vs. `tsdf_lidar` | `15` *(all)* | **`35.47`** vs. `18.20` | **`+17.27`** `[+10.93, +23.73]` (**`0.00146`**) | **`13.7`** vs. `17.4` | **`74.3%`** vs. `67.9%` | `0.50%` vs. `0.06%` | **`2.26`** vs. `3.65` (**`0.00085`**) |
| `simsplat_pda` vs. `tsdf_simple` | `15` *(all)* | **`35.47`** vs. `29.20` | **`+6.27`** `[+2.67, +10.67]` (**`0.00459`**) | **`12.6`** vs. `28.6` | **`75.5%`** vs. `59.7%` | **`0.50%`** vs. `1.99%` | **`2.26`** vs. `3.08` (**`0.00671`**) |

- **15-Scene Visual, Speed & USD Fidelity (`simsplat_da3`, RTX 5090):** `PSNR = 22.84 dB` (`exp = 24.27 dB`), `SSIM = 0.850`, `LPIPS = 0.249`, standalone rendering **`407 FPS`** (`224b1`) / **`1,284 FPS`** (`224b16`) / **`545 FPS`** (`960b1`), **`0.00000 dB`** PLY reload delta (`15/15`), **`4.88 min/scene`** end-to-end (`A1: 10.65 s + A2: 4.28 s + A3: 278.01 s`), and **`15/15`** `ParticleField3DGaussianSplat` USD assets (`99.9994%` XY overlap with collision mesh).

### 2. Zero-Shot Height-Scan RL Transfer (`P3`, 6 Scenes) & MuSHRoom Generalization (Zero Tuning)

| Benchmark | `SimSplat` Result | Baseline Comparison |
| --- | --- | --- |
| **ScanNet++ Zero-Shot `P3` Transfer (6 Scenes × 40)** | **`34.50 / 40` (`86.2%`, `simsplat_pda`)** · **`34.00 / 40` (`85.0%`, `simsplat_da3`)** | Oracle GT: `38.50/40` · `tsdf_simple`: `20.83/40` · `tsdf_da3`: `14.83/40` · `tsdf_ref_pda`: `14.67/40` · `tsdf_lidar`: `14.00/40` |
| **MuSHRoom `honka` (iPhone LiDAR, Zero Tuning)** | **`P2 = 40/40`**, **`P3 = 27/40`**, `ffree = 0.00%`, `fh95 = 1.61 cm`, **`1,461 FPS`** | `raw`: `P2=2/40, P3=1/40` · `denoised`: `P2=5/40, P3=0/40` · `raw_ref_li`: `P2=1/40, P3=1/40` |
| **MuSHRoom `classroom` (iPhone LiDAR, Zero Tuning)** | **`P2 = 36/40`**, **`P3 = 31/40`**, `Chamfer = 5.68 cm`, **`1,560 FPS`** | `raw`: `P2=0/40, P3=1/40` · `denoised`: `P2=0/40, P3=0/40` · `raw_ref_li`: `P2=1/40, P3=0/40` |

### 3. Live Isaac Lab Unitree G1 29-DoF RL Throughput (`results/isaaclab_e2e_test.json`)

| Trial | Scene (`Obs Mode`) | Envs / Iters | Wall Time | `renderer/fps` (Batch Latency) | DINOv3 Latency | GPU Mem Alloc | `PPO FPS` (`steps/s`) | Notes |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Visual RL** | `5f99900f09` (`visual_3dgs`) | `16` / `10` | `358.63 s` | **`559.31 FPS`** (`28.61 ms`) | `6.81 ms` | `1,757 MiB` | **`50.39`** (`90.1%` of `height_scan`) | `1,123` renders; zero falls |
| **Resume Eval** | `5f99900f09` (`eval_only`) | `16` / `eval` | `130.71 s` | **`557.28 FPS`** (`28.71 ms`) | `6.50 ms` | `1,744 MiB` | `N/A` | Provenance + hash verified (`64/64` pairs) |
| **Physics Ceiling** | `5f99900f09` (`height_scan`) | `16` / `5` | `161.31 s` | `N/A` (`dim=98`) | `N/A` | `—` | **`55.91`** | Physics engine bound reference |
| **Cross-Dataset** | `mushroom_honka` (`visual_3dgs`) | `4` / `3` | `528.51 s` | **`579.09 FPS`** (`6.91 ms`) | `4.00 ms` | `885 MiB` | `13.71` | `1,698` renders; zero falls |

---

## Installation & Environment Setup

SimSplat cleanly bridges two Python environments without forcing `plyfile` or `torchmetrics` into your Isaac Lab simulator installation:

1. **Reconstruction environment** (Python 3.10+, e.g. `.venv/omega-3.10`):
   ```bash
   git clone https://github.com/justforfun0906/SimSplat.git simsplat && cd simsplat
   pip install -e .
   ```
   Install `gsplat` with CUDA support (`CUDA_HOME` & `TORCH_CUDA_ARCH_LIST`, e.g. `12.0` for RTX 5090 / Blackwell).

2. **Isaac Lab / RSL-RL environment** (Python 3.12 with `isaaclab`, `gsplat`, `transformers` / `DINOv3`):
   - `simsplat/isaac_renderer.py` uses `load_3dgs_ply_numpy` (pure NumPy binary parser) so `plyfile` is **not** required inside Isaac Lab.
   - Ensure `PYTHONPATH` includes this repository alongside `isaaclab_rgb_nav` (providing `omega_nav`) and `OMeGa`.

### Environment Variables (`simsplat/paths.py`)

| Variable | Purpose | Default Fallback |
| --- | --- | --- |
| `SIMSPLAT_WORKSPACE` | Workspace parent containing datasets/sibling repos | Parent of `simsplat` repo |
| `SIMSPLAT_DATA_ROOT` | Root dataset directory | `<SIMSPLAT_WORKSPACE>/dataset` |
| `SIMSPLAT_WORK_ROOT` | Prepared ScanNet++ work directory | `<SIMSPLAT_DATA_ROOT>/scannetpp_work` |
| `SIMSPLAT_OUTPUT_ROOT` | Reconstruction & training output root | `<SIMSPLAT_WORKSPACE>/unified_real2sim/outputs` |
| `SIMSPLAT_ISAAC_NAV_DIR` | Isaac Lab navigation repo (`omega_nav` + tools) | `<SIMSPLAT_WORKSPACE>/isaaclab_rgb_nav` |
| `SIMSPLAT_GT_ROOT` | Prepared per-scene GT & `navigation_*` assets | `<SIMSPLAT_ISAAC_NAV_DIR>/assets/gt` |
| `SIMSPLAT_GT27_ROOT` | 0.27 m clearance evaluation GT directory | `<SIMSPLAT_ISAAC_NAV_DIR>/assets/gt27` |
| `SIMSPLAT_OMEGA_DIR` | Optional sibling `OMeGa` repo (for clean-init baselines) | `<SIMSPLAT_WORKSPACE>/OMeGa` |
| `SIMSPLAT_RECON_PYTHON` | Python executable for Stages A1–A3 | `<SIMSPLAT_WORKSPACE>/.venv/omega-3.10/bin/python` |
| `SIMSPLAT_ISAAC_PYTHON` | Python executable for Stage `nav` & Isaac Lab RL | `<SIMSPLAT_ISAAC_NAV_DIR>/.venv/bin/python` |
| `CUDA_HOME` / `TORCH_CUDA_ARCH_LIST` | CUDA toolkit path & SM architecture for `gsplat` | `~/cuda-12.8` / `12.0` |

---

## Quickstart CLI Usage

### End-to-End Reconstruction + Isaac Lab RL (`simsplat.pipeline`)

Run all stages (`a1 -> a2 -> a3 -> nav -> rl`) on a scene with one command:

```bash
python -m simsplat.pipeline \
  --scene 5f99900f09 \
  --prior da3 \
  --obs_mode visual_3dgs \
  --num_envs 16 \
  --iterations 10 \
  --eval_interval 5 \
  --save_interval 5 \
  --skip_existing \
  --verify_resume_eval
```

Useful pipeline flags:
- `--prior {da3,promptda,lidar}`: choose monocular RGB (`da3`), lidar-prompted (`promptda`), or raw iPhone LiDAR (`lidar`) depth input.
- `--variant <name>`: override output variant folder name (defaults to `simsplat_<prior>`).
- `--only_stages a1,a2,a3`: run reconstruction stages only (writes `simsplat_manifest.json` linking `splats.ply`, `collision_mesh.ply`, `navigation_*`, and auto-extracted `floor_z`).
- `--dump_ego_rgb <path>` / `--summary_json <path>` / `--run_dir <path>`: save live egocentric camera grid renders and structured PPO metrics.

### Direct Isaac Lab RL Training & Resume Evaluation (`scripts/train_isaaclab_simsplat.py`)

```bash
$SIMSPLAT_ISAAC_PYTHON scripts/train_isaaclab_simsplat.py \
  --manifest "$SIMSPLAT_OUTPUT_ROOT/5f99900f09/simsplat_da3/simsplat_manifest.json" \
  --obs_mode visual_3dgs \
  --num_envs 16 \
  --iterations 10 \
  --renderer_chunk 16 \
  --run_dir "$SIMSPLAT_OUTPUT_ROOT/isaaclab_e2e_test/visual_3dgs_5f999" \
  --dump_ego_rgb "$SIMSPLAT_OUTPUT_ROOT/isaaclab_e2e_test/visual_3dgs_5f999/ego_rgb_grid.png" \
  --summary_json "$SIMSPLAT_OUTPUT_ROOT/isaaclab_e2e_test/visual_3dgs_5f999/summary.json"
```

Verify checkpoint provenance and run held-out `64`-pair closed-loop evaluation from `latest.pt`:

```bash
$SIMSPLAT_ISAAC_PYTHON scripts/train_isaaclab_simsplat.py \
  --manifest "$SIMSPLAT_OUTPUT_ROOT/5f99900f09/simsplat_da3/simsplat_manifest.json" \
  --obs_mode visual_3dgs \
  --num_envs 16 \
  --run_dir "$SIMSPLAT_OUTPUT_ROOT/isaaclab_e2e_test/visual_3dgs_5f999" \
  --resume "$SIMSPLAT_OUTPUT_ROOT/isaaclab_e2e_test/visual_3dgs_5f999/latest.pt" \
  --eval_only
```

To benchmark physics-only throughput (`height_scan` or `geometry_only`), swap `--obs_mode height_scan`.

### Regenerate Figures & Run Unit Tests

```bash
# Regenerate all publication charts and demo galleries from results/*.json
python scripts/generate_figures.py

# Reconstruction environment tests (PLY parser parity vs plyfile, disparity Laplacian, transforms)
python -m unittest -v tests.test_ply_io_and_camera

# Isaac Lab environment tests (zero-plyfile GPU renderer FPS)
$SIMSPLAT_ISAAC_PYTHON -m unittest -v tests.test_isaac_renderer
```

---

## Repository Layout

```text
simsplat/
├── configs/
│   └── default_simsplat.yaml          # Default A1/A2/A3/RL hyperparameters
├── docs/
│   ├── academic_paper.md              # Formal technical paper report
│   ├── method_guide_zh.md             # Comprehensive method guide (Traditional Chinese)
│   ├── assets/                        # Teaser banner, Unitree G1 demos, galleries & charts
│   └── reports/                       # Step 0–6 experimental & E2E verification logs
├── results/                           # Compact benchmark JSONs (ScanNet++, MuSHRoom, P3, E2E)
├── scripts/
│   ├── eval_collision_pilot.py        # P2 collision & geometry benchmark runner
│   ├── eval_depth_alignment.py        # Stage A1 depth error/alignment diagnostics
│   ├── generate_figures.py            # Reproducible English chart & visual gallery generator
│   ├── run_mushroom_generalization.py # MuSHRoom honka/classroom evaluation runner
│   ├── run_omega_cleaninit.sh         # Clean-init joint deformation control runner
│   ├── run_p3_batch.py                # Frozen height-scan P3 zero-shot RL evaluator
│   ├── summarize_phase2.py            # Bootstrap CI & Wilcoxon paired aggregator
│   ├── train_isaaclab_simsplat.py     # Isaac Lab RL training / eval_only entrypoint
│   └── verify_usd_15.py               # USD ParticleField & XY overlap checker
├── simsplat/
│   ├── __init__.py
│   ├── paths.py                       # Centralized env-overridable path & env builder
│   ├── depth_align.py                 # Stage A1: undistort NN, disparity Laplacian, IRLS
│   ├── volumetric_sdf.py              # Stage A2: 2 cm GPU VoxelBlockGrid + 1/z² carving
│   ├── mesh_anchored_3dgs.py          # Stage A3: mesh-anchored 3DGS + canonical exposure
│   ├── eval_alignment.py              # Visual quality, FPS, test/robot GMAE & USD export
│   ├── fix_2dgs_depth.py              # Track B1 repaired 2DGS baseline module
│   ├── isaac_renderer.py              # Zero-plyfile GPU 3DGS renderer & ObservationProvider
│   └── pipeline.py                    # Unified single-CLI orchestrator (A1..RL)
├── tests/
│   ├── test_isaac_renderer.py
│   └── test_ply_io_and_camera.py
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Documentation & Project Page

- **Interactive Project Page (Videos, Flythroughs & Charts):** [https://justforfun0906.github.io/SimSplat/](https://justforfun0906.github.io/SimSplat/)
- **Academic Paper Technical Report:** [docs/academic_paper.md](docs/academic_paper.md)
- **Comprehensive Method Guide (Traditional Chinese):** [docs/method_guide_zh.md](docs/method_guide_zh.md)
- **Isaac Lab E2E Integration Report:** [docs/reports/step6_isaaclab_e2e_integration.md](docs/reports/step6_isaaclab_e2e_integration.md)
- **Development Logs (Steps 0–5):** [docs/reports/](docs/reports)

---

## Citation

If you find **SimSplat** helpful for Real-to-Sim indoor reconstruction or humanoid reinforcement learning, please cite:

```bibtex
@misc{simsplat2026,
  title  = {SimSplat: Decoupled Volumetric Free-Space Carving and Mesh-Anchored 3D Gaussian Splatting for Real-to-Sim Humanoid Reinforcement Learning},
  author = {SimSplat Contributors},
  year   = {2026},
  url    = {https://github.com/justforfun0906/SimSplat},
  note   = {Project Page: https://justforfun0906.github.io/SimSplat/}
}
```

## License

Released under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.
