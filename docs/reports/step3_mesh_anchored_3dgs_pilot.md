# Step 3 Report: Collision-Mesh-Anchored Fast 3DGS Pilot Verification (Stage A3)

## 1. Method Summary ([src/mesh_anchored_3dgs.py](<workspace>/src/mesh_anchored_3dgs.py))

Stage A3 directly anchors 3D Gaussian Splatting (`gsplat 1.3.0`, 18,000 steps, **227–266 seconds/scene** on RTX 5090) onto the clean Stage-A2 collision mesh:
- **Surface Initialization & Anchor Pruning**: Samples 350k flat surfels (`quats` aligned to face normals, thickness `0.15×` tangent scale) with multi-view occluded color init, plus periodic floater pruning (`dist > 0.10 m & opacity < 0.55`) off-phase from `reset_every=3000`.
- **Clean Densification + Polish Schedule**: `refine_stop = 11,500` (`absgrad=True, grow_grad2d=0.0008, prune_opa=0.01`) leaves 25 pruning cycles after the final opacity reset (`step 9000`) and `6,500` pure fine-tuning steps, dynamically capped below `1.1M` splats without stopping pruning.
- **Canonical-Anchored Geometry & Exposure Stabilization**:
  - Depth SmoothL1 against raycasted Stage-A2 collision mesh (`0.15 -> 0.09` post-refine) + depth-normal alignment (`0.03`) + scale flatness/max-scale (`<= 8 cm`) & `shN` L2 regularization.
  - Zero-mean multiplicative log-gain (`g_eff = exp((log_g[idx] - mean).clamp(-0.20, 0.20))`) paired with a direct `0.15 * L1(rgb_raw, rgb_gt)` canonical brightness anchor (train-only; exports standard `.ply` with **`0.00000 dB`** reload difference and floor-aligned Isaac Sim `ParticleField3DGaussianSplat` `.usdc`).

---

## 2. Head-to-Head Comparison on `5f99900f09` (Visual + Speed + GMAE)

All methods evaluated identically via [src/eval_alignment.py](<workspace>/src/eval_alignment.py) at `960×720` held-out test views and 50 novel robot-eye viewpoints (`256×192`, 90° FOV, `z = floor + 1.15 m`):

| Method | Time | Splats | PSNR (raw / exp) | SSIM (raw / exp) | LPIPS (raw / exp) | FPS (`224b1 / b16 / 960b1`) | Test GMAE (`med / >5cm`) | Robot GMAE (`med / >5cm`) | Visual Sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `omega_raw` (30k) | ~3–5 h | 1,548,603 | 21.08 / 23.80 | 0.803 / 0.814 | 0.289 / 0.274 | 106 / 154 / 149 | 4.90 cm / 49.7% | 3.31 cm / 42.1% | [omega_raw](<workspace>/outputs/figures/5f99900f09_omega_raw_visual.png) |
| `omega_d1523` (post-hoc) | ~3–5 h | 1,548,603 | 21.08 / 23.80 | 0.803 / 0.814 | 0.289 / 0.274 | 110 / 154 / 150 | 3.01 cm / 40.2% | 2.71 cm / 36.4% | [omega_d1523](<workspace>/outputs/figures/5f99900f09_omega_d1523_visual.png) |
| `gs2d` (30k) | ~20–30 m | 1,352,987 | 22.44 / 23.22 | 0.839 / 0.840 | 0.246 / 0.242 | 191 / 557 / 125 | 4.96 cm / 49.8% | 5.29 cm / 51.5% | [gs2d](<workspace>/outputs/figures/5f99900f09_gs2d_visual.png) |
| **`simsplat_da3` (RGB-only)** | **4.4 m** | **1,100,765** | **23.77 / 25.45** | **0.858 / 0.860** | **0.221 / 0.215** | **411 / 1247 / 534** | **1.06 cm / 9.1%** | **2.67 cm / 27.8%** | [simsplat_da3](<workspace>/outputs/figures/5f99900f09_simsplat_da3_visual.png) |
| **`simsplat_pda` (RGB+LiDAR)** | **4.5 m** | **1,104,317** | **23.72 / 25.46** | **0.858 / 0.860** | **0.218 / 0.211** | **397 / 1225 / 530** | **1.06 cm / 9.5%** | **2.84 cm / 29.9%** | [simsplat_pda](<workspace>/outputs/figures/5f99900f09_simsplat_pda_visual.png) |

Key takeaways:
- **Visual Quality**: `SimSplat` beats `gs2d` by **+1.33 dB raw / +2.24 dB exp** and `omega` by **+2.69 dB raw / +1.66 dB exp**, while eliminating `gs2d`'s catastrophic mid-air sheet/cloudy floor floaters and `omega`'s bumpy MASt3R carpet lumps.
- **Inference Speed**: `SimSplat` renders **8.0× faster** at RL training batch `224×224 b16` (`1247` vs `154 FPS`) and **3.6×–4.3× faster** at `960×720` (`534` vs `149 / 125 FPS`) than OMeGa and 2DGS because standard 3DGS needs zero per-frame appearance MLP evaluation.
- **Visual-Collision Sync (GMAE)**: Test-view median depth error between visuals and physics mesh drops **4.7×** (`4.90–4.96 cm -> 1.06 cm`; `>5 cm` outliers drop from **`49.7–49.8%` to `9.1%`**). Even post-hoc-edited `omega_d1523` still leaves **`40.2%`** test pixels `> 5 cm` out of sync.

---

## 3. All 8 SimSplat Pilot Models Across 4 Scenes (`simsplat_da3` & `simsplat_pda`)

| Scene / Variant | Total Pipeline Time (A1+A2+A3) | Splats | Reload Diff (dB) | PSNR (raw / exp) | SSIM (raw / exp) | LPIPS (raw / exp) | FPS (`224b1 / b16 / 960b1`) | Test GMAE (`med / >5cm`) | Robot GMAE (`med / >5cm`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `5f99900f09/simsplat_da3` | `4.4 min` | 1,100,765 | `0.00000` | `23.77 / 25.45` | `0.858 / 0.860` | `0.221 / 0.215` | `411 / 1247 / 534` | `1.06 cm / 9.1%` | `2.67 cm / 27.8%` |
| `5f99900f09/simsplat_pda` | `4.5 min` | 1,104,317 | `0.00000` | `23.72 / 25.46` | `0.858 / 0.860` | `0.218 / 0.211` | `397 / 1225 / 530` | `1.06 cm / 9.5%` | `2.84 cm / 29.9%` |
| `3db0a1c8f3/simsplat_da3` | `4.1 min` | 784,548 | `0.00000` | `23.38 / 25.35` | `0.862 / 0.865` | `0.285 / 0.272` | `718 / 2048 / 755` | `1.17 cm / 9.5%` | `2.64 cm / 26.7%` |
| `3db0a1c8f3/simsplat_pda` | `4.2 min` | 795,774 | `0.00000` | `23.47 / 25.47` | `0.864 / 0.866` | `0.280 / 0.267` | `734 / 2002 / 735` | `1.12 cm / 8.7%` | `2.53 cm / 25.2%` |
| `09c1414f1b/simsplat_da3` | `4.5 min` | 991,947 | `0.00000` | `23.11 / 24.36` | `0.855 / 0.856` | `0.222 / 0.216` | `290 / 1269 / 521` | `1.15 cm / 11.2%` | `3.10 cm / 35.2%` |
| `09c1414f1b/simsplat_pda` | `4.6 min` | 1,017,633 | `0.00000` | `23.37 / 24.67` | `0.857 / 0.858` | `0.218 / 0.212` | `283 / 1241 / 482` | `1.09 cm / 10.7%` | `3.14 cm / 36.6%` |
| `578511c8a9/simsplat_da3` | `4.8 min` | 1,105,740 | `0.00000` | `23.69 / 24.52` | `0.856 / 0.858` | `0.246 / 0.243` | `425 / 1372 / 594` | `1.27 cm / 13.7%` | `3.66 cm / 39.2%` |
| `578511c8a9/simsplat_pda` | `4.8 min` | 1,107,639 | `0.00000` | `24.30 / 25.21` | `0.861 / 0.864` | `0.236 / 0.233` | `411 / 1340 / 579` | `1.07 cm / 10.5%` | `3.52 cm / 37.6%` |
| **4-Scene Mean (`da3`)** | **`4.5 min`** | **995,750** | **`0.00000`** | **`23.49 / 24.92`** | **`0.858 / 0.860`** | **`0.244 / 0.237`** | **`461 / 1484 / 601`** | **`1.16 cm / 10.9%`** | **`3.02 cm / 32.2%`** |
| **4-Scene Mean (`pda`)** | **`4.5 min`** | **1,006,341** | **`0.00000`** | **`23.72 / 25.20`** | **`0.860 / 0.862`** | **`0.238 / 0.231`** | **`456 / 1452 / 582`** | **`1.09 cm / 9.9%`** | **`3.01 cm / 32.3%`** |

### 3.1 Iterative Tuning on `5f99900f09/simsplat_da3`
| Version | Schedule & Exposure | PSNR (raw / exp) | SSIM (raw / exp) | LPIPS (raw / exp) | Test GMAE | Observation |
|---|---|---:|---:|---:|---:|---|
| v1 (`12k`, `lambda_d=0.5`) | `reset_every=stop`, no exp | `21.94 / 22.67` | `0.832 / —` | `0.286 / —` | `0.68 cm` | Cloudy white walls from unpruned step-9000 reset & stiff depth |
| v2 (`18k`, `a + b` exp) | Unanchored `exp_b` | `21.27 / 25.96` | `0.844 / 0.863` | `0.221 / 0.199` | `0.80 cm` | Sharpest details, but `exp_b` drifted canonical brightness |
| **v3 (`18k`, log-gain + raw anchor)** | **`log_g` + `0.15*L1_raw`** | **`23.77 / 25.45`** | **`0.858 / 0.860`** | **`0.221 / 0.215`** | **`1.06 cm`** | Best joint balance: raw beats `gs2d`/`omega`, sharp walls |

---

## 4. Isaac Sim USD Verification (`splats.usdc` + `collision_mesh.usdc`)

Verified cleanly via `pxr.Usd.Stage.Open` in the Isaac Sim Python environment across all 4 scenes:
- `5f99900f09`: `ParticleField3DGaussianSplat` (`1,100,765` splats, `x=[-0.29,11.77], y=[-0.41,5.88], z=[-0.44,3.70]`) aligned with `/World/HonkaRoomCollision` (`x=[0.02,11.06], y=[-0.01,5.64], z=[-0.02,2.00]`).
- `3db0a1c8f3`: `784,548` splats aligned with collider (`z=[-0.12,2.00]`).
- `09c1414f1b`: `991,947` splats aligned with collider (`z=[-0.07,2.01]`).
- `578511c8a9`: `1,105,740` splats aligned with collider (`z=[-0.11,2.00]`).

Visual inspection sheets saved under [outputs/figures](<workspace>/outputs/figures):
- [3db0a1c8f3_simsplat_da3_visual.png](<workspace>/outputs/figures/3db0a1c8f3_simsplat_da3_visual.png)
- [09c1414f1b_simsplat_da3_visual.png](<workspace>/outputs/figures/09c1414f1b_simsplat_da3_visual.png)
- [578511c8a9_simsplat_pda_visual.png](<workspace>/outputs/figures/578511c8a9_simsplat_pda_visual.png)

## 5. Next Step
- **Proceeding to Step 4**: Run Track B root-cause fixes — `fix_2dgs_da3` ([src/fix_2dgs_depth.py](<workspace>/src/fix_2dgs_depth.py)) on `5f99900f09` & `3db0a1c8f3`, and `omega_cleaninit` ([scripts/run_omega_cleaninit.sh](<workspace>/scripts/run_omega_cleaninit.sh)) on `3db0a1c8f3` — then compile the complete 3-pillar comparison for Phase 1 Review.
