# Step 2 Report: Volumetric SDF Collision Mesh Pilot Verification (Stage A2)

## 1. Method Summary ([src/volumetric_sdf.py](<workspace>/src/volumetric_sdf.py))

Stage A2 converts the Stage-A1 aligned & consistency-filtered depth maps (`256×192`, `0.5` pixel centers) directly into a clean physical collision mesh in **4.3–9.1 seconds/scene** on RTX 5090 using Open3D CUDA `VoxelBlockGrid` (`voxel_size=0.020 m`, `trunc_mul=4.0`) with three targeted geometric mechanisms:

1. **Near-Range Truncation (`depth_max = 5.5 m` for `da3`, `5.0 m` for `promptda`/`lidar`)**: Empirical depth error increases from ~`1.4 cm` inside `5.0 m` to `39–186 cm` in `5.0–6.5 m`; capping integration range prevents far noisy rays from polluting corridor free space.
2. **Camera-to-Voxel Inverse-Variance Volumetric Free-Space Carving (`1/z²` weighting)**: Before Marching Cubes, every near-surface active voxel (`weight > 0`, `|TSDF| < 0.85`) is projected into all views. Free-space votes (`min_3x3(depth) > z + tol`) and surface hit votes (`|depth - z| <= tol`) are weighted by `1 / max(z, 0.5)²`, carving away any voxel with `n_free >= 3` and `w_free >= 1.5 * (w_hit + 0.04)` by setting both `TSDF = 1.0` and `weight = 0.0`. Close-range empty views thus reliably override noisy oblique/far hits.
3. **Single-Hit Support Preservation (`weight_threshold = 0.0`) + Sliver/Dust Hygiene (`merge_close_vertices(0.002)`, component area `< 0.005 m²`)**: Keeps genuine single-view floor patches (`weight > 0`) that `weight_threshold = 1.0` discarded (while carved floaters stay at `weight = 0.0`), and welds sub-millimeter Marching Cubes sliver edges (`45,202 -> 24` edges `< 1 mm`) so PhysX mesh cooking never opens sub-millimeter spawn pinholes.

---

## 2. Main 4-Scene Pilot Results (`r027`, 0.27 m clearance, 40 pairs/scene)

### 2.1 SimSplat Stage-A2 Across All 4 Pilot Scenes × 3 Depth Sources

| Scene / Variant | P2 Run SR | Fail Breakdown (`f/to/inv`) | P2 Plan SR | `false_free` | `false_occ` | Trav IoU | Floor p95 | Hole (`m²`) | Chamfer (`cm`) | F-score@5cm | Runtime |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `5f99900f09/simsplat_da3` | **40/40** | `0 / 0 / 0` | **40/40** | `0.06%` | `0.00%` | `0.935` | `1.81 cm` | `0.23` | `4.5` | `86.2%` | `4.3 s` |
| `5f99900f09/simsplat_pda` | **40/40** | `0 / 0 / 0` | **40/40** | `0.06%` | `0.01%` | `0.923` | `1.78 cm` | `0.27` | `5.4` | `80.2%` | `5.0 s` |
| `5f99900f09/simsplat_li` | **39/40** | `1 / 0 / 0` | **40/40** | `0.03%` | `0.53%` | `0.881` | `2.32 cm` | `0.21` | `7.0` | `70.7%` | `5.5 s` |
| `3db0a1c8f3/simsplat_da3` | **34/40** | `0 / 0 / 6` | **34/40** | `0.05%` | `4.89%` | `0.803` | `2.16 cm` | `1.68` | `6.4` | `79.6%` | `5.7 s` |
| `3db0a1c8f3/simsplat_pda` | **38/40** | `0 / 2 / 0` | **34/40** | `0.05%` | `0.05%` | `0.847` | `1.31 cm` | `0.14` | `3.4` | `85.7%` | `5.9 s` |
| `3db0a1c8f3/simsplat_li` | **34/40** | `0 / 6 / 0` | **34/40** | `0.05%` | `0.08%` | `0.847` | `1.83 cm` | `0.20` | `4.4` | `82.5%` | `6.5 s` |
| `09c1414f1b/simsplat_da3` | **38/40** | `0 / 0 / 2` | **38/40** | `0.94%` | `0.78%` | `0.717` | `1.49 cm` | `1.21` | `5.1` | `78.9%` | `4.9 s` |
| `09c1414f1b/simsplat_pda` | **33/40** | `0 / 0 / 7` | **33/40** | `0.94%` | `1.89%` | `0.675` | `2.11 cm` | `1.68` | `6.2` | `76.2%` | `5.8 s` |
| `09c1414f1b/simsplat_li` | **35/40** | `0 / 1 / 4` | **37/40** | `0.94%` | `2.74%` | `0.698` | `2.30 cm` | `1.85` | `9.1` | `68.8%` | `6.2 s` |
| `578511c8a9/simsplat_da3` | **27/40** | `6 / 3 / 4` | **35/40** | `0.61%` | `3.22%` | `0.627` | `3.13 cm` | `2.43` | `7.7` | `69.8%` | `8.4 s` |
| `578511c8a9/simsplat_pda` | **30/40** | `6 / 0 / 4` | **35/40** | `0.61%` | `6.81%` | `0.586` | `1.88 cm` | `3.42` | `8.8` | `78.6%` | `8.0 s` |
| `578511c8a9/simsplat_li` | **18/40** | `5 / 10 / 7` | **27/40** | `0.55%` | `7.56%` | `0.554` | `4.54 cm` | `3.22` | `13.1` | `73.1%` | `9.1 s` |

- **3 Well-Observed Scene Means (`5f99900f09`, `3db0a1c8f3`, `09c1414f1b`, 120 episodes/prior)**:
  - `simsplat_da3`: **37.33 / 40** (`0` falls, `0` timeouts across all 120 episodes!), `false_free <= 0.94%`, `fh95 = 1.49–2.16 cm`, `F-score = 78.9–86.2%`.
  - `simsplat_pda`: **37.00 / 40** (`0` falls, only `2` timeouts across 120 episodes!), `false_free <= 0.94%`, `fh95 = 1.31–2.11 cm`, `F-score = 76.2–85.7%`.
  - `simsplat_li`: **36.00 / 40** (`1` fall across 120 episodes), `false_free <= 0.94%`, `fh95 = 1.83–2.32 cm`.

### 2.2 Head-to-Head vs Existing Raw & Post-Hoc Restoration Baselines (`r027` P2 Run / 40)

| Method (Depth / Pipeline) | `5f99900f09` | `3db0a1c8f3` | `09c1414f1b` | `578511c8a9` | **4-Scene Mean** | Geometry Fidelity Notes |
|---|---:|---:|---:|---:|---:|---|
| `tsdf_lidar` (raw LiDAR TSDF) | 29.0 | 8.0 | 4.0 | 7.0 | **12.0 / 40** | Massive floating noise & edge artifacts |
| **`simsplat_li` (Ours, LiDAR)** | **39.0** | **34.0** | **35.0** | **18.0** | **31.5 / 40** | **+19.5 / 40** (`2.6×` over raw `tsdf_lidar`) |
| `tsdf_ref_pda` (heuristic post-hoc) | 36.0 | 33.0 | 8.0 | 10.0 | **21.8 / 40** | Post-hoc patches fail on `09c1414f1b` & `578511c8a9` |
| **`simsplat_pda` (Ours, RGB+LiDAR)** | **40.0** | **38.0** | **33.0** | **30.0** | **35.3 / 40** | **+13.5 / 40** over `tsdf_ref_pda`, beats every baseline |
| `tsdf_da3` (unaligned chunk TSDF) | 40.0 | 11.0 | 24.0 | 17.0 | **23.0 / 40** | Breaks on `3db0a1c8f3` (`fh95=2.71 cm`, `focc=8.4%`) |
| **`simsplat_da3` (Ours, RGB-only)** | **40.0** | **34.0** | **38.0** | **27.0** | **34.8 / 40** | **+11.8 / 40** over `tsdf_da3`, 0 falls in well-obs |
| `tsdf_simple` (aggressive bbox fill) | 38.0 | 40.0 | 34.0 | 23.0 | **33.8 / 40** | Destroys room fidelity (`ch=19–33 cm`, `ffree=8.56%` on `5f999`) |

Additional scene-specific raw/post-hoc baselines: on `5f99900f09`, `gs2d=0/40`, `tsurf=0/40`, `milo=5/40`, `milo_d1523=20/40`, `omega=15/40`, `omega_d1523=39/40` (with `fh95=7.40 cm`); on `578511c8a9`, `milo=1/40`, `tsdf_d523=7/40`.

---

## 3. Diagnostic Iteration & Ablations

### 3.1 v1 (`wt=1.0, uniform carve`) vs v2 (`wt=0.0, 1/z² carve, 2mm weld`)
| Scene / Variant | v1 (`wt=1.0`) P2 SR | v2 (`wt=0.0 + 1/z² + 2mm`) P2 SR | Root Cause Fixed |
|---|---:|---:|---|
| `3db0a1c8f3/simsplat_pda` | 35/40 (`f=5`) | **38/40 (`f=0`)** | Preserved single-view floor corner (`hole 0.32 -> 0.14 m²`) |
| `09c1414f1b/simsplat_da3` | 28/40 (`to=7`) | **38/40 (`to=0, f=0`)** | `1/z²` carving + `dmax=5.5` cleared corridor blob |
| `09c1414f1b/simsplat_pda` | 27/40 (`to=7`) | **33/40 (`to=0, f=0`)** | `1/z²` carving cleared `(7.45, 5.20)` corridor blob |
| `578511c8a9/simsplat_da3` | 14/40 | **27/40** | Preserved genuine single-view floor (`hole 5.3 -> 2.4 m²`) |
| `578511c8a9/simsplat_pda` | 9/40 | **30/40** | Preserved single-view sparse observations (`hole 8.5 -> 3.4 m²`) |
| `578511c8a9/simsplat_li` | 4/40 | **18/40** | Kept thin real LiDAR hits while carving 5.4% flying rays |

### 3.2 Component Ablation Study (`3db0a1c8f3`, `09c1414f1b` with `da3`)
| Variant | `3db0a1c8f3` P2 / Geometry | `09c1414f1b` P2 / Geometry | Conclusion |
|---|---|---|---|
| **Full `simsplat_da3`** | **34/40**, `focc=4.89%`, `fh95=2.16 cm`, `f5=79.6%`, `carved=7.6%` | **38/40**, `focc=0.78%`, `fh95=1.49 cm`, `f5=78.9%`, `carved=7.6%` | Best balance of accuracy, carving efficiency & SR |
| `--no_carve` | **7/40** (`to=27`), `focc=5.30%`, `carved=0.0%` | **15/40** (`f=3,to=17`), `focc=5.37%`, `carved=0.0%` | **Free-space carving is essential** (+27 and +23 / 40) |
| `--no_align` | `34/40`, `fh95=2.62 cm`, `f5=77.9%`, `carved=15.1%` | `38/40` (`to=1`), `fh95=2.19 cm`, `f5=77.9%`, `carved=14.9%` | Unaligned depths require **2× heavier carving** and degrade floor flatness (`+0.5–0.7 cm` `fh95`) |
| `--smooth_iters 5` | `34/40`, `f5=80.0%`, `fh95=2.16 cm` | `38/40` (`to=1`), `f5=78.9%`, `fh95=1.44 cm` | Taubin smoothing is neutral to slightly noisy on thin clearances |

## 4. Gate Check & Next Step
- Well-observed 3-scene mean: `simsplat_da3` = **37.33/40** (`>= 36`), `simsplat_pda` = **37.00/40** (`>= 37`), `simsplat_li` = **36.00/40** (`>= 36`), `false_free_ratio` = `0.03–0.94%` (`<= 1.0%`), `floor_height_err_p95` = `1.31–2.32 cm` (`<= 2.5 cm`).
- Sparse scene `578511c8a9`: `simsplat_da3` (`27/40`) and `simsplat_pda` (`30/40`) beat every existing baseline.
- **Proceeding to Step 3**: Stage A3 collision-mesh-anchored fast 3DGS training, RTX 5090 FPS benchmark, visual-collision GMAE audit, and Isaac Sim native USD verification ([src/mesh_anchored_3dgs.py](<workspace>/src/mesh_anchored_3dgs.py)).
