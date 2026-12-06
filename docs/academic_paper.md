# SimSplat: Decoupled Volumetric Free-Space Carving and Mesh-Anchored 3D Gaussian Splatting for Real-to-Sim Humanoid Reinforcement Learning

**SimSplat Contributors**  
*Technical Report & Benchmark Study (2026)*

---

## Abstract

Training vision-based humanoid navigation policies directly inside reconstructed real-world environments requires both photorealistic high-throughput visual rendering and physically faithful, artifact-free collision geometry tightly aligned to the same metric frame. Prior Real-to-Sim (Real2Sim) pipelines typically suffer from a sharp trade-off: joint mesh-plus-splat deformation methods tear hazardous holes across low-texture floors and bottleneck batched reinforcement learning (RL) rendering throughput (`106–154 FPS`), while naive volumetric fusion of monocular or sensor depth priors introduces floating boundary artifacts and mis-scaled geometry that cause bipedal robots to trip or collide with phantom obstacles—even after heuristic post-hoc mesh repair. We present **SimSplat**, a fast, decoupled three-stage Real2Sim reconstruction and Isaac Lab RL integration framework (~`4.88 min` end-to-end per scene on a single RTX 5090). SimSplat first purifies input depth maps using nearest-neighbor undistortion remapping, a second-order inverse-depth Laplacian edge filter invariant to planar tilts, visibility-verified covisibility graph construction, and Tukey biweight iteratively reweighted least squares (IRLS) per-view scale alignment followed by multi-view free-space consistency pruning (Stage A1). It then reconstructs a `2 cm` GPU Truncated Signed Distance Field (TSDF) collision mesh augmented with inverse-variance ($1/z^2$) ray-based free-space voxel carving, zero-weight threshold floor preservation, `2 mm` boundary vertex welding, and topological speck removal (Stage A2). Finally, SimSplat initializes `350k` oriented Gaussians on the collision mesh and optimizes up to `1.1M` standard 3D Gaussian Splats (`3DGS`) with surface anchor regularization and train-time-only canonical log-gain exposure disentanglement (Stage A3), exporting both standard `.ply` and native Omniverse `ParticleField3DGaussianSplat` `.usdc` assets alongside PhysX `collision_mesh.usdc`. Across all `15` ScanNet++ validation scenes (`600` episodes at `0.27 m` clearance), SimSplat raises closed-loop navigation success to `35.47 / 40` (`88.7%` overall; `37.43 / 40` or `93.6%` across `14` observed scenes excluding one `40.2 m²` uncaptured hall), achieving statistically significant paired Wilcoxon gains over `tsdf_da3` (`+5.07`, $p = 0.0180$), `tsdf_simple` (`+6.27`, $p = 0.0046$), `tsdf_ref_pda` (`+11.00`, $p = 0.0014$), and `tsdf_lidar` (`+17.27`, $p = 0.0015$), while doubling zero-shot RL policy transfer (`86.2%` vs. `37.1%` for `tsdf_da3`). Zero-shot cross-dataset evaluation on MuSHRoom smartphone captures transforms `raw` failure (`0–2/40`) into `40/40` (`honka`) and `36/40` (`classroom`), and live Isaac Lab Unitree G1 29-DoF RL training renders `559–579 FPS` (`1,284 FPS` standalone batch-16), reaching `90.1%` of blind height-scan simulation throughput (`50.39` vs. `55.91` steps/s).

**Keywords:** Real-to-Sim, 3D Gaussian Splatting, Volumetric Free-Space Carving, Humanoid Navigation, Isaac Lab, Reinforcement Learning

---

## 1. Introduction

Reinforcement learning (RL) in simulation has enabled agile bipedal and humanoid locomotion, yet scaling humanoid point-goal navigation to cluttered, geometry-rich real indoor spaces hinges on rapidly converting raw RGB or RGB-D scans into **simulation-ready** digital twins. A usable Real2Sim asset for embodied humanoid RL must simultaneously satisfy three requirements:
1. **Physically faithful collision geometry:** Support surfaces must maintain low floor-height tail error ($< 3\,\text{cm}$) with near-zero false free space and minimal phantom corridor floaters so robots neither fall through uncaptured floor patches nor fail due to spurious obstacles.
2. **Photorealistic, high-FPS egocentric rendering:** On-policy RL engines step dozens of vectorized environments concurrently; the visual renderer must deliver $> 500\text{–}1,000\,\text{FPS}$ at `224×224` with low memory overhead alongside frozen vision backbones such as DINOv3.
3. **Cross-modal geometric alignment & reproducibility:** Visual splats and PhysX triangle colliders must share a verified metric coordinate frame (`< 2.5 cm` 3D surface offset).

Prior approaches fall short across one or more pillars. Post-hoc heuristic restoration filters applied to noisy meshes (`tsdf_simple`, `omega_d1523`) treat surface symptoms without eliminating root geometric causes, failing to generalize across datasets or upstream estimators. Conversely, unified mesh-splat optimization pipelines (`OMeGa`, `MILo`) tie photorealistic gradients directly to unstructured mesh vertices, causing low-texture walls and floors to deform or tear holes, while incurring `1–5 hour` optimization times and sluggish batched rendering (`~154 FPS`).

We conduct a systematic root-cause diagnosis and controlled repair validation, leading to **SimSplat**, a clean, decoupled architecture that separates **discrete volumetric consensus physics** from **surface-anchored continuous radiance optimization**. Rather than forcing photometric losses to sculpt a tetrahedral mesh or blindly patching post-hoc cracks, SimSplat eliminates flying pixels and multi-view scale drift prior to integration, carves transient occluders in $O(1)$ per-ray inverse-variance voxel space, anchors standard 3DGS primitives onto the resulting clean manifold, and integrates directly into NVIDIA Isaac Lab with a zero-dependency NumPy-based 3DGS renderer.

---

## 2. Related Work

**Neural Radiance and Gaussian Splatting.** 3D Gaussian Splatting (`3DGS`, Kerbl et al., 2023) enables real-time differentiable rasterization via anisotropic 3D ellipsoids and Spherical Harmonics (`SH`). Subsequent works align splats closer to surfaces for mesh extraction, including 2D Gaussian Splatting (`2DGS`, Huang et al., 2024) using ray-splat plane intersections, SuGaR (Guédon & Lepetit, 2024), and tightly coupled tetrahedral/surfel frameworks (`OMeGa`, `MILo`). While `2DGS` surfels yield strong geometric normal fidelity, their ray-intersection root solving reduces batched throughput compared to `3DGS` rasterization; conversely, joint mesh deformation (`OMeGa`) suffers from slow optimization and low-texture tearing.

**Volumetric TSDF Fusion and Space Carving.** Classic volumetric signed distance fusion (Curless & Levoy, 1996; KinectFusion, Newcombe et al., 2011) aggregates truncated surface observations into discrete voxel grids. When fed single-view learned depth priors such as Depth Anything / DA3 or sensor-fused Prompt Depth Anything, subtle inter-frame scale inconsistencies (`0.4–1.0%`) and edge interpolation artifacts manifest as floating foreground layers that persist unless explicitly cleared along free-space sightlines.

**Real2Sim Benchmarks and Humanoid RL.** Recent indoor benchmarks including ScanNet++ (Yeshwanth et al., 2023) and MuSHRoom (Ren et al., 2024) pair mobile captures with millimeter-accurate laser scanner ground truth. Simultaneously, GPU-parallel simulators such as Isaac Lab / Orbit (Mittal et al., 2023) paired with RSL-RL PPO (Rudin et al., 2022) and frozen self-supervised encoders (DINOv2 / DINOv3, Oquab et al.) allow training humanoid locomotion and navigation policies at thousands of frames per second. SimSplat bridges this ecosystem by automating `< 5 min` Real2Sim asset creation and runtime 3DGS vision-plus-PhysX RL training.

---

## 3. Methodology

```mermaid
flowchart LR
    S0["Inputs: RGB + Poses + Depth Prior / LiDAR"] --> A1["Stage A1: Undistort NN + 2nd-Order Disparity Laplacian + Tukey IRLS Scale Align + MV Prune"]
    A1 --> A2["Stage A2: 2cm GPU VoxelBlockGrid TSDF + 1/z^2 Free-Space Carving + 2mm Weld"]
    A2 --> MESH["Collider: collision_mesh.ply / .usdc"]
    A2 --> A3["Stage A3: Mesh-Anchored 3DGS + Canonical Exposure + SH/Scale/Hinge Reg"]
    A3 --> SPLAT["Appearance: splats.ply / ParticleField .usdc"]
    MESH --> ISAAC["Stage B: Isaac Lab Unitree G1 PPO + Frozen DINOv3"]
    SPLAT --> ISAAC
```

### 3.1 Stage A1: Disparity-Laplacian Filtering & Covisibility IRLS Scale Alignment

Given RGB frames $\{I_v\}_{v=1}^V$, camera poses $\mathbf{T}_{w \leftarrow c, v} \in SE(3)$, and raw depth maps $D_v^{\text{raw}}$, Stage A1 eliminates geometric corruption before integration:

1. **Pixel-Center & Nearest-Neighbor Remap:** Distorted depth priors (e.g., iPhone LiDAR) are warped onto the undistorted camera intrinsics $\mathbf{K}_{\text{new}}$ strictly via `cv2.INTER_NEAREST` to prohibit interpolating mid-air depths across foreground-background discontinuities, and back-projection enforces exact $+0.5$ pixel centers.
2. **Planar-Invariant 2nd-Order Disparity Laplacian Filter:** Under perspective projection of any planar surface $\mathbf{n}^\top \mathbf{p} = d_0$, inverse depth $\rho(u,v) = D(u,v)^{-1}$ is affine in image pixel coordinates $(u,v)$, yielding identically zero horizontal and vertical discrete second differences. We evaluate:
   $$\mathcal{L}_{\text{disp}}(u,v) = D(u,v)\,\max\Big(\big|\rho(u-1,v) - 2\rho(u,v) + \rho(u+1,v)\big|,\; \big|\rho(u,v-1) - 2\rho(u,v) + \rho(u,v+1)\big|\Big)$$
   Pixels exceeding $\tau_{\text{lap}} = 0.04$, adjacent to interior invalid holes, or violating a 4-neighbor relative jump guard ($\tau_{\text{cliff}} = 0.18$) are masked.
3. **Visibility-Verified Covisibility & Tukey Biweight IRLS:** Sampling a $16\times 12$ grid per view, we establish up to $14$ mutually visible neighbors ($\cos\theta > 0.20$, depth discrepancy within $\max(0.08\,\text{m}, 0.05\,z)$). Per-frame multiplicative scales $\{s_v\}$ minimize a zero-mean log-scale anchored Tukey biweight IRLS loss ($6$ iterations, biweight threshold $c$ annealed $0.06 \to 0.04$) over cross-view depth reprojection residuals $r_{i\to j} = D_{j}(u_j, v_j) - z_{j \leftarrow i}$.
4. **Multi-View Free-Space Pruning:** Each aligned pixel is projected into its covisible neighbors; pixels observed strictly in front of neighboring confirmed surfaces by more than $\max(0.06\,\text{m}, 0.04\,z)$ without covisible confirmation within $\max(0.03\,\text{m}, 0.025\,z)$ are discarded.

### 3.2 Stage A2: Inverse-Variance Volumetric Free-Space Carving

Cleaned aligned depths are fused into a `2 cm` GPU `VoxelBlockGrid` TSDF (truncation $4 \times 0.02 = 0.08\,\text{m}$, $d_{\max} = 5.5\,\text{m}$ for DA3, $5.0\,\text{m}$ for PromptDA/LiDAR). Even cleaned depth maps can leave isolated surface voxels inside traversed corridors due to partial occlusions. For every active block voxel center $\mathbf{x}_g$ whose voxel grid weight $W_{\text{occ}}(\mathbf{x}_g) > 0$, we project $\mathbf{x}_g$ into all views $v$ and accumulate inverse-variance free-space evidence whenever $0.2\,\text{m} < z_v(\mathbf{x}_g) < D_v^{\text{aligned}}(u_v, v_v) - \delta_{\text{bias}}$ ($\delta_{\text{bias}} = 0.04\,\text{m}$):
$$N_{\text{free}}(\mathbf{x}_g) = \sum_v \mathbb{I}_{\text{free}, v}(\mathbf{x}_g), \qquad W_{\text{free}}(\mathbf{x}_g) = \sum_v \frac{\mathbb{I}_{\text{free}, v}(\mathbf{x}_g)}{\max(z_v(\mathbf{x}_g), 0.3)^2}$$
Any voxel satisfying $N_{\text{free}}(\mathbf{x}_g) \ge 3$ and $W_{\text{free}}(\mathbf{x}_g) / (W_{\text{occ}}(\mathbf{x}_g) + 0.5) > 1.5$ is explicitly reset to empty space (`tsdf = +1.0`, `weight = 0.0`). Because noise is suppressed prior to extraction, Marching Cubes extracts triangles at `weight_threshold = 0.0`—retaining legitimate single-view periphery floor regions—followed by `2 mm` chunk-boundary vertex welding and topological pruning of disconnected components with surface area $< 0.005\,\text{m}^2$.

### 3.3 Stage A3: Mesh-Anchored 3DGS & Exposure Disentanglement

We initialize $350{,}000$ 3D Gaussians distributed proportionally by triangle area across the Stage A2 collision mesh, assign per-triangle quaternion orientations aligning local $+Z$ onto outward face normals, initialize thin disc scales tangential to the mesh, and optimize for `18,000` iterations (densification stopped at `11,500`, soft cap at `1.1M` splats, `absgrad=True`, `grow_grad2d=0.0008`). During training ($t \ge 1000$), each training image $k$ uses a zero-mean constrained multiplicative gain $\mathbf{g}_k = \exp(\text{clamp}(\boldsymbol{\delta}_k - \bar{\boldsymbol{\delta}}, -0.20, 0.20))$ to absorb camera auto-exposure swings without baking luminance floaters into geometry:
$$\mathcal{L} = 0.8\,\mathcal{L}_1(I_k^{\text{adj}}, I_k^{\text{gt}}) + 0.2\,(1 - \text{SSIM}(I_k^{\text{pred}}, I_k^{\text{gt}})) + 0.15\,\mathcal{L}_1(I_k^{\text{raw}}, I_k^{\text{gt}}) + 0.05\,\|\boldsymbol{\delta}_k\|_2^2 + \mathcal{L}_{\text{geom}}$$
where $\mathcal{L}_{\text{geom}}$ combines smooth-$L_1$ expected-depth supervision against raycasted Stage A2 mesh depths ($\lambda_d = 0.15 \to 0.09$), cosine surface normal alignment ($\lambda_n = 0.03$), flatness ($\lambda_{\text{flat}} = 0.05$), max-scale hinge above $0.08\,\text{m}$ ($\lambda_s = 0.05$), SH decay ($\lambda_{\text{sh}} = 0.01$), periodic pruning of low-opacity floaters (`opa < 0.55`, `dist > 0.06 m`), and a bounded 3D surface anchor hinge against pre-sampled mesh points $\mathcal{P}_{\text{mesh}}$:
$$\mathcal{L}_{\text{anchor}} = \lambda_{\text{anc}} \cdot \frac{1}{N} \sum_{i=1}^N \min\!\Big(\max\big(0, \|\boldsymbol{\mu}_i - \text{NN}_{\mathcal{P}_{\text{mesh}}}(\boldsymbol{\mu}_i)\|_2 - 0.015\big),\; 0.12\Big)^2, \quad \lambda_{\text{anc}} = 2.0$$
Clamping at $0.12\,\text{m}$ prevents dragging genuinely unmeshed upper-window/sky regions onto interior walls. Upon completion, the temporary exposure layer is discarded and outputs are serialized to standard 3DGS `.ply` and floor-shifted Omniverse `ParticleField3DGaussianSplat` `.usdc`.

### 3.4 Stage B: Zero-Dependency Isaac Lab Bridge

In `simsplat/isaac_renderer.py`, we replace `plyfile` with an exact little-endian NumPy binary header/buffer parser (verified $0.0$ max elementwise discrepancy) compatible directly inside Isaac Lab's Python 3.12 simulation runtime. A shared `SimSplat3DGSRenderer` pre-activates Gaussian scales, opacities, and SH coefficients on GPU, transforming batched Unitree G1 `torso_link` optical mounts (`+0.12 m` forward, `+0.22 m` up) via $\mathbf{T}_{\text{splat}\to\text{isaac}} = \mathbf{T}_{\omega\to\text{isaac}}\,\mathbf{T}(0, 0, -z_{\text{floor}})$ to feed frozen `DINOv3 ViT-S/16` embeddings (`384`-dim) into RSL-RL PPO alongside `collision_mesh.usdc` PhysX collision physics.

---

## 4. Experimental Setup

- **Datasets & Protocols:**
  - **ScanNet++ Validation Set (`15` scenes):** Full horizontal benchmark across all `15` scenes (`09c1414f1b`, `1ada7a0617`, `21d970d8de`, `27dd4da69e`, `3db0a1c8f3`, `578511c8a9`, `5942004064`, `5f99900f09`, `7831862f02`, `9071e139d9`, `99fa5c25e1`, `a8bf42d646`, `ac48a9b736`, `bde1e479ad`, `c5439f4607`) using both `da3` and `promptda` (`30` meshes, `1,200` `P2` collision episodes at `0.27 m` clearance).
  - **Zero-Shot Height-Scan RL Transfer (`P3`, `6` scenes):** Frozen policy `best_success.pt` trained on GT height scans evaluated without fine-tuning on reconstructed collision navmaps across `6` scenes (`240` episodes per method).
  - **MuSHRoom Cross-Dataset Generalization (`2` rooms):** Real iPhone RGB-D captures (`738×994`, variable focus $\sigma_{f}\approx 1.7\text{–}2.1\,\text{px}$ canonicalized via `cv2.INTER_NEAREST` remap and orthonormalized `icp_iphone.json` alignment) on `honka` (`301` train / `33` test) and `classroom` (`320` train / `79` test) using identical hyperparameters (`simsplat_li`).
- **Statistical Testing:** Paired baseline comparisons use exact common finite scene subsets ($N=15$, $N=14$, or baseline-available subsets), `10,000`-resample paired bootstrap `95%` confidence intervals, and two-sided Wilcoxon signed-rank tests.

---

## 5. Quantitative Results

### 5.1 ScanNet++ Full 15-Scene Collision & Geometry Benchmark (`r027`, 0.27 m Clearance)

| Paired Comparison (`Ours` vs. `Baseline`) | Matched Scenes ($N$) | `P2 Run SR (/40)` Ours vs. Base | Mean Diff `[95% Bootstrap CI]` (`Wilcoxon p`) | `Chamfer (cm)` Ours vs. Base (`p`) | `F-Score@5cm (%)` Ours vs. Base | `False Free (%)` Ours vs. Base | `fh95 (cm)` Ours vs. Base (`p`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `simsplat_da3` vs. `tsdf_da3` | `14` *(excl. `ac48`)* | **`37.43`** vs. `32.36` | **`+5.07`** `[+1.93, +8.86]` (**`0.0180`**) | `12.4` vs. `14.7` (`0.358`) | **`76.7`** vs. `71.9` | `0.72` vs. `0.20` | **`2.64`** vs. `3.06` (**`0.0031`**) |
| `simsplat_pda` vs. `tsdf_da3` | `14` *(excl. `ac48`)* | **`37.43`** vs. `32.36` | **`+5.07`** `[+1.64, +9.43]` (**`0.0177`**) | **`11.7`** vs. `14.7` (`0.391`) | **`76.7`** vs. `71.9` | `0.54` vs. `0.20` | **`2.22`** vs. `3.06` (**`0.0031`**) |
| `simsplat_da3` vs. `tsdf_da3_ref_da3` | `14` | **`37.43`** vs. `32.86` | **`+4.57`** `[+0.86, +9.07]` (`0.0726`) | `—` | `—` | `—` | `2.64` vs. `2.09` (`0.0295`) |
| `simsplat_da3` vs. `tsdf_ref_pda` | `15` *(all)* | **`35.47`** vs. `24.47` | **`+11.00`** `[+5.67, +16.60]` (**`0.00150`**) | **`13.2`** vs. `16.5` (**`0.0103`**) | **`75.5`** vs. `68.9` | `0.67` vs. `0.13` | `2.98` vs. `2.15` (`0.0151`) |
| `simsplat_pda` vs. `tsdf_ref_pda` | `15` *(all)* | **`35.47`** vs. `24.47` | **`+11.00`** `[+6.00, +16.20]` (**`0.00136`**) | **`12.6`** vs. `16.5` (**`6.1e-5`**) | **`75.5`** vs. `68.9` | `0.50` vs. `0.13` | `2.26` vs. `2.15` (`0.135`) |
| `simsplat_da3` vs. `tsdf_lidar` | `15` *(all)* | **`35.47`** vs. `18.20` | **`+17.27`** `[+10.73, +23.93]` (**`0.00147`**) | **`14.2`** vs. `17.4` *(N=13, `0.057`)* | **`74.3`** vs. `67.9` | `0.67` vs. `0.06` | **`2.98`** vs. `3.65` (`0.0637`) |
| `simsplat_pda` vs. `tsdf_lidar` | `15` *(all)* | **`35.47`** vs. `18.20` | **`+17.27`** `[+10.93, +23.73]` (**`0.00146`**) | **`13.7`** vs. `17.4` *(N=13, **`0.00049`**)* | **`74.3`** vs. `67.9` | `0.50` vs. `0.06` | **`2.26`** vs. `3.65` (**`0.00085`**) |
| `simsplat_da3` vs. `tsdf_d523` | `15` *(all)* | **`35.47`** vs. `19.93` | **`+15.53`** `[+8.87, +22.53]` (**`0.00097`**) | `—` | `—` | `—` | `2.98` vs. `2.70` (`0.489`) |
| `simsplat_da3` vs. `tsdf_simple` | `15` *(all)* | **`35.47`** vs. `29.20` | **`+6.27`** `[+2.47, +10.80]` (**`0.0120`**) | **`13.2`** vs. `28.6` (**`0.00671`**) | **`75.5`** vs. `59.7` | **`0.67`** vs. `1.99` | **`2.98`** vs. `3.08` (`0.561`) |
| `simsplat_pda` vs. `tsdf_simple` | `15` *(all)* | **`35.47`** vs. `29.20` | **`+6.27`** `[+2.67, +10.67]` (**`0.00459`**) | **`12.6`** vs. `28.6` (**`0.00061`**) | **`75.5`** vs. `59.7` | **`0.50`** vs. `1.99` | **`2.26`** vs. `3.08` (**`0.00671`**) |
| `simsplat_pda` vs. `milo` | `4` *(subset)* | **`29.50`** vs. `1.75` | `+27.75` `[+14.75, +37.00]` (`0.125`) | **`8.2`** vs. `18.6` *(N=3)* | **`76.5`** vs. `40.1` | `0.21` vs. `0.14` | **`2.01`** vs. `25.66` |
| `simsplat_da3` vs. `gs2d` | `2` *(subset)* | **`24.00`** vs. `0.00` | `+24.00` `[+8.00, +40.00]` (`0.50`) | **`14.2`** vs. `28.1` | **`72.9`** vs. `26.2` | `0.05` vs. `0.00` | **`4.77`** vs. `33.10` |
| `simsplat_da3` vs. `tsurf` | `2` *(subset)* | **`40.00`** vs. `0.00` | `+40.00` `[+40.00, +40.00]` (`0.50`) | `—` | `—` | `—` | **`1.67`** vs. `21.04` |

Excluding `ac48a9b736` (which lacks camera observation over `~40.2 m²` of floor area, where `SimSplat` achieves `8/40` vs. `3–4/40` for TSDF baselines and `0/40` for `gs2d/milo`), `SimSplat` achieves `37.43 / 40` (`93.6%`) across `14` scenes with only `6–7` total falls across `560` rollouts.

### 5.2 Controlled Root-Cause Trials (`5f99900f09` & `3db0a1c8f3`)

| Scene | Variant | Total Time | `P2 SR (/40)` (`plan`) | `Chamfer` / `F@5cm` | `hole (m²)` / `focc` | `PSNR / exp` | `SSIM` / `LPIPS` | `FPS (224b1 / b16 / 960b1)` | `GMAE (test / rob)` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `5f99900f09` | `omega` raw (`30k`) | `~3–5 h` | `15/40` (`40/40`) | `25.1 cm` / `62.9%` | `0.31` / `1.24%` | `21.08 / 23.80` | `0.803` / `0.289` | `106 / 154 / 149` | `4.90 / 3.31 cm` |
| | `omega_d1523` (post-hoc) | `~3–5 h+` | `39/40` (`40/40`) | `6.7 cm` / `67.5%` | `0.08` / `—` | `21.08 / 23.80` | `0.803` / `0.289` | `106 / 154 / 149` | `3.01 / 2.71 cm` |
| | `gs2d` raw (`30k`) | `~20 m` | `0/40` (`35/40`) | `15.9 cm` / `34.7%` | `1.97` / `20.15%` | `22.44 / 23.22` | `0.839` / `0.246` | `191 / 557 / 125` | `4.96 / 5.29 cm` |
| | `fix_2dgs_da3` (Track B1) | `4.82 m` | `39/40` (`40/40`) | **`4.2 cm` / `86.8%`** | `0.42` / `0.12%` | **`23.82`** / `24.72` | **`0.858`** / `0.236` | `227 / 661 / 152` | **`1.00 / 1.09 cm`** |
| | **`simsplat_da3` (Ours)** | `4.88 m` | **`40/40`** (`40/40`) | `4.5 cm` / `86.2%` | **`0.23` / `0.00%`** | `23.63` / **`25.36`** | `0.857` / **`0.225`** | **`412 / 1259 / 537`** | `1.08 / 2.69 cm` |
| `3db0a1c8f3` | `omega_raw` (`30k`) | `~3–5 h` | `19/40` | `—` | `—` | `19.45 / 22.32` | `0.777` / `0.367` | `106 / 110 / 127` | `2.19 / 1.95 cm` |
| | `omega_cleaninit` (Track B2) | `71.35 m` | **`6/40`** (`26/40`) | `6.3 cm` / `84.0%` | **`3.46` / `16.71%`** | `20.08 / 23.92` | `0.814` / `0.331` | `118 / 119 / 134` | `0.39 / 0.57 cm` |
| | `fix_2dgs_da3` (Track B1) | `4.26 m` | `33/40` (`34/40`) | `6.0 cm` / `84.1%` | `1.77` / `5.13%` | **`23.46`** / `24.77` | **`0.862`** / `0.287` | `332 / 823 / 182` | **`0.84 / 1.11 cm`** |
| | **`simsplat_da3` (Ours)** | `4.54 m` | `34/40` (`34/40`) | `6.4 cm` / `79.6%` | `1.68` / `4.89%` | `23.30` / **`25.30`** | `0.861` / **`0.284`** | **`716 / 1980 / 739`** | `1.25 / 2.73 cm` |
| | **`simsplat_pda` (Ours)** | `~4.2 m` | **`38/40`** (`34/40`) | **`3.4 cm` / `85.7%`** | **`0.14` / `0.05%`** | `23.47` / **`25.47`** | **`0.864` / `0.280`** | **`734 / 2002 / 735`** | `1.12 / 2.53 cm` |

Initializing `OMeGa` directly on Stage A2's clean `34/40` mesh (`omega_cleaninit`) doubled floor hole area (`1.68 -> 3.46 m²`) and false occupancy (`4.89% -> 16.71%`), collapsing `P2` to `6/40` in `71.35 min`—proving joint unstructured mesh deformation is the primary geometric failure mechanism. Repairing 2DGS depth remapping and disabling `absgrad` (`fix_2dgs_da3`) rescued collision (`39/40`), but ray-surfel root solving limits batch-16 FPS (`661–823 FPS`) relative to SimSplat (`1,259–2,002 FPS`, `2–4×` faster).

### 5.3 Full 15-Scene Visual Quality, Speed, Alignment & USD Summary (`simsplat_da3`)

Across all `15` ScanNet++ validation scenes (`simsplat_da3`, pure RGB prior):
- **Visual Quality (`960×720` held-out):** Mean `PSNR = 22.84 dB` (`exp = 24.27 dB`, up to `25.77 / 26.48 dB` on `c5439f4607`), `SSIM = 0.850` (`exp = 0.854`), `LPIPS = 0.249` (`exp = 0.240`).
- **Rendering Speed (RTX 5090):** Mean `407 FPS` (`224×224` b1), **`1,284 FPS`** (`224×224` b16, up to `1,980 FPS`), and `545 FPS` (`960×720` b1), using `1,000,758` splats on average.
- **Alignment, Runtime & USD Fidelity:** `0.00000 dB` PLY reload diff (`15/15`), held-out `test_GMAE` mean `1.34 cm` (scene median `1.32 cm`), direct 3D `splat_mesh_dist` mean `2.12 cm` (`>5 cm` only `2.97%`), end-to-end runtime **`4.88 min/scene`** (`A1: 10.65 s`, `A2: 4.28 s`, `A3: 278.01 s`), and **`15/15`** `splats.usdc` assets containing valid `ParticleField3DGaussianSplat` prims (`64.9 MB` mean) with `99.9994%` (`min 99.9925%`) XY footprint overlap against `collision_mesh.usdc`.

### 5.4 Zero-Shot Height-Scan RL Transfer (`P3`, `6` Scenes × `40` Episodes)

| Method | `5f99900f09` | `578511c8a9` | `5942004064` | `7831862f02` | `9071e139d9` | `a8bf42d646` | **6-Scene Mean** (`SR%`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gt` (Oracle Simulator) | `39` | `39` | `38` | `38` | `40` | `37` | `38.50 / 40` (`96.2%`) |
| **`simsplat_pda` (Ours)** | **`39`** | **`21`** | **`39`** | **`37`** | **`40`** | **`31`** | **`34.50 / 40` (`86.2%`)** |
| **`simsplat_da3` (Ours)** | **`39`** | **`20`** | **`39`** | **`37`** | **`40`** | `29` | **`34.00 / 40` (`85.0%`)** |
| `tsdf_simple` | `35` | `15` | `1` | `28` | `33` | `13` | `20.83 / 40` (`52.1%`) |
| `tsdf_d523` | `29` | `15` | `4` | `1` | `40` | `13` | `17.00 / 40` (`42.5%`) |
| `tsdf_da3` | `32` | `16` | `5` | `1` | `29` | `6` | `14.83 / 40` (`37.1%`) |
| `tsdf_ref_pda` | `34` | `0` | `3` | `7` | `33` | `11` | `14.67 / 40` (`36.7%`) |
| `tsdf_lidar` | `33` | `5` | `6` | `6` | `28` | `6` | `14.00 / 40` (`35.0%`) |

### 5.5 MuSHRoom Cross-Dataset Generalization (`honka` & `classroom`, Smartphone LiDAR)

| Room | Method | `P2` (`succ/fall/inv`) | `P3` (`succ/fall/inv`) | `Chamfer` (`cm`) | `F@5cm` | `ffree` | `fh95` (`cm`) | Visual (`PSNR / exp`, `FPS b16`, `test_GMAE`, `3Ddist`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `honka` | `gt` | `36` | `32` | `—` | `—` | `—` | `—` | `—` |
| | **`simsplat_li` (Ours)** | **`40/0/0`** | **`27/2/4`** | `10.84` | `80.3%` | **`0.00%`** | `1.61` | `21.93/24.01 dB`, **`1,461 FPS`**, `1.15 cm`, `1.91 cm` |
| | `denoised` / `raw` | `5/11/23` / `2/11/23` | `0/5/35` / `1/4/35` | `2.87` / `3.39` | `85.5%` / `80.2%` | `0.00%` | `0.62` / `9.11` | `—` |
| | `raw_ref_li` | `1/14/24` | `1/4/35` | `3.22` | `82.9%` | `0.00%` | `0.91` | `—` |
| `classroom` | `gt` | `37` | `37` | `—` | `—` | `—` | `—` | `—` |
| | **`simsplat_li` (Ours)** | **`36/1/3`** | **`31/1/8`** | **`5.68`** | **`72.8%`** | `1.89%` | `2.93` | `20.96/21.69 dB`, **`1,560 FPS`**, `1.77 cm`, `2.53 cm` |
| | `denoised` / `raw` | `0/6/32` / `0/6/32` | `0/1/39` / `1/0/39` | `6.03` / `6.36` | `72.6%` / `69.2%` | `0.00%` | `1.77` / `12.23` | `—` |
| | `raw_ref_li` | `1/5/32` | `0/1/39` | `6.56` | `69.5%` | `0.00%` | `9.08` | `—` |

---

## 6. Ablation Studies & Synthetic Expected-Depth Analysis

- **Stage A1 Depth Purification (`5f99900f09/da3`):** Stage A1 lowers depth MAE from `8.85 cm -> 3.16 cm`, cuts `> 25 cm` outliers from `5.61% -> 1.00%`, lifts $\delta < 2\,\text{cm}$ inliers from `77.7% -> 86.7%`, and compresses inter-view height spread (`> 5 cm`) from `34.82% -> 4.25%`.
- **Stage A2 Free-Space Carving & Alignment Ablations:** Disabling ray carving (`--no_carve`) drops `P2` from `34/40 -> 7/40` on `3db0a1c8f3` and `38/40 -> 15/40` on `09c1414f1b`. Disabling Stage A1 alignment (`--no_align`) forces nearly $2\times$ excessive carving (`7.6% -> 15.1%`) and degrades `fh95` (`2.16 -> 2.62 cm`, `1.49 -> 2.19 cm`).
- **Stage A3 Surface Anchor & Synthetic 3DGS Expected-Depth Bias Proof:** Raising 3D surface anchor weight heavily ($\lambda_{\text{anc}} = 400$, deadzone `4 mm`, scale cap `3 cm`) pulls all splats within `1.13 cm` median 3D mesh distance (`0.14% > 5 cm`), yet drops raw PSNR by `-1.04 dB` (`23.77 -> 22.73 dB`) while still reporting `robot_GMAE = 2.43 cm` (`(ED - d_mesh)` 10th–90th percentiles `[-10.73, -0.25] cm`). Evaluating `500,000` zero-error (`0.000 cm`) co-planar disks on the exact mesh surface across `90° FOV` robot views reveals why: at disc radius $r \in \{0.5, 1.5, 3.0\}\,\text{cm}$, standard 3DGS Expected Depth exhibits `-0.31 / -1.45 / -5.13 cm` oblique foreshortening (near-side center weights $\sum w_i z_{\text{center},i}$ occlude exact ray intersections), whereas 2DGS ray-plane median depth stays `-0.37 / -0.97 / -0.24 cm`. Keeping Attempt 1 regularization preserves PSNR (`23.63 dB`), `1,284 FPS` speed, and `2.12 cm` 3D surface fidelity while routing collision and height sensors through the aligned TSDF mesh.

---

## 7. End-to-End Isaac Lab Visual RL Integration Benchmark

We benchmarked our zero-dependency Isaac Lab pipeline (`simsplat.pipeline` + `train_isaaclab_simsplat.py`) on Unitree G1 29-DoF navigation across three live sequential trials:

| E2E Trial | Scene & Assets | Envs / Iters | Wall Time | Renderer FPS (`Latency`) | DINOv3 Latency | Peak Allocated GPU Mem | PPO Throughput (`steps/s`) | Key Verification |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Test 1 (`visual_3dgs` + `resume`)** | `5f99900f09` (`simsplat_da3`, `floor_z=0.1776 m`) | `16` / `10` | `358.63 s` | **`559.31 FPS`** (`28.61 ms`) | `6.81 ms` | `1,757 MiB` | **`50.39`** (`90.1%` of `height_scan`) | `1,123` render calls; `eval_only` resume `130.71 s` (`557.28 FPS`, `64/64` pairs) |
| **Test 2 (`height_scan` baseline)** | `5f99900f09` (`height_scan`) | `16` / `5` | `161.31 s` | `N/A` (`dim=98`) | `N/A` | `—` | **`55.91`** | Physics-bound ceiling reference |
| **Test 3 (`visual_3dgs` MuSHRoom)** | `mushroom_honka` (`simsplat_li`, `floor_z=0.0276 m`) | `4` / `3` | `528.51 s` | **`579.09 FPS`** (`6.91 ms`) | `4.00 ms` | `885 MiB` | `13.71` | Zero-modification cross-dataset RL (`1,698` render calls) |

![Live Unitree G1 29-DoF egocentric 3DGS chest-camera observations during Isaac Lab RL training in ScanNet++ 5f99900f09](assets/ego_rgb_5f99900f09.png)

![Live Unitree G1 29-DoF egocentric 3DGS chest-camera observations during Isaac Lab RL training in MuSHRoom honka](assets/ego_rgb_mushroom_honka.png)

---

## 8. Limitations and Conclusion

Passive reconstruction remains bounded by physical view coverage: large uncaptured regions such as the `40.2 m²` unobserved hall in `ac48a9b736` (`8/40` `SimSplat`, `3–4/40` `tsdf_*`, `0/40` `gs2d/milo`) cannot be safely hallucinated without risking catastrophic false free space, and strong uncalibrated camera auto-exposure swings across large rooms (`classroom`) still temper raw test-view PSNR (`20.96 dB`). Nevertheless, across `15` ScanNet++ validation scenes, `6` zero-shot P3 policy transfer environments, `2` MuSHRoom smartphone captures, and live Unitree G1 visual RL loops, **SimSplat** establishes that decoupling volumetric free-space consensus physics from mesh-anchored 3DGS appearance eliminates both catastrophic collision failures and rendering bottlenecks, cutting scene build times to `< 5 min` while reaching `> 550–1,280 FPS` simulation visual throughput.

---

## References

1. Kerbl, B., Kopanas, G., Leimkühler, T., & Drettakis, G. (2023). *3D Gaussian Splatting for Real-Time Radiance Field Rendering*. ACM Transactions on Graphics (SIGGRAPH).
2. Huang, B., Yu, Z., Chen, A., Geiger, A., & Gao, S. (2024). *2D Gaussian Splatting for Geometrically Accurate Radiance Fields*. ACM SIGGRAPH.
3. Curless, B., & Levoy, M. (1996). *A Volumetric Method for Building Complex Models from Range Images*. ACM SIGGRAPH.
4. Newcombe, R. A., Izadi, S., Hilliges, O., et al. (2011). *KinectFusion: Real-time Dense Surface Mapping and Tracking*. IEEE ISMAR.
5. Guédon, A., & Lepetit, V. (2024). *SuGaR: Surface-Aligned Gaussian Splatting for Efficient 3D Mesh Reconstruction and High-Quality Mesh Rendering*. IEEE/CVF CVPR.
6. Yeshwanth, C., Liu, Y.-C., Nießner, M., & Dai, A. (2023). *ScanNet++: A High-Fidelity Dataset of 3D Indoor Scenes*. IEEE/CVF ICCV.
7. Ren, X., et al. (2024). *MuSHRoom: Multi-Sensor Hybrid Room Dataset for Indoor 3D Reconstruction*.
8. Mittal, M., et al. (2023). *Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments (Isaac Lab)*. IEEE Robotics and Automation Letters.
9. Rudin, N., Hoeller, D., Reist, P., & Hutter, M. (2022). *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning (RSL-RL)*. CoRL.
10. Oquab, M., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision* (and DINOv3 `ViT-S/16` visual backbone).
11. Yang, L., et al. *Depth Anything* / *Depth Anything V2* & *Prompt Depth Anything* depth estimation priors.
