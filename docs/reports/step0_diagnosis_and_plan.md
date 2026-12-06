# Step 0：前期實驗深度診斷、文獻綜述與統一 Real2Sim 實驗計畫

> 建立時間：2026-12-05  
> 工作目錄：`<workspace>/unified_real2sim`  
> 評估基準：`isaaclab_rgb_nav` `r027` 基準測試（機器人碰撞半徑 0.22 m + 安全邊界 0.05 m = 0.27 m，每場景 40 條 3–9 m 路線，P2 `plan on GT / run in mesh`）

---

## 一、前期實驗完整盤點與五大根本原因

我們全面審計了 [PROJECT_HANDOFF.md](<workspace>/PROJECT_HANDOFF.md)、[PHASE1_2_SUMMARY.md](<workspace>/isaaclab_rgb_nav/outputs/PHASE1_2_SUMMARY.md)、[r027 實驗資料](<workspace>/isaaclab_rgb_nav/outputs/r027/phase1_table.json)、[失敗歸因資料](<workspace>/isaaclab_rgb_nav/outputs/r027/failure_attribution.json)、[depth_priors.json](<workspace>/isaaclab_rgb_nav/outputs/depth_priors.json)、[depth_view_consistency.log](<workspace>/isaaclab_rgb_nav/outputs/depth_view_consistency.log) 及相關重建與修復原始碼。結果證實了使用者的核心判斷：**先前方法並非「原理不行」，而是把心力花在對破損輸出打補丁，沒有解決上游管線的根本缺陷。**

### 1.1 現有方法在 `r027` 上的關鍵量化表現（P2 成功路線數 / 40）

| 方法 / 修復變體 | 場景數 n | 平均 P2 成功 / 40 | 主要幾何指標 / 失敗主因 |
|---|---:|---:|---|
| **GT-sim（基準上限）** | 19 | **39.4** | 近零誤差基準 |
| `tsdf_gtd` / `tsdf_gtd_s1`（無/1%尺度誤差 GT 深度 TSDF） | 3 | **40.0 / 39.7** | 證明一致深度 + TSDF 本身即可逼近 GT |
| `tsdf_da3_view`（逐視角 Oracle 對齊 DA3 TSDF） | 3 | **38.3** | `false_free=0.0%`，`fh95=2.2 cm`（只要消除視角尺度跳動即接近滿分） |
| `tsdf_promptda`（PromptDA TSDF） | 3 | **35.3** | 79% 失敗來自漂浮碎片 |
| `tsdf_da3`（原始 DA3 TSDF） | 14 | **32.4** | 跨 chunk 尺度跳動與漂浮障礙（`3db0a1c8f3` 僅 11/40，`09c1414f1b` 僅 24/40） |
| `tsdf_simple`（MeshLab 式清理：移除小連通塊） | 15 | **29.2** | `false_free` 惡化至 `2.0%`（`5f99900f09` 高達 `8.56%`），靠盲目壓平與刪塊反而失真 |
| `tsdf_ref_pda`（先前 Stage 1+2+3 深度修復） | 15 | **24.5** | 低於 `tsdf_simple`，且跨場景不穩定 |
| `tsdf_lidar`（原始 iPhone LiDAR TSDF） | 15 | **18.2** | 54% 失敗為漂浮碎片（`09c1414f1b` 僅 4/40，`3db0a1c8f3` 僅 8/40） |
| `omega` → `omega_d1523`（OMeGa 原始 → Stage 1+5+2+3 修復） | 4 | **10.5 → 35.8** | 原始 OMeGa 51–67% 為地板上方 4–35 cm 鬼影層；`5f99900f09` PSNR 僅 21.71 dB |
| `milo` → `milo_dfill` | 4 | **1.8 → 15.2** | 原始 48% 破洞 + 46% 鬼影層；大幅補地板後仍因凹凸/殘塊跌倒 |
| `tsurf` → `tsurf_dfill` | 2→4 | **0.0 → 12.8** | 原始 86% 地板大面積破洞 |
| `gs2d` → `gs2d_dfill` | 2 | **0.0 → 7.0** | `5f99900f09` 原始破洞達 26.9 m²；PSNR 22.46 dB |

### 1.2 定位出的五大根本原因

1. **純影像／光度主導的 3DGS 表面方法在室內無紋理地板先天崩潰**：`2DGS`、`TopoSurfel`、`MILo` 在低紋理地板與反光地磚缺乏光度與 NCC 梯度，產生大面積破洞或懸空錯層。
2. **OMeGa 的初始化毒化與雙峰期望深度損失**：MASt3R 初始點雲在地板上方 10 cm 以上的區域有 >95% 在最終網格形成鬼影層；加上 `expected_depth` L1 損失允許「半透明漂浮鬼影層 + 底部真表面」的雙峰解；此外 OMeGa 每個場景訓練約 3–5 小時、產生 150–300 萬個 splats 且渲染需過 appearance MLP，`5f99900f09` 測試集 PSNR 僅 21.71 dB。
3. **原始 TSDF 管線的三個實作缺陷（而非 TSDF 原理本身的問題）**：
   - **雙線性去畸變製造飛點**：[recon_tsdf.py:48](<workspace>/helper/recon_tsdf.py#L48) 使用預設雙線性插值的 `cv2.undistort()` 對深度圖去畸變，在前景／背景交界插值出大量半空飛點。
   - **未過濾單次命中體素 + 缺乏自由空間雕刻（Free-Space Carving）**：`Open3D ScalableTSDFVolume.extract_triangle_mesh()` 連 `weight=1` 的雜訊也輸出網格，且從未消除已被其他視角射線「看穿」的舊體素，導致 `tsdf_lidar` 有 54% 失敗來自漂浮碎片。
   - **跨段／逐視角尺度漂移**：[depth_view_consistency.log](<workspace>/isaaclab_rgb_nav/outputs/depth_view_consistency.log) 明確指出 DA3 以每 12 幀不重疊 chunk 推論，導致 63–86% 的尺度變異發生在 chunk 邊界（跳動 0.6–2.0%），且逐視角尺度誤差與地板高度誤差呈 `r = -0.998` 強負相關。
4. **事後修補（Plug-and-Play Restoration）為什麼無法通用**：在錯位的網格上疊加「三角形投票（Stage 1）→ 4–40 cm 柱狀切除（Stage 5）→ 5 cm 網格換地板（Stage 3）→ 無上限補地板（Stage 6）」會因不同方法錯誤形態不同而互相掣肘，無法形成單一通用的解決方案。
5. **視覺層（3DGS）與物理碰撞層分離／缺失**：Plan 中的 Stage 4 從未實作；TSDF 輸出沒有快速照片級 3DGS 視覺層，而 OMeGa/MILo 修補碰撞網格後從未同步更新 Gaussian，導致視覺與物理脫鉤。

---

## 二、相關技術與 SOTA 方法調查

| 方法 / 系統 | 核心機制 | 本專案可借鏡之處與限制 |
|---|---|---|
| **Niantic Spatial × Flexion × NVIDIA** | 單一採集同步產生高精度碰撞網格與 3DGS USDZ，並直接匯入 Isaac Sim 訓練人形機器人 zero-shot sim2real | **目標標準**：幾何必須與視覺同源且嚴格對齊，從建構端保證無鬼影與水密碰撞 |
| **GaussGym** (`arXiv:2510.15352`) | VGGT + NKSR 水密碰撞網格 + 3DGS 並行渲染（>100k steps/s） | 證明「幾何重建為主幹 + 3DGS 綁定表面視覺」在機器人 RL 上最穩健快速 |
| **NVIDIA NuRec / 3DGUT & nvblox** | 結合多視角一致深度、體素 free-space carving 與 3DGS 匯入 Isaac Sim / OpenUSD | `nvblox` 式體素自由空間雕刻可直接從源頭消滅 TSDF 漂浮碎片，無須事後網格刪塊 |
| **MILo / MeshSplatting / MaGS / SuGaR** | 將 Gaussian 錨定於三角網格表面並加入表面平坦/法向與距離約束 | 與其在訓練中用不穩定的 Delaunay/SDF 從零猜測室內無紋理地板，不如**先建準確幾何、再把 3DGS 錨定於碰撞網格微調** |
| **Depth Anything 3 (DA3) & PromptDA** | `DA3` 支援跨視角幾何；`PromptDA` 結合手機 LiDAR 達到 1.55 cm 中位深度誤差；`da3_streaming` 透過 `Sim(3)` 對齊解決跨 chunk 尺度漂移 | 直接在融合前做**自監督全局逐視角尺度對齊（IRLS）＋多視角幾何一致性過濾**，無需任何 GT 即可達成逼近 `tsdf_da3_view`（38.3/40）的一致性 |

---

## 三、統一新架構設計與可驗證指標

我們將同時驗證兩條路徑，並以統一目標作為驗收標準：

### Track A：統一架構 `SimSplat`（幾何為先的一體化 SDF + 網格錨定 3DGS）
1. **Stage A1 — Edge-Clean 自監督多視角深度對齊（[src/depth_align.py](<workspace>/src/depth_align.py)）**：
   - LiDAR 強制改用 `INTER_NEAREST` 去畸變，全部深度源套用深度不連續邊緣遮罩（消滅飛點）。
   - 建構共視圖，利用線性化的投影幾何殘差透過 **5 輪 Huber IRLS 稀疏線性求解**全域一致的逐視角尺度 $s_i$（僅用訓練視角，零 GT），消除跨 chunk／逐幀漂移。
   - 多視角自由空間與支持度一致性過濾，將跨視角看穿率高的異常深度像素在融合前即剔除。
2. **Stage A2 — 體素自由空間雕刻與權重過濾 SDF（[src/volumetric_sdf.py](<workspace>/src/volumetric_sdf.py)）**：
   - 使用 Open3D CUDA `VoxelBlockGrid`（`voxel=0.015 m`）融合對齊後深度。
   - 提取活躍表面體素座標並在 GPU 上投影回所有訓練視角執行**體素級自由空間雕刻**（將被多視角穩定看穿的體素 TSDF 重設為 `+1.0`），配合 `weight >= 3.0` 門檻萃取 Marching Cubes 網格，從體素源頭徹底清除浮空碎片與雙層殼，再評估邊緣保留法向平滑的效果。
3. **Stage A3 — 碰撞網格錨定高速 3DGS（[src/mesh_anchored_3dgs.py](<workspace>/src/mesh_anchored_3dgs.py)）**：
   - 在最終碰撞網格 $M^*$ 上均勻採樣並以法向朝向與極薄法向尺度初始化 3D Gaussians（`gsplat 1.3.0`，960×720 無黑邊針孔視角）。
   - 聯合優化光度損失（L1 + SSIM）、**碰撞網格射線深度對齊損失（SmoothL1）**、法向一致性與扁平約束，並定期修剪遠離網格的低透明度飄浮高斯，確保外觀與物理嚴格同體（12,000 步，目標單場景 3–5 分鐘內完成）。
   - 匯出掃描座標系標準 3DGS `.ply` 與 Isaac Sim 原生 `ParticleField3DGaussianSplat` `.usdc` + `collision_mesh.usdc`。

### Track B：既有方法的根因對症修復實驗（驗證診斷精準度）
- **Fix B1（`2DGS + AlignedDepth + CarvedTSDF`）**：直接修正 `simple_trainer_2dgs.py` 缺乏公制深度梯度與未濾波 TSDF 萃取的根因，在 `5f99900f09`（原 0/40）與 `3db0a1c8f3` 驗證。
- **Fix B2（`OMeGa + CleanSDF Init`）**：將 `OMeGa` 的 MASt3R 毒化初始網格替換為我們的乾淨 SDF 網格，驗證鬼影層是否從根源消失。

### 最終成功標準（Phase 1 小規模試點 → Phase 2 全場景橫向評測）
1. **碰撞幾何（Pillar 1）**：4 個試點場景（`5f99900f09`, `3db0a1c8f3`, `09c1414f1b`, `578511c8a9`）平均 P2 成功率大幅超越所有既有方法（`tsdf_lidar` 12.0, `tsdf_da3` 23.0, `tsdf_ref_pda` 21.8, `tsdf_simple` 33.8），且三個觀測完整場景目標 **>= 37.0 / 40**、跌倒率 **<= 3%**；最終全 15 場景均值明顯超越最佳基準，且 `false_free_ratio <= 1.0%`、`fh95 <= 2.5 cm`、`F-score@5cm >= 75%`（完整觀測場景）。
2. **視覺品質與速度（Pillar 2）**：Held-out 測試視角（960×720）**PSNR >= 25.0 dB、SSIM >= 0.85、LPIPS <= 0.22**；RTX 5090 渲染速度 **>= 150 FPS（224×224）**、**>= 60 FPS（960×720）**，splats < 150 萬。
3. **視碰一致性（Pillar 3）**：測試視角與機器人視角（0.3–3.0 m）**Median |D_3DGS − D_mesh| <= 2.0 cm**，誤差 > 5 cm 像素比例 **<= 10%**；單場景總重建時間 **<= 10 分鐘**。

---

## 四、Phase 1 試點執行步驟

| 步驟 | 內容 | 驗證目標 | 狀態 |
|---|---|---|---|
| **Step 0** | 建立工作目錄、整理前期數據診斷與文獻、制定驗收標準 | 完成報告與追蹤 Artifact | 進行中 |
| **Step 1** | 實作 Stage A1（`depth_align.py`）並在 4 試點場景 × 3 種深度源驗證 | Chunk 邊界跳動與深度跨視角離散度明顯下降 | 待執行 |
| **Step 2** | 實作 Stage A2（`volumetric_sdf.py`）+ 消融實驗並在 Isaac Lab `r027` 跑完整 P2 評測 | 三個完整試點場景 P2 >= 36–39/40 且 `false_free <= 1%` | 待執行 |
| **Step 3** | 實作 Stage A3（`mesh_anchored_3dgs.py`）+ 視碰一致性 `GMAE` 與 Isaac USD 匯出 | PSNR >= 25 dB、FPS >= 150、GMAE <= 2 cm | 待執行 |
| **Step 4** | 實作 Track B 根因修復（`2DGS+AlignedDepth`, `OMeGa+CleanInit`）並彙整橫向對比表 | 產出 Phase 1 決策報告並回報進入 Phase 2 | 待執行 |
