# Step 6：Isaac Lab 端對端視覺強化學習整合實測報告

## 1. 整合架構與零依賴橋接設計

為使 `SimSplat` 所產出的碰撞網格與標準 3DGS `.ply` 外觀模型可直接驅動 NVIDIA Isaac Lab 中的 Unitree G1 29-DoF 人形機器人強化學習訓練（不對 `isaaclab_rgb_nav/` 與 `OMeGa/` 原碼做任何侵入式修改），我們實作了三個核心組件：

1. **無 `plyfile` 相依的極速標準 3DGS 渲染與視覺觀測提供器（[isaac_renderer.py](../../simsplat/isaac_renderer.py)）**：
   - 內建純 NumPy 二進位小端序 PLY 解析器 `load_3dgs_ply_numpy`（經單元測試驗證與 `plyfile` 解析結果最大絕對誤差為 **`0.0`**），直接在 Isaac Lab Python 3.12 環境載入 `splats.ply`。
   - `SimSplat3DGSRenderer` 於初始化時預激活指數尺度、Sigmoid 不透明度與 3 階球諧係數，並在訓練期間共享單一份 GPU 高斯資產，僅依據即時機器人軀幹姿態 `ego_camera_pose` 渲染 224×224 第一人稱胸前視野。
   - 座標對齊嚴格套用 `splat_to_isaac = omega_to_isaac @ Translation(0, 0, -floor_z)`，消除導航圖地板零位平移對齊誤差。
2. **統一強化學習訓練與檢查點驗證入口（[train_isaaclab_simsplat.py](../../scripts/train_isaaclab_simsplat.py)）**：
   - 同一個入口支援三種觀測模式：`visual_3dgs`（標準 3DGS + 凍結 `DINOv3 ViT-S/16`）、`height_scan`（自體高度掃描）與 `geometry_only`，並可透過 `--dump_ego_rgb` 匯出即時第一人稱渲染格圖及寫入結構化訓練摘要 JSON。
3. **單指令端對端總管線（[pipeline.py](../../simsplat/pipeline.py)）**：
   - 自動跨環境調度：`PY_RECON` 執行 Stage A1（深度對齊與濾波）→ Stage A2（雕刻式 TSDF 網格）→ Stage A3（網格錨定 3DGS + USD 輸出）→ `PY_NAV` 建置導航圖與 PhysX 碰撞 USD（`simsplat_manifest.json` 串接）→ Isaac Lab 強化學習訓練與 `--verify_resume_eval` 接續評估驗證。

---

## 2. 單元測試與三項 Live Isaac Lab 端對端測試結果

### 2.1 單元測試（全數通過）
- `tests.test_ply_io_and_camera`（3/3 OK）：`load_3dgs_ply_numpy` 與 `plyfile` 誤差 **`0.0`**、斜平面二階視差 Laplacian 最大值 `< 1e-5` 且可檢出深度斷崖、地板零位平移矩陣精確驗證。
- `tests.test_isaac_renderer`（1/1 OK）：Isaac Lab Python 3.12 環境實測 16 環境批次渲染 **`486.1 FPS`**（零 `plyfile` 相依）。

### 2.2 Live Isaac Lab 端對端測試數據

| 測試項目 | 場景／模型來源 | 並行環境 / 更新輪數 | `wall_seconds` | `renderer/fps` (每批延遲) | `DINOv3` 編碼延遲 | `GPU 顯存` | `PPO 整體吞吐 (steps/s)` | 重點驗證項目 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Test 1（訓練＋評估）** | `5f99900f09` (`simsplat_da3`, `floor_z=0.1776 m`) | `16` / `10` | `358.63 s` | **`559.31 FPS`** (`28.61 ms`) | `6.81 ms` | `1,757 MiB` (`1.84 GB`) | **`50.39`** | 完成 2 次 64 路徑評估、`1,123` 次實時渲染、產出正立 `ego_rgb_5f99900f09.png` |
| **Test 1（斷點續測 `--eval_only`）** | `5f99900f09` 接續 `latest.pt` | `16` / `eval_only` | `130.71 s` | **`557.28 FPS`** (`28.71 ms`) | `6.50 ms` | `1,744 MiB` (`1.83 GB`) | `N/A` | provenance + hash 校驗通過、完成 `64` 對路徑評估、`0.0` 跌倒／軀幹碰撞 |
| **Test 2（高度掃描對照）** | `5f99900f09` (`height_scan`) | `16` / `5` | `161.31 s` | `N/A` (特徵維度 `98`) | `N/A` | — | **`55.91`** | 視覺 `3DGS + DINOv3` 達純幾何速度的 **`90.1%`**（物理引擎為瓶頸） |
| **Test 3（跨資料集實測）** | `mushroom_honka` (`simsplat_li`, `floor_z=0.0276 m`) | `4` / `3` | `528.51 s` | **`579.09 FPS`** (`6.91 ms`) | `4.00 ms` | `885 MiB` (`0.93 GB`) | `13.71` | 跨資料集 iPhone 實拍直接跑通、產出正立寫實 `ego_rgb_mushroom_honka.png` |

> [!NOTE]
> 兩張即時第一人稱視野圖（`docs/assets/ego_rgb_5f99900f09.png` 與 `docs/assets/ego_rgb_mushroom_honka.png`）經人工檢查均呈現正立水平視角、正確人形機器人胸高（`torso_link + (0.12, 0.0, 0.22)`），且物體、牆面、桌面與地板紋理清晰對齊，磁碟剩餘空間穩定維持在 **`179 GB`**。
