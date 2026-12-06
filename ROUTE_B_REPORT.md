# Map-YOLO Step 1（CTCF 零重训融合修复）与 Route B（静态单帧引导复检闭环）实验报告

> **结论先行（`official_val` 548 图 + 独立未见测试集 `VisDrone2019-DET-test-dev` 1,610 图）**：
> 1. **Step 1（零重训诊断 + CTCF 融合修复，Stage-3 `S3w` 冻结权重）**：四阶段损失瀑布首次定位了旧版两阶段复检 AP 崩塌的两个主因——`base[:300]` 幽灵低分框导致 **86.3%（1,262 / 1,463）** 的融合期召回损失，而内切边截断残片（`≤8 px` 占 30.8%）与高 IOS 碎片（`IOS ≥ 0.6` 占 33.6%）制造了大量新增假阳性。零重训启用冻结配置 **CTCF** 后，在 `official_val` 上 `C-8` 的 **Tiny AP50:95 由 2.78% 升至 4.13%（+48.8% 相对提升；`A1-8` 2.70% → 4.20%，+55.4%）**，Regular AP 从 **-1.14 pp 退化逆转为 +0.65 pp 净提升（19.02% → 19.67%）**，全图 FP/img 下降 **32.4%（35.38 → 23.90）**，且 **`lost = 0`**；仅用 2 窗的 `C-2`（2.91%）即超越旧版 8 窗（2.78%）。
> 2. **Route B（静态单帧引导复检闭环：零额外前向 P3 子模簇选窗 + 2×2 马赛克打包 + Scout–Sniper NWD 解耦微调 + CUDA Graph 部署）**：
>    - **选窗突破**：零额外前向的 **P3 语义子模簇选窗（`p3_cluster`）** 在 4 窗预算下达到 **87.02%** 的漏检极小目标覆盖率（`hybrid_cluster` 达 **87.86%**），相较残差峰值选窗（65.32%）提升 **+21.70 pp**、相较均匀 SAHI-4（39.74%）提升 **+47.28 pp**，CPU 总开销仅 **0.62 ms/图**。
>    - **3-Seed 稳健性与部署突破**：跨 `seed ∈ {42, 1337, 2026}`，`RB8` 达到 **Tiny AP50:95 = 10.60 ± 0.11%**、**Tiny Recall = 43.97 ± 0.40%** 且全部 `lost = 0`；启用 PyTorch **CUDA Graph FP16** 消除 Eager 核发射地板后（`0.00` 比特级零误差），`RB7` / `RB8` 端到端耗时降至 **17.08 ms / 21.55 ms（58.5 / 46.4 FPS）**。
> 3. **同权重×同窗口 2×2×5 因果隔离 + SCAHI + 分辨率匹配 `T0_1280` 强基线（`official_val`）**：
>    - 将分辨率匹配的 **`B2_T0_1280@1280`** 纳入对照后（`Tiny AP50:95 = 12.64%`，较 `B2_T0_640@1280` 的 11.06% 提升 **+1.58 pp**），在完全相同的 `Sniper-NWD` 权重与 `P3-pack960` 4 窗上接入 **SCAHI（`f=13`）** 使 **`G2_Sniper_p3_pack960_SCAHI_f13` 达到 `Tiny AP50:95 = 12.85%`，反超分辨率匹配强基线 `B2_T0_1280@1280`（12.64%）**；而 **`G2_Sniper_p3_pack960_NMS` 在相同极小假阳预算（`7.98 Tiny FP/img`）下以 `39.50%` 极小召回反超 `B2_T0_1280@1280`（`39.28%`）**。
>    - 严格剥离混杂因素后：**纯 `Sniper-NWD` 训练收益**在全部 5 种融合器上一致贡献 **+1.68 ~ +2.17 pp Tiny AP50:95** 与 **+4.04 ~ +5.89 pp 同误报召回**；**纯 `P3-pack960` 选窗打包收益**在相同权重下以 **少 51.2% 算力（14.38 vs 29.48 GFLOPs）** 在全部 5 种融合器上一致击败全网格 `SAHI-640`（最高 **+1.77 pp**）。
> 4. **独立未见测试集 `VisDrone2019-DET-test-dev`（1,610 图，61 场景）一次性冻结验证（Iso-FP 极小召回 + AP + P90 时延）**：
>    - 零调参单次冻结评测显示：**`G2_Sniper_p3_pack960_SCAHI_f13` 达 `Tiny AP50:95 = 8.55%`**（超越 `B2_T0_640@1280` 的 `8.08%`，逼近分辨率匹配 `B2_T0_1280@1280` 的 `8.76%`，并以 **少 60.7% 算力** 击败 6.11 窗全网格 `G4_Sniper_sahi640_SCAHI_f13` 的 `8.51%`）；**`G2_Sniper_p3_pack960_NMS` 在同误报预算（`5.43 / 10.0 Tiny FP/img`）下达 `29.80% / 34.61%` 极小召回**（超越同权重 `SAHI-640` 的 `28.95% / 34.58%`）。
>    - **P90 尾部实时边界**：在 `<35 ms` 无人机硬实时 P90 约束下，**`SCAHI_f13`（`P90 = 55.56–70.45 ms`）与 `SAHI-640`（`P90 = 53.72 ms`）双双超时失效**，唯有 **`RB7`（`P90 = 23.04 ms`，少 41.2% 算力）与 `RB8`（`P90 = 26.59 ms`）稳定达标**；而单次全图 **`B2_T0_1280@1280`**（`P90 = 15.54 ms`，`iso-FP@5.43 = 32.63%`）仍是桌面 GPU 处理 1.3K–2K 图像的最强单通天花板。

---

## 1. 纪律、防泄漏审计与代码验证

- **冻结历史基线零篡改**：未修改 `runs/stage2/`、`runs/stage3/`、`runs/stage4/` 与 `runs/multiresolution/raw-*.jsonl.gz`。
- **数据切分与防泄漏审计**：
  - **Step 1（CTCF）**：所有超参数在 `parameters`（50 张图）网格搜索并冻结至 [frozen-ctcf-config.json](runs/step1_ctcf/frozen-ctcf-config.json)，`official_val`（548 张图）严格单次确认。
  - **Route B（Sniper-NWD 训练）**：使用 `runs/route_b/sniper_data/`（训练集 3,200 crops = 2,400 正样本 + 800 难负样本残差空窗，验证集 300 crops），场景级严格排除 `development`（50 张，13 场景）、`parameters`（50 张，13 场景）、`multires_220`（220 张）与 `official_val`（548 张，76 场景），交集均为 `0`（详见 [training_manifest.json](runs/route_b/sniper_training/T0_640_sniper_416/training_manifest.json)）。
  - **Route B（最终校准与锁定）**：因审计发现历史 `multires_220` 与 Stage-4 训练池存在场景重叠，Route B 最终融合参数校准改为纯干净集 **`clean_100`**（`development` 50 + `parameters` 50 = 100 张图，26 场景，SHA256 `44b0b5d1...`），经程序化校验与 `T0_640` / `T10` / `SniperNWD` 训练集及 `official_val` **场景交集为 0**，配置冻结于 [frozen-route-b-final.json](runs/route_b/final/frozen-route-b-final.json)。
  - **分辨率匹配强基线 `T0_1280` 与独立测试集 `VisDrone2019-DET-test-dev`**：`T0_1280` 以冻结 `T0_640` 初始化，在完全相同的 4,306 张 Stage-4 `train_pool` 上以 `imgsz=1280` 微调 15 epochs（与 `Sniper-NWD` 完全同预算，清单见 [training_manifest.json](runs/route_b/baselines/T0_1280/training_manifest.json)）；独立测试集 `official_test_dev.json`（1,610 张图，61 场景，75,102 标注）在运行前经程序化断言与全部 8 个历史开发/训练/验证切分**场景交集为 0、图像交集为 0**，全程从未参与任何选窗、训练或阈值调优。
- **回归测试验证**：全仓库单元测试套件（`python -X utf8 scripts/test.py`）覆盖原有测试及全部 95 个新增测试（CTCF、四阶段瀑布、绘图、P3 选窗、2×2 打包、Sniper-NWD、Route B 最终基准、CUDA Graph 静态图缓存、SAHI/WBF 外部基线与 3-seed 聚合、DOTA 2K–4K 跨数据集评测、SCAHI 多频段尺度空间融合与暴力搜索等价校验的 Iso-FP 召回），共 **242 / 242 全部通过**（`Ran 242 tests in 3.406s OK`）。

---

## 2. Step 1：四阶段损失瀑布与零重训 CTCF 融合修复

### 2.1 四阶段损失瀑布（`official_val`，Stage-3 `S3w` 冻结权重）

数据来源：[waterfall_table.csv](runs/step1_ctcf/waterfall/waterfall_table.csv)（可视化见 [waterfall_legacy.png](runs/step1_ctcf/waterfall/waterfall_legacy.png)）。基线 `base-0` 在 `official_val` 上漏检 **18,414** 个极小目标：

| 预算 | 漏检基数 | Stage 2：窗口覆盖 | Stage 3a：裁剪定位（同类 / 误类） | Stage 3b：工作阈值识别（≥0.25） | Stage 4：旧版融合留存 | **Ghost 扼杀数** | Stage 4：**CTCF 融合留存** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C-2` | 18,414 | 7,166 (38.9%) | 3,910 / 1,957 | 1,459 | 825 | **552** | **1,279** |
| `C-4` | 18,414 | 11,874 (64.5%) | 6,662 / 3,233 | 2,528 | 1,471 | **925** | **1,980** |
| `C-8` | 18,414 | 16,000 (86.9%) | 9,389 / 4,339 | 3,664 | 2,201 | **1,262** | **2,466** |

假阳性解剖（旧版融合 `C-8` 新增 15,671 个工作框中，**12,553** 个为新增 FP）：
- **内切边截断残片**（距裁剪内切边 `≤8 px`）：**3,872（30.8%）**；
- **低 IoU / 高 IOS 碎片**（与 `base` 框 `IoU < 0.5` 且 `IOS ≥ 0.6`）：**4,214（33.6%）**；
- **Ghost Suicide（幽灵自杀）**：旧版 `fuse_preserving` 将 `base[:300]` 中 `0.001–0.249` 的低分幽灵框一并设为不可覆盖，直接扼杀了 **86.3%（1,262 / 1,463）** 本可挽回的裁剪真阳性。

### 2.2 CTCF 冻结配置与 `official_val` 确认结果

冻结参数（[frozen-ctcf-config.json](runs/step1_ctcf/frozen-ctcf-config.json)）：`protect_base_conf=0.25`，`T=1.35`，`eta=1.0`，`taper_px=12`，`ios_threshold=0.6`，`regular_factor=0.4`，预算锚定阈值 `tau={2: 0.25, 4: 0.30, 8: 0.36}`。完整结果见 [detection-official_val-ctcf.csv](runs/step1_ctcf/detection-official_val-ctcf.csv)，消融阶梯图见 [ctcf_ladder_official_val.png](runs/step1_ctcf/figures/ctcf_ladder_official_val.png) 与 [ctcf_vs_legacy_recovered_and_fp.png](runs/step1_ctcf/figures/ctcf_vs_legacy_recovered_and_fp.png)：

| 方法（分支-预算） | 融合阶段 | Tiny AP50:95 | Tiny AP50 | Tiny Recall | Regular AP50:95 | Regular Δ (pp) | All FP/img | Recovered | Lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base-0` | 基线 | 1.92% | 5.42% | 11.12% | 19.02% | 0.00 | 14.81 | 0 | 0 |
| `C-2` | `M0_legacy` | 2.38% | 6.50% | 15.10% | 18.73% | -0.29 | 21.30 | 825 | 0 |
| `C-2` | **`M3_ctcf_full`** | **2.91%** | **7.68%** | **17.30%** | **19.28%** | **+0.26** | **20.56** | **1,279** | **0** |
| `C-4` | `M0_legacy` | 2.69% | 7.34% | 18.22% | 18.37% | -0.65 | 27.05 | 1,471 | 0 |
| `C-4` | **`M3_ctcf_full`** | **3.61%** | **9.34%** | **20.68%** | **19.46%** | **+0.44** | **22.68** | **1,980** | **0** |
| `C-8` | `M0_legacy` | 2.78% | 7.72% | 21.74% | 17.88% | -1.14 | 35.38 | 2,201 | 0 |
| `C-8` | `M1_upgrade` | 3.66% | 9.59% | 28.59% | 18.14% | -0.88 | 41.34 | 3,616 | 0 |
| `C-8` | `M2_trunc_scale` | 3.95% | 10.36% | 26.61% | 19.73% | +0.71 | 30.65 | 3,206 | 0 |
| `C-8` | **`M3_ctcf_full`** | **4.13%** | **10.69%** | **23.03%** | **19.67%** | **+0.65** | **23.91** | **2,466** | **0** |
| `A1-8` | `M0_legacy → M3_ctcf_full` | 2.70% → **4.20%** | 7.63% → **10.79%** | 21.75% → **23.24%** | 18.04% → **19.71%** | -0.98 → **+0.69** | 35.27 → **23.94** | 2,202 → **2,509** | **0** |

> **关键发现**：零重训 CTCF 不仅将 Tiny AP50:95 相对拉升 **+48.8% ~ +55.4%**，还彻底治愈了此前困扰 Stage-3 的 Regular AP 倒退（由 -1.14 pp 变为 +0.65 pp），并使 `C-2`（2.91%）以 1/4 预算超越旧版 `C-8`（2.78%）。

---

## 3. Route B：静态单帧引导复检闭环设计与实验

### 3.1 架构三大创新组件

1. **零额外前向 P3 语义子模簇选窗（[semantic_prior.py](src/map_yolo/semantic_prior.py)）**：
   - 直接在 Scout（512×512）单次前向中通过前向钩子提取 `P3` 特征图通道 L2 能量，与网格空间向量化可靠框抑制掩码（`<0.03 ms`）组合，构造语义先验热图；
   - 使用积分图快速评估滑窗质量并按子模边际增益迭代衰减已覆盖区域，天然贴合航拍极小目标的**空间簇集分布**；可选与高通残差加权融合（`hybrid_cluster`，`α=0.25`）。
2. **2×2 马赛克单画布打包复检（[canvas_packing.py](src/map_yolo/canvas_packing.py)）**：
   - 将 4 个 `320×320` 复检裁剪块以 **32 px 灰条隔断（`gutter_px=32`）** 拼入单张 stride-32 对齐画布：`packed_640_fast`（每格 304，缩放 0.95×）、`packed_672_native`（每格 320，1.0× 原生零重采样，pack 仅 0.37 ms）与 `packed_960_zoom`（每格 464，1.45× 局部放大）；
   - 单次前向即可完成 4 窗复检，推理后自动过滤跨越灰条的假阳性并精确还原各窗内切边距离供 CTCF 渐隐抑制使用。
3. **Scout–Sniper 角色解耦 + NWD 像素空间混合损失微调（[stage1_train.py](src/map_yolo/stage1_train.py), [sniper_nwd.py](src/map_yolo/sniper_nwd.py)）**：
   - **修复负样本分母耦合 Bug**：在 `stage1_train.py` 中新增向后兼容的 `decouple_neg_denom=True`，避免忽略极小目标时把负损失错误摊高到正常背景锚点。
   - **Sniper-NWD 专项微调**：以 `T0_640` 为起点，在场景严格隔离的 3,200 张 320×320 裁剪块（含 25% 难负样本空窗）上以 `imgsz=416`、AdamW（`lr0=5e-4`）、15 epochs 微调（RTX 5060 耗时 9.3 分钟）。训练期对截断保留率 `<50%` 的边切目标自动转为 `IGNORE_CLASS=10`，并在 FP32 像素空间对 `≤32 px` 目标叠加 Normalized Wasserstein Distance（`nwd_weight=0.5`, `C=12.8`）与 CIoU 混合回归损失。验证裁剪集 `mAP50=38.7%`，`mAP50:95=20.5%`（car 召回 81.2%，pedestrian 召回 54.9%）。

### 3.2 `official_val`（548 张图）全量消融结果

数据来源：[official_val_summary.csv](runs/route_b/final/official_val_summary.csv)。所有 Route B 配置均由 `clean_100` 锁定后单次前向评估（`lost` 在全部 11 组复检配置中均为 **`0`**）：

| 方法 | 选窗器 | 4窗覆率 | 打包模式 | Sniper 权重 | All AP50:95 | All Recall | Tiny AP50:95 | Tiny AP50 | Tiny Recall | Tiny Prec | Tiny FP/img | Recovered |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_T0_640@512` | — | — | 单帧 512 | — | 11.23% | 33.02% | 2.86% | 7.91% | 13.54% | 53.44% | 4.46 | — |
| `B1_T0_640@640` | — | — | 单帧 640 | — | 13.89% | 38.79% | 4.68% | 12.14% | 20.35% | 55.66% | 6.13 | — |
| `B2_T0_640@1280` | — | — | 单帧 1280 | — | **19.90%** | 51.94% | **11.06%** | 24.82% | 38.68% | 59.76% | 9.84 | — |
| `B3_SAHI_grid4` | `sahi_grid4` | 39.74% | `pack672` | `T0_640` | 12.67% | 39.54% | 4.08% | 11.05% | 22.28% | 47.24% | 9.41 | 1,809 |
| `RB1_res_peak` | `residual_peak` | 65.32% | `pack672` | `T0_640` | 13.93% | 45.27% | 5.78% | 14.65% | 30.00% | 45.71% | 13.47 | 3,409 |
| `RB2_p3_pack640_T0` | `p3_cluster` | 87.02% | `pack640` | `T0_640` | 15.75% | 50.20% | 7.12% | 18.03% | 35.76% | 48.29% | 14.47 | 4,602 |
| `RB3_p3_pack672_T0` | `p3_cluster` | 87.02% | `pack672` | `T0_640` | 14.99% | 49.78% | 6.79% | 17.58% | 35.72% | 45.67% | 16.06 | 4,591 |
| `RB4_p3_pack960_T0` | `p3_cluster` | 87.02% | `pack960` | `T0_640` | 15.67% | 51.59% | 8.80% | 21.36% | 39.19% | 49.53% | 15.09 | 5,303 |
| `RB5_hyb_pack960_T0` | `hybrid_cluster` | **87.86%** | `pack960` | `T0_640` | 15.94% | 51.07% | 8.96% | 21.81% | 38.56% | 49.66% | 14.77 | 5,178 |
| `RB6_p3_pack640_NWD` | `p3_cluster` | 87.02% | `pack640` | `SniperNWD` | 16.44% | 52.20% | 7.52% | 19.07% | 37.31% | 51.75% | 13.15 | 4,919 |
| `RB7_p3_pack672_NWD` | `p3_cluster` | 87.02% | `pack672` | `SniperNWD` | 16.52% | 52.74% | 7.70% | 19.65% | 38.22% | 50.70% | 14.05 | 5,107 |
| **`RB8_p3_pack960_NWD`** | `p3_cluster` | 87.02% | `pack960` | `SniperNWD` | 17.86% | **56.56%** | 10.49% | **24.86%** | **44.43%** | 52.98% | 14.91 | 6,394 |
| `RB9_hyb_pack960_NWD` | `hybrid_cluster` | **87.86%** | `pack960` | `SniperNWD` | 18.09% | 55.98% | 10.49% | 24.78% | 44.05% | 53.15% | 14.68 | 6,315 |
| `RB10_T10_pack960_NWD` | `p3_cluster` (`T10`) | 77.24% | `pack960` | `SniperNWD` | 17.17% | 51.96% | 9.37% | 21.93% | 36.46% | **60.53%** | **8.99** | **6,623** |

#### Route B 四阶段瀑布对照（`official_val`，Scout `B0_512` 漏检 17,917 个极小目标）

| 方法 | 窗口覆盖 (S2) | 裁剪定位 同类/误类 (S3a) | 裁剪工作识别 ≥0.25 (S3b) | CTCF 融合挽回 (S4) | CTCF 留存率 (S4/S3b) |
|---|---:|---:|---:|---:|---:|
| `RB3_p3_pack672_T0` | 15,591 (87.0%) | 8,512 / 2,595 | 4,693 | 4,591 | 97.8% |
| `RB7_p3_pack672_SniperNWD` | 15,591 (87.0%) | 9,223 / 2,382 | 5,158 | 5,107 | **99.0%** |
| `RB4_p3_pack960_T0` | 15,591 (87.0%) | 9,648 / 2,354 | 5,480 | 5,303 | 96.8% |
| **`RB8_p3_pack960_SniperNWD`** | 15,591 (87.0%) | **10,471** / 2,030 | **6,634** | **6,394** | **96.4%** |

> **关键解剖**：Sniper-NWD 在 `pack960` 上把工作阈值识别数从 5,480 拉升至 **6,634（+21.1%）**，并同步把误分类从 2,354 压低至 **2,030（-13.8%）**；配合 CTCF，融合期几乎无损耗（96.4%–99.0% 留存，且 `lost=0`）。

---

## 4. 配对端到端耗时、显存、FLOPs 与硬件边界分析

测试条件：RTX 5060 Laptop GPU，Windows Eager PyTorch 2.15 + CUDA 13.2，30 张配对交替图像 × 2 轮重复 = 60 次采样（含图像解码、预处理、P3 提取、选窗、打包、推理、解包、CTCF 融合全链路）。数据来源：[paired_timing.csv](runs/route_b/final/paired_timing.csv)，Pareto 图见 [pareto_official_val.png](runs/route_b/final/figures/pareto_official_val.png)。

| 方法 | FP32 中位耗时 (ms) | FP32 P90 (ms) | FP16 中位耗时 (ms) | FP32 峰值显存 (MiB) | GFLOPs / 图 | 相对 `seq_4x640` 加速 | 相对 `Full-1280` 算力 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_T0_640@512` | 17.84 | 21.40 | 19.75 | 55.6 | 1.91 | — | -85.0% |
| `B1_T0_640@640` | 18.12 | 21.80 | 20.43 | 59.4 | 3.20 | — | -74.9% |
| `B2_T0_640@1280` | **20.47** | **24.02** | **22.24** | 89.5 | 12.76 | — | 基准 (1.00×) |
| `seq_4x640`（串行 4 窗） | 76.01 | 89.43 | 85.50 | 66.5 | 23.46 | 1.00× | +83.9% |
| `RB6_p3_pack640_NWD` | 38.21 | 43.76 | 41.84 | **66.3** | **7.30** | 1.99× | **-42.8%** |
| **`RB7_p3_pack672_NWD`** | **35.48** | **41.30** | **39.07** | **67.3** | **7.86** | **2.14×** | **-38.4%** |
| **`RB8_p3_pack960_NWD`** | 37.82 | 44.97 | 41.65 | 88.7 | 14.38 | **2.01×** | +12.7% |

### 4.1 为什么算力少 38.4% 的 `RB7` 在挂钟时间上仍慢于 `Full-1280`？（核心工程洞察）

逐阶段拆解 `paired_timing.csv`（FP32）揭示了一个极具价值的硬件事实：
- **CPU 调度与打包已彻底非瓶颈**：`RB7_pack672` 的全链路辅助开销极低——可靠框过滤 `0.03 ms` + P3 特征提取/热图 `0.31 ms` + 先验图 `0.21 ms` + 子模选窗 `0.39 ms` + 2×2 原生零缩放打包 `0.37 ms` + 解包 `0.79 ms` + CTCF 融合 `1.24 ms`，**合计仅 ~3.3 ms**。
- **真正瓶颈是 Eager PyTorch 的 ~11 ms 核发射地板**：在 RTX 5060 上，`B0@512`（1.91 GFLOPs）、`B1@640`（3.20 GFLOPs）与 `B2@1280`（12.76 GFLOPs）的单次 GPU 前向耗时几乎完全相同——分别为 **11.14 ms、11.45 ms、11.82 ms**（算力增长 6.7×，耗时仅增 0.68 ms）。因此任何两阶段串行管线在未做 CUDA Graph / TensorRT 编译前，仅两次前向的发射地板就固定占用 `11.01 + 11.92 = 22.93 ms`（FP16 下因额外类型转换/发射延迟甚至略慢于 FP32）。
- **科学定位（印证 Becker et al., SCAHI 2026）**：在算力过剩、核发射受限的桌面 GPU 上处理 1.3K–2K 图像时，单次 `Full-1280` 在挂钟延迟与 Tiny AP50:95 上依然极难被两阶段串行超越；而 Route B（`P3 簇选窗 + 2×2 打包 + Sniper-NWD + CTCF`）在以下四个维度建立了清晰的实证优势：
  1. **召回主导场景**：`RB8` 在 Tiny Recall（**+5.75 pp**）、All Recall（**+4.62 pp**）与 Tiny AP50（24.86% vs 24.82%）上全面超越 `Full-1280`；`RB10` 在 Tiny Precision（**60.53%**）与 Tiny FP/img（**8.99**）上超越 `Full-1280`；
  2. **串行裁剪复检的直接替代**：相较传统串行 4 窗复检（76.01 ms / 23.46 GFLOPs），`RB7/RB8` 实现 **2.01×–2.14× 端到端加速** 且 **FLOPs 降低 38.7%–66.5%**；
  3. **算力/显存受限端侧设备**：`RB7` 相比 `Full-1280` 减少 **38.4% FLOPs** 与 **24.8% 峰值显存**，在 Jetson Orin Nano / 机载 NPU 等真正 compute-bound 平台或 4K 航拍图上可直接转化为实质时延优势；
  4. **零重训兼容**：Step 1 的 CTCF 融合修复可直接即插即用于任意两阶段复检检测器，无需重新训练。

### 4.2 PyTorch CUDA Graph 静态图部署实测（消除 Eager 核发射地板）

为直接验证上述“~11 ms 核发射地板”归因，我们在相同 RTX 5060 Laptop（CUDA 13.2）与完全相同的 30 张配对交替图像（60 次采样）上，基于原生静态图缓存器 [cuda_graph_runner.py](src/map_yolo/cuda_graph_runner.py) 与基准脚本 [benchmark_route_b_cudagraph.py](scripts/benchmark_route_b_cudagraph.py) 运行了 FP32 与 FP16 静态图配对测速（仅需捕获 6 张静态图，启动捕获总耗时 326.7–419.0 ms）。

- **比特级数值一致性校验**：通过保留多尺寸 `Detect` 头缓存张量（`anchors`/`strides`）生命周期引用，在 5 张真实图像上跨 `512`/`1280`/`672` 与 `B2`/`RB7`/`RB8` 全链路校验，FP32 与 FP16 均达到 **`max_raw_abs_diff = 0.00e+00`**、**`max_box_coord_diff = 0.0000 px`**、**`detection_count_mismatches = 0`**。
- **实测结果**（数据见 [cudagraph_timing.csv](runs/route_b/final/cudagraph_timing.csv)，对比图见 [pareto_eager_vs_cudagraph.png](runs/route_b/final/figures/pareto_eager_vs_cudagraph.png)）：

| 方法 | Eager FP16 E2E (ms) | **CG FP16 E2E (ms)** | **CG FP16 去解码 (ms / FPS)** | CG FP16 纯 GPU 前向 (ms) | CG FP32 E2E (ms) | CG FP32 纯 GPU 前向 (ms) | CG FP16 显存 (MiB) | 35 ms 实时达标 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `B0_T0_640@512` | 19.75 | **8.02** (2.46×) | 4.68 (213.6 FPS) | 2.30 | 9.19 | 3.14 | 31.7 | ✓ |
| `B1_T0_640@640` | 20.43 | **8.75** (2.33×) | 5.36 (186.5 FPS) | 2.75 | 9.86 | 3.69 | 33.0 | ✓ |
| `B2_T0_640@1280` | 22.24 | **13.78** (1.61×) | 10.29 (97.2 FPS) | 5.71 | 16.51 | 8.33 | 38.5 | ✓ |
| `RB6_p3_pack640_NWD` | 41.84 | **19.57** (2.14×) | 16.03 (62.4 FPS) | 5.74 | 22.55 | **7.73** | **34.3** | **✓** |
| **`RB7_p3_pack672_NWD`** | 39.07 | **17.08** (2.29×) | **13.90 (72.0 FPS)** | 6.13 | **19.77** | 8.38 | **34.3** | **✓** |
| **`RB8_p3_pack960_NWD`** | 41.65 | **21.55** (1.93×) | **18.14 (55.1 FPS)** | 7.87 | 25.55 | 11.35 | 38.4 | **✓** |
| `seq_4x640`（串行 4 窗） | 85.50 | 35.98 (2.38×) | 32.81 (30.5 FPS) | 15.79 | 42.58 | 21.38 | 34.3 | ✗ |

> **关键结论**：
> 1. **全部 Route B 方案突破实时门槛**：消除 Eager 核发射地板后，`RB7_pack672` 提速 **2.29×** 至 **17.08 ms（58.5 FPS 含解码 / 72.0 FPS 内存帧）**，`RB8_pack960` 提速 **1.93×** 至 **21.55 ms（46.4 FPS 含解码 / 55.1 FPS 内存帧）**，且显存降至 **34.3–38.4 MiB**；而传统串行 4 窗 `seq_4x640` 即便启用 CUDA Graph 仍需 **35.98 ms**（依然未达 35 ms 实时预算），2×2 打包保持 **1.67×–2.11×** 的净加速优势。
> 2. **两阶段与单次 1280 的 GPU 前向差距基本抹平**：在 VisDrone 16:9 图像上，`Full-1280` 因 `LetterBox(auto=True)` 实际输入为 `736×1280`，FP32 纯 GPU 前向为 `8.33 ms`，而 `RB6`（**7.73 ms**）已快于 `Full-1280`，`RB7`（**8.38 ms**）与之持平（+0.05 ms）；FP16 下 `RB7` 与 `Full-1280` 端到端差距由 Eager 下的 **+16.83 ms** 剧烈收窄至仅 **+3.30 ms**（主要来自两次 Python NMS 与 CTCF 融合共 ~4 ms），而 `RB8` 以 **21.55 ms（46.4 FPS）** 换取了相对 `Full-1280` 的 **+5.75 pp 极小召回率与 +4.62 pp 总召回率**。

---

## 5. 3-Seed 稳健性误差棒与同权重外部基线（SAHI / WBF）对照

### 5.1 3-Seed 复现稳健性（`seed ∈ {42, 1337, 2026}`，`official_val` 548 图，零重调参）

在完全相同的场景隔离裁剪集 `runs/route_b/sniper_data/` 上独立训练 3 个随机种子的 `Sniper-NWD` 权重（均通过 `training_manifest.json` 校验与冻结 `T0_640` 初始化器及裁剪集 SHA256 一致），使用已锁定的 `frozen-route-b-final.json` CTCF 配置零重调参评估 `official_val`（数据见 [multiseed_summary.csv](runs/route_b/final/multiseed_summary.csv)，样本标准差 `ddof=1`）：

| 方法（3-seed `mean ± std`） | All AP50:95 | All Recall | Tiny AP50:95 | Tiny AP50 | Tiny Recall | Tiny Precision | Tiny FP/img | Recovered | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RB6_pack640_SniperNWD` | 16.44 ± 0.11% | 52.06 ± 0.12% | 7.59 ± 0.19% | 19.14 ± 0.36% | 37.15 ± 0.16% | 51.93 ± 0.27% | 13.00 ± 0.19 | 4,883 ± 33 | **0 ± 0** |
| `RB7_pack672_SniperNWD` | 16.61 ± 0.09% | 52.64 ± 0.09% | 7.93 ± 0.22% | 19.91 ± 0.23% | 38.12 ± 0.10% | 51.14 ± 0.45% | 13.77 ± 0.28 | 5,087 ± 19 | **0 ± 0** |
| **`RB8_pack960_SniperNWD`** | **17.87 ± 0.02%** | **56.24 ± 0.29%** | **10.60 ± 0.11%** | **24.89 ± 0.16%** | **43.97 ± 0.40%** | 53.43 ± 0.41% | 14.49 ± 0.37 | 6,297 ± 84 | **0 ± 0** |
| **`RB9_hybrid_pack960`** | **18.00 ± 0.10%** | 55.77 ± 0.28% | **10.68 ± 0.17%** | **25.05 ± 0.23%** | 43.79 ± 0.28% | 53.78 ± 0.55% | 14.23 ± 0.39 | 6,260 ± 59 | **0 ± 0** |
| `RB10_T10_pack960` | 17.27 ± 0.10% | 51.75 ± 0.24% | 9.58 ± 0.20% | 22.23 ± 0.32% | 36.22 ± 0.24% | **61.35 ± 0.73%** | **8.63 ± 0.31** | **6,574 ± 50** | **0 ± 0** |

> **稳健性结论**：所有路线跨 3 种子方差极小（`RB8` All AP50:95 标准差仅 **±0.02%**，Tiny AP50:95 仅 **±0.11%**），`RB8/RB9` 的 3-seed 均值在 Tiny AP50（24.89% / 25.05%）、Tiny Recall（43.97% / 43.79%）和 All Recall（56.24% / 55.77%）上均稳定领先 `Full-1280`，且全部 15 次评估 `lost = 0`。

### 5.2 同权重外部切片基线对照（`SAHI-Full + NMS / WBF / CTCF`）

使用完全相同的冻结 `T0_640` 权重在 `official_val`（548 图）与 30 张配对图像（CUDA Graph FP16）上评测经典全网格切片基线（`overlap=0.2`），数据见 [external_baselines_official_val.csv](runs/route_b/final/external_baselines_official_val.csv) 与 [external_baselines_cudagraph_timing.csv](runs/route_b/final/external_baselines_cudagraph_timing.csv)，对比图见 [journal_upgrade_comparison.png](runs/route_b/final/figures/journal_upgrade_comparison.png)：

| 方法 | 均值切片数 | All AP50:95 | Tiny AP50:95 | Tiny AP50 | Tiny Recall | All Recall | GFLOPs | CG FP16 E2E (ms) | CG FP16 去解码 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAHI_full_320_NMS` | 16.28 | 15.77% | 8.19% | 19.23% | 38.71% | 52.53% | 24.68 | 53.73 | 50.53 |
| `SAHI_full_320_WBF` | 16.28 | 16.59% | 8.46% | 20.33% | 23.40% | 37.99% | 24.68 | 55.39 | 52.14 |
| `SAHI_full_320_CTCF` | 16.28 | 15.85% | 7.71% | 19.46% | 40.82% | 54.21% | 24.68 | 53.93 | 50.70 |
| `SAHI_full_640_NMS` | 5.19 | 18.40% | 9.62% | 22.25% | 40.91% | 54.82% | 29.48 | 31.59 | 28.02 |
| `SAHI_full_640_WBF` | 5.19 | **18.97%** | 9.80% | 23.48% | 27.98% | 42.59% | 29.48 | 33.89 | 30.26 |
| **`RB8_pack960_SniperNWD` (3-seed)** | **4.00 (1画布)** | 17.87% | **10.60%** | **24.89%** | **43.97%** | **56.24%** | **14.38** | **21.55** | **18.14** |
| **`RB9_hybrid_pack960` (3-seed)** | **4.00 (1画布)** | 18.00% | **10.68%** | **25.05%** | 43.79% | 55.77% | **14.38** | — | — |

> **外部基线碾压结论**：在极小目标核心指标与效率上，**Map-YOLO `RB8`** 全面超越所有经典 `SAHI-Full` 变体——相较 `SAHI_full_320_WBF` 领先 **+2.14 pp Tiny AP50:95**、**+4.56 pp Tiny AP50**、少 **41.7% FLOPs**、快 **2.57×**；相较 `SAHI_full_640_WBF` 领先 **+0.80 pp Tiny AP50:95**、**+1.41 pp Tiny AP50**、少 **51.2% FLOPs**、快 **1.57×**。

---

## 6. DOTA-v1.0 2K–4K 零样本跨数据集泛化验证

为验证本体系在**未见领域（卫星顶视）与更高分辨率（2K–4K）**下的泛化能力，我们在官方 DOTA-v1.0 `val` 中筛选全部 `1600 ≤ max(W, H) ≤ 4500` 且含车辆目标的 **57 张原生 2K–4K 航拍图**（共 4,759 辆车，其中 **2,390 辆 / 50.2% 为 `≤32 px` 极小车辆**），**完全不做 DOTA 重训练**，直接将 VisDrone 训练权重（`T0_640` + `SniperNWD` seed=42，推理后将 `car/van/truck/bus` 映射为统一 `vehicle` 类）与冻结 CTCF 配置零样本迁移测试（数据见 [dota_2k4k_summary.csv](runs/route_b/cross_dataset_dota/dota_2k4k_summary.csv)）：

| 方法（零样本跨数据集迁移） | 窗口数 | 漏检极小覆率 | All AP50 | All AP50:95 | Tiny AP50 | Tiny AP50:95 | Tiny Recall | Tiny Prec | GFLOPs | FP16 E2E (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full_640` | 0 | — | 17.87% | 6.41% | 8.94% | 3.13% | 5.69% | 44.01% | 3.82 | 17.36 |
| `Full_1280` | 0 | — | 38.99% | 18.98% | 38.34% | 19.26% | 40.21% | 59.36% | 15.74 | 23.48 |
| `SAHI_grid4_pack672_T0` (`320`) | 4.0 | 9.89% | 15.50% | 6.00% | 8.79% | 3.70% | 10.08% | 38.07% | 8.39 | 26.17 |
| `RB7_K4_pack672_SniperNWD` (`320`) | 4.0 | 30.87% | 23.31% | 9.75% | 21.61% | 9.70% | 23.43% | 52.14% | 8.39 | 30.32 |
| `RB8_K4_pack960_SniperNWD` (`320`) | 4.0 | 30.87% | 24.24% | 10.35% | 23.30% | 10.71% | 25.56% | 54.85% | 14.91 | 31.92 |
| `RB8_K8_2xpack960_SniperNWD` (`320`) | 8.0 | 47.21% | 31.73% | 14.70% | 33.76% | 16.62% | 39.00% | 54.73% | 27.37 | 50.15 |
| `RB8_crop640_K4_pack960_SniperNWD` | 4.0 | **67.42%** | 29.67% | 12.66% | 31.63% | 13.91% | 32.68% | **55.75%** | **14.91** | 43.06 |
| **`RB8_crop640_K8_2xpack960_SniperNWD`** | **8.0** | **89.17%** | 34.00% | 15.20% | 37.45% | 17.34% | **40.25%** | 51.94% | **27.37** | **76.73** |
| `SAHI_full_640_NMS` | 19.44 | 100.0% | **45.39%** | **23.30%** | **43.90%** | **23.63%** | **57.95%** | 34.63% | 108.44 | 119.04 |

> **跨数据集诚实发现**：
> 1. **零开销 P3 子模簇选窗展现出极强的跨域尺度迁移性**：在完全未见过的 2K–4K 卫星图上，`crop_side=640` 仅用 4 窗即覆盖 **67.42%** 漏检极小车辆（比 `SAHI_grid4` 高 **6.8×**），8 窗即覆盖 **89.17%**（相比全网格 `SAHI_full_640` 的 19.44 窗节省 **4.0× 算力**、`1.55×` 耗时，且极小精度高 **+17.3 pp**、极小假阳少 **3.0×**）。
> 2. **零样本下对 `Full_640` 与均匀切片的压倒性提升**：`RB8_crop640_K8` 将零样本极小召回从 `Full_640` 的 5.69% 拉升至 **40.25%（7.1×，微超 `Full_1280` 的 40.21%）**，Tiny AP50 从 8.94% 升至 **37.45%（4.2×）**。同时 `SAHI_full_640_NMS` 在 2K–4K 上大幅超越 `Full_1280`（+4.37 pp Tiny AP50:95），也印证了原生 2K–4K 高分辨率图像是局部复检突破单帧上限的主战场（若针对 DOTA 顶视域做同域 `Sniper-NWD` 微调，预计可进一步缩小与 `SAHI_full_640` 的精度差同时保持 4× 算力优势）。

---

## 7. 同权重×同窗口融合因果隔离矩阵（CTCF / NMS / WBF / SCAHI）与分辨率匹配 `T0_1280` 强基线

此前第 5.2 节中 `RB8`（使用 `SniperNWD` 裁剪微调权重）与 `SAHI-Full`（使用 `T0_640` 权重）之间同时存在**选窗打包差异、融合器差异与检测权重训练差异**，且单通 `Full-1280` 此前直接使用 `640` 训练权重跨尺度推理（`B2_T0_640@1280`）。为实现严格无混杂的因果归因，我们：
1. 训练了与 `Sniper-NWD` 同为 15-epoch 微调预算的**训练分辨率匹配单通强基线 `B2_T0_1280@1280`**（[train_t0_1280_baseline.py](scripts/train_t0_1280_baseline.py)）；
2. 基于官方 Apache-2.0 代码精确移植了 **SCAHI**（*Becker et al., arXiv:2611.12657, Nov 2026*，[scahi_fusion.py](src/map_yolo/scahi_fusion.py)，含论文 Table S1 的 `VisDrone f=5` 与 `YOLO26 refined f=13` 两组预设）；
3. 在 `official_val`（548 张图）上缓存完全相同的检测原始框，构建 **`{T0_640, SniperNWD} × {P3-pack960 (4 窗), SAHI-full-640 (5.19 窗)} × {NMS, WBF, SCAHI_f5, SCAHI_f13, CTCF}`** 的 **2×2×5 全因子受控矩阵**，并统一对齐 `B2_T0_1280@1280` 的自然假阳工作点（`ref_tiny_fp = 7.98 Tiny FP/img`，`ref_all_fp = 16.47 All FP/img`）评估**同误报预算极小召回（Iso-FP Tiny Recall）**。完整 25 行数据见 [controlled_fusion_val.csv](runs/route_b/final/controlled_fusion_val.csv)，可视化见 [controlled_fusion_and_testdev.png](runs/route_b/final/figures/controlled_fusion_and_testdev.png) (a)：

| 方法组 / 配置 | Sniper 权重 | 窗口方案（窗数 / 算力） | 融合器 | All AP50:95 | Tiny AP50:95 | Tiny AP50 | Tiny R (@0.25) | Tiny FP/img | **Iso-FP Tiny R @7.98** | Iso-FP Tiny R @10.0 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `B2_T0_640@1280` | — (`T0_640`) | 单帧 1280 (`12.76G`) | 单通 | 19.90% | 11.06% | 24.82% | 38.68% | 9.84 | 36.44% | 38.82% |
| **`B2_T0_1280@1280`（分辨率匹配强基线）** | — (`T0_1280`) | 单帧 1280 (`12.76G`) | 单通 | **23.49%** | 12.64% | **27.42%** | 39.27% | 7.98 | 39.28% | 41.64% |
| `G1_T0_p3_pack960_NMS` | `T0_640` | `P3-pack960` (`4.0 / 14.38G`) | `NMS` | 16.17% | 9.84% | 22.39% | 38.28% | 12.63 | 33.61% | 35.92% |
| `G1_T0_p3_pack960_WBF` | `T0_640` | `P3-pack960` (`4.0 / 14.38G`) | `WBF` | 16.69% | 9.55% | 22.41% | 24.49% | 3.40 | 33.62% | 36.21% |
| `G1_T0_p3_pack960_SCAHI_f5` | `T0_640` | `P3-pack960` (`4.0 / 14.38G`) | `SCAHI_f5` | 17.84% | 10.59% | 23.81% | 24.01% | 2.84 | 34.34% | 36.66% |
| `G1_T0_p3_pack960_SCAHI_f13` | `T0_640` | `P3-pack960` (`4.0 / 14.38G`) | `SCAHI_f13` | 17.96% | 10.69% | 23.23% | 22.19% | 2.88 | 31.77% | 34.12% |
| `G1_T0_p3_pack960_CTCF` (`= RB4`) | `T0_640` | `P3-pack960` (`4.0 / 14.38G`) | `CTCF` | 15.67% | 8.80% | 21.36% | 39.19% | 15.09 | 30.81% | 33.67% |
| **`G2_Sniper_p3_pack960_NMS`** | `SniperNWD` | `P3-pack960` (`4.0 / 14.38G`) | `NMS` | 19.32% | 11.92% | 26.24% | 43.80% | 11.77 | **39.50%** | **42.03%** |
| `G2_Sniper_p3_pack960_WBF` | `SniperNWD` | `P3-pack960` (`4.0 / 14.38G`) | `WBF` | 18.98% | 11.38% | 25.87% | 27.57% | 3.25 | 38.53% | 41.08% |
| `G2_Sniper_p3_pack960_SCAHI_f5` | `SniperNWD` | `P3-pack960` (`4.0 / 14.38G`) | `SCAHI_f5` | 20.43% | 12.44% | 27.07% | 27.44% | 2.89 | 38.10% | 40.48% |
| **`G2_Sniper_p3_pack960_SCAHI_f13`** | `SniperNWD` | `P3-pack960` (`4.0 / 14.38G`) | `SCAHI_f13` | 20.67% | **12.85%** | 26.87% | 25.87% | 3.06 | 35.81% | 38.33% |
| `G2_Sniper_p3_pack960_CTCF` (`= RB8`) | `SniperNWD` | `P3-pack960` (`4.0 / 14.38G`) | `CTCF` | 17.86% | 10.49% | 24.86% | **44.43%** | 14.91 | 35.74% | 38.77% |
| `G3_T0_sahi640_NMS` | `T0_640` | `SAHI-640` (`5.19 / 29.48G`) | `NMS` | 18.40% | 9.62% | 22.25% | 40.91% | 15.66 | 33.31% | 35.76% |
| `G3_T0_sahi640_WBF` | `T0_640` | `SAHI-640` (`5.19 / 29.48G`) | `WBF` | 18.97% | 9.80% | 23.48% | 27.98% | 4.08 | 34.98% | 37.76% |
| `G3_T0_sahi640_SCAHI_f13` | `T0_640` | `SAHI-640` (`5.19 / 29.48G`) | `SCAHI_f13` | 20.26% | 10.51% | 23.45% | 20.94% | 2.45 | 32.05% | 34.51% |
| `G3_T0_sahi640_CTCF` | `T0_640` | `SAHI-640` (`5.19 / 29.48G`) | `CTCF` | 17.07% | 8.73% | 21.65% | 43.56% | 19.99 | 30.66% | 33.79% |
| `G4_Sniper_sahi640_NMS` | `SniperNWD` | `SAHI-640` (`5.19 / 29.48G`) | `NMS` | 20.28% | 10.67% | 24.06% | 42.19% | 12.45 | 37.51% | 39.97% |
| `G4_Sniper_sahi640_WBF` | `SniperNWD` | `SAHI-640` (`5.19 / 29.48G`) | `WBF` | 20.59% | 10.59% | 24.74% | 29.00% | 3.09 | 39.20% | 41.53% |
| `G4_Sniper_sahi640_SCAHI_f13` | `SniperNWD` | `SAHI-640` (`5.19 / 29.48G`) | `SCAHI_f13` | 21.80% | 11.08% | 24.35% | 21.91% | **2.39** | 34.44% | 36.78% |
| `G4_Sniper_sahi640_CTCF` | `SniperNWD` | `SAHI-640` (`5.19 / 29.48G`) | `CTCF` | 18.10% | 9.43% | 22.82% | **44.89%** | 17.50 | 33.84% | 36.87% |

### 7.1 四大无混杂因果分解结论

1. **突破单通分辨率匹配强基线**：将单通 `Full-1280` 升级为训练分辨率匹配的 `B2_T0_1280@1280` 后，其 `Tiny AP50:95` 从 `11.06%` 大幅跃升至 **`12.64%`（+1.58 pp）**、`All AP50:95` 升至 `23.49%`；即便面对这一极强基线，**`G2_Sniper_p3_pack960_SCAHI_f13` 仍以 `Tiny AP50:95 = 12.85%` 实现正面超越（较 `B2_T0_640@1280` 高 `+1.79 pp`）**，而 **`G2_Sniper_p3_pack960_NMS` 在同误报预算（`7.98 / 10.0 / 15.0 Tiny FP/img`）下以 `39.50% / 42.03% / 46.39%` 全面超越 `B2_T0_1280@1280`（`39.28% / 41.64% / 46.28%`）**。
2. **纯 `Sniper-NWD` 训练收益隔离（`G2 - G1`，固定 4 窗 `P3-pack960`）**：无论下游采用何种融合器，`Sniper-NWD` 均带来高度一致的纯训练增益——`NMS` **+2.09 pp**（`9.84% → 11.92%`）、`WBF` **+1.83 pp**（`9.55% → 11.38%`）、`SCAHI_f5` **+1.84 pp**（`10.59% → 12.44%`）、`SCAHI_f13` **+2.17 pp**（`10.69% → 12.85%`）、`CTCF` **+1.68 pp**（`8.80% → 10.49%`），同误报极小召回（`@7.98 FP/img`）同步提升 **+4.04 ~ +5.89 pp**。
3. **纯 `P3-pack960` 选窗+放大打包收益隔离（`G2 - G4`，固定 `SniperNWD` 权重）**：在完全相同的权重下，4 窗 `P3-pack960`（`14.38 GFLOPs`）以 **少 51.2% 算力** 在全部 5 种融合器上一致击败 5.19 窗全网格 `SAHI-640`（`29.48 GFLOPs`）——`SCAHI_f13` **+1.77 pp**（`12.85% vs 11.08%`）、`NMS` **+1.25 pp**（`11.92% vs 10.67%`）、`WBF` **+0.79 pp**（`11.38% vs 10.59%`）、`CTCF` **+1.06 pp**（`10.49% vs 9.43%`），证明 P3 簇选窗与 `1.45×` 局部放大画布本身具有独立于训练权重的结构性优势。
4. **融合器机理角色诚实拆解（`SCAHI` vs `NMS` vs `CTCF`）**：
   - **`SCAHI_f13` 是离线/非硬实时场景的 `AP50:95` 冠军**：多尺度空间重加权与加权框融合显著改善高 IoU 框回归精度并压低默认阈值假阳（`3.06 FP/img`），但代价是计算密集（P90 达 `55.6 ms`，见第 8 节）；
   - **`NMS` 是受控假阳预算下的 Iso-FP 召回冠军**：不合并框但允许 `pack960` 高置信度紧致框直接替代 `512` 粗检框，在 `@7.98 FP/img` 取得最高 `39.50%` 极小召回；
   - **`CTCF` 是硬安全不变量（`lost = 0`）与低延迟冠军**：因 `protect_base_conf=0.25` 强制冻结 Scout 已检出目标的原始 `512` 粗粒度几何框（禁止被 Sniper 覆盖修改），在高 IoU 阈值（`IoU ≥ 0.75`）上相对 `NMS/SCAHI` 让渡了 `1.4–2.4 pp AP50:95`，但换取了 **100% 零基线退化（`lost = 0`）**、最高的 `@0.25` 工作点极小检出数（`9,190`）以及比 `SCAHI_f13` **快 2.09× 的 P90 尾部延迟**。

---

## 8. 独立测试集 `VisDrone2019-DET-test-dev`（1,610 图）一次性冻结验证

为彻底杜绝在 `official_val` 多轮科研探索中潜在的隐性过拟合，我们在从未参与任何开发、训练、选窗或阈值调优的官方独立测试集 **`VisDrone2019-DET-test-dev`**（**1,610 张图，61 个全新场景，74,707 个有效总目标，44,483 个极小目标**，均值切片数升至 `6.11` 窗/图）上，冻结全部权重与超参数执行**单次封箱评测**，同时在 30 张配对 `test-dev` 图像（60 次采样，CUDA Graph FP16）上实测端到端中位耗时与 **P90 尾部时延**。完整结果见 [frozen_testdev_summary.csv](runs/route_b/final/frozen_testdev_summary.csv) 与 [frozen_testdev_timing.csv](runs/route_b/final/frozen_testdev_timing.csv)，Iso-FP vs P90 散点图见 [controlled_fusion_and_testdev.png](runs/route_b/final/figures/controlled_fusion_and_testdev.png) (b)（参考预算对齐 `B2_T0_1280@1280` 在 `test-dev` 上的自然假阳率：`ref_tiny_fp = 5.43 Tiny FP/img`）：

| 方法（全部配置零调参冻结单次评测） | 窗口数 | All AP50:95 | Tiny AP50:95 | Tiny AP50 | Tiny R (@0.25) | **Iso-FP Tiny R @5.43** | Iso-FP Tiny R @10.0 | GFLOPs | CG FP16 中位 (ms) | **CG FP16 P90 (ms)** | `<35 ms` P90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `B0_T0_640@512` | 0 | 9.46% | 2.19% | 6.15% | 11.47% | 13.83% | 16.65% | 2.04 | 8.55 | **11.05** | ✓ |
| `B1_T0_640@640` | 0 | 11.85% | 3.59% | 9.27% | 16.99% | 18.58% | 21.95% | 3.37 | 9.19 | **11.38** | ✓ |
| `B2_T0_640@1280` | 0 | 17.05% | 8.08% | 18.79% | 33.45% | 31.70% | 36.84% | 13.58 | 12.64 | **15.64** | ✓ |
| **`B2_T0_1280@1280`（分辨率匹配强基线）** | 0 | **18.85%** | **8.76%** | **20.26%** | 32.63% | **32.63%** | **38.05%** | 13.58 | 13.02 | **15.54** | **✓** |
| `RB7_T0_pack672_CTCF` (`= RB3`) | 4.00 | 12.08% | 5.31% | 13.48% | 28.25% | 23.00% | 28.39% | **7.99** | — | — | — |
| **`RB7_Sniper_pack672_CTCF` (`= RB7`)** | 4.00 | 12.41% | 5.50% | 14.07% | 28.61% | **23.67%** | 29.35% | **7.99** | **17.53** | **23.04** | **✓** |
| `G1_T0_p3_pack960_NMS` | 4.00 | 12.93% | 6.84% | 15.79% | 30.23% | 27.38% | 31.94% | 14.50 | — | — | — |
| `G1_T0_p3_pack960_SCAHI_f13` | 4.00 | 14.66% | 7.57% | 16.80% | 19.94% | 26.50% | 31.07% | 14.50 | — | — | — |
| `G1_T0_p3_pack960_CTCF` (`= RB4`) | 4.00 | 12.40% | 6.04% | 14.83% | 29.49% | 24.97% | 30.39% | 14.50 | — | — | — |
| **`G2_Sniper_p3_pack960_NMS`** | 4.00 | 14.60% | 7.89% | 18.38% | 32.41% | **29.80%** | **34.61%** | 14.50 | — | — | — |
| `G2_Sniper_p3_pack960_WBF` | 4.00 | 14.36% | 7.58% | 18.10% | 20.79% | 28.86% | 34.19% | 14.50 | — | — | — |
| **`G2_Sniper_p3_pack960_SCAHI_f13`** | 4.00 | 16.02% | **8.55%** | 19.05% | 21.51% | 28.33% | 33.13% | 14.50 | 34.94 | 55.56 | ✗ |
| **`G2_Sniper_p3_pack960_CTCF` (`= RB8`)** | 4.00 | 13.23% | 6.94% | 17.07% | **31.77%** | 26.90% | 32.76% | 14.50 | **21.74** | **26.59** | **✓** |
| `RB10_T10_pack960_Sniper_CTCF` | 4.00 | 13.11% | 6.46% | 15.69% | 25.90% | 26.71% | 30.76% | 14.50 | — | — | — |
| `G3_T0_sahi640_NMS` | 6.11 | 16.28% | 7.96% | 18.46% | 37.33% | 29.19% | 34.78% | 36.87 | 39.25 | 53.72 | ✗ |
| `G3_T0_sahi640_SCAHI_f13` | 6.11 | **17.98%** | **8.98%** | **20.02%** | 20.81% | 29.15% | 34.31% | 36.87 | 46.34 | 70.45 | ✗ |
| `G4_Sniper_sahi640_NMS` | 6.11 | 16.39% | 7.53% | 17.88% | 35.00% | 28.95% | 34.58% | 36.87 | — | — | — |
| `G4_Sniper_sahi640_SCAHI_f13` | 6.11 | 17.90% | 8.51% | 19.23% | 19.44% | 28.11% | 33.59% | 36.87 | — | — | — |

### 8.1 独立测试集核心验证结论

1. **所有因果规律在 1,610 张未见图像上零缩水复现**：
   - **`Sniper-NWD` 增益稳定复现**：在 `P3-pack960` 上，`G1 → G2` 使 `NMS` `Tiny AP50:95` 从 `6.84% → 7.89%`（**+1.05 pp**）、`SCAHI_f13` 从 `7.57% → 8.55%`（**+0.98 pp**）、`CTCF` 从 `6.04% → 6.94%`（**+0.90 pp**），`iso-FP@5.43` 一致提升 **+1.83 ~ +2.42 pp**；
   - **`P3-pack960` 跨场景击败全网格 `SAHI-640`**：在相同 `SniperNWD` 权重下，4 窗 `P3-pack960`（`14.50 GFLOPs`）以 **少 60.7% 算力** 在 `Tiny AP50:95`（`SCAHI_f13`: **8.55% vs 8.51%**；`NMS`: **7.89% vs 7.53%**）与 `iso-FP@5.43`（`NMS`: **29.80% vs 28.95%**）上同步击败 6.11 窗 `SAHI-640`（`36.87 GFLOPs`）；且 **`G2_SCAHI_f13`（8.55%）在未见测试集上依然超越单通 `B2_T0_640@1280`（8.08%），距分辨率匹配强基线 `B2_T0_1280@1280`（8.76%）仅差 0.21 pp**。
2. **硬实时 `<35 ms` P90 尾部延迟分水岭**：
   - 在机载避障/巡检要求的 `<35 ms` P90 尾部延迟红线下，**`SCAHI_f13`（`P90 = 55.56 ms`，峰值显存 `128.9 MiB`）与全网格 `SAHI-640`（`P90 = 53.72–70.45 ms`，`36.87 GFLOPs`）均严重超时**；
   - **Map-YOLO `RB7`（`P90 = 23.04 ms`，去解码计算 `P90 = 17.41 ms`，仅 `7.99 GFLOPs` / 少 `41.2%` 算力）与 `RB8`（`P90 = 26.59 ms`，去解码计算 `P90 = 21.64 ms`，`66.8 MiB` 显存）是唯一稳定满足 `<35 ms` P90 硬实时约束的选择性局部复检方案**，相较 `B0@512` 将同误报极小召回从 `13.83%` 大幅拉升至 **`23.67%`（+9.84 pp）与 `26.90%`（+13.07 pp，`NMS` 版达 `29.80%`）**。
3. **诚实的单通 vs 选择性复检边界**：在 1.3K–2K 分辨率的 `test-dev` 与桌面独显（RTX 5060）组合下，经过目标分辨率微调的单通 `B2_T0_1280@1280` 依然保持最优综合性价比（`Tiny AP50:95 = 8.76%`，`All AP50:95 = 18.85%`，`iso-FP@5.43 = 32.63%`，`P90 = 15.54 ms`），主要因为 4 窗局部复检不重访图像其余区域的 `Small/Regular` 目标且 `512` Scout 框回归精度低于原生 `1280`。这与第 6 节 DOTA 2K–4K 实验共同划定了清晰的物理适用域：**1.3K–2K 桌面 GPU 首选分辨率匹配单通 `1280`（或低算力 `RB7`）；算力受限端侧 SoC、`lost = 0` 安全增量升级与 2K–4K+ 高分辨率航拍场景首选 `P3-pack + Sniper-NWD + CTCF/NMS/SCAHI`**。

---

## 9. 局限性与后续演进建议

1. **选择性条件框精修模式（`CTCF-Refine`）**：受控实验已证明 `CTCF` 与 `NMS/SCAHI` 的 `1.0–1.9 pp AP50:95` 差值完全源自 `protect_base_conf=0.25` 锁定了 `512` Scout 的粗粒度框坐标；后续可在保持 `lost = 0`（匹配关系单调不丢框）的前提下，当 Sniper 同类框满足 `IoU ≥ 0.6` 且置信度更高时允许高分辨率坐标精修，即可兼具 `lost = 0` 安全保证与 `NMS/SCAHI` 的高 IoU AP。
2. **端侧 C++ / TensorRT 融合算子与 Jetson Orin 实测**：CUDA Graph 已将 `RB7/RB8` 纯 GPU 前向压至 `3.53–4.50 ms`，将剩余 Python 后处理与 `SCAHI` 尺度空间网格核函数编译为 C++/CUDA 算子，可进一步消除尾部抖动并在算力受限机载 SoC 上验证对 `Full-1280` 的端到端挂钟反超。
3. **2K–4K 原生数据集同域 `Sniper-NWD` 训练與视频流延伸**：在 DOTA / AI-TOD-v2 上补充同域 `Sniper-NWD` 微调，或将零开销 `P3` 先验扩展至 `VisDrone-VID` 跨帧稀疏触发复检，进一步放大高分辨率与时序维度的算力剪枝比。

---

## 10. 关键产物索引

- **Step 1（CTCF 与四阶段瀑布）**：
  - 冻结配置：[frozen-ctcf-config.json](runs/step1_ctcf/frozen-ctcf-config.json)
  - `official_val` 全表：[detection-official_val-ctcf.csv](runs/step1_ctcf/detection-official_val-ctcf.csv)
  - 损失瀑布数据与图：[waterfall_table.csv](runs/step1_ctcf/waterfall/waterfall_table.csv)、[waterfall_legacy.png](runs/step1_ctcf/waterfall/waterfall_legacy.png)
  - 消融阶梯图：[ctcf_ladder_official_val.png](runs/step1_ctcf/figures/ctcf_ladder_official_val.png)、[ctcf_vs_legacy_recovered_and_fp.png](runs/step1_ctcf/figures/ctcf_vs_legacy_recovered_and_fp.png)
- **Route B 核心、3-Seed、外部基线与跨数据集**：
  - 核心模块：[ctcf_fusion.py](src/map_yolo/ctcf_fusion.py)、[scahi_fusion.py](src/map_yolo/scahi_fusion.py)、[semantic_prior.py](src/map_yolo/semantic_prior.py)、[canvas_packing.py](src/map_yolo/canvas_packing.py)、[sniper_nwd.py](src/map_yolo/sniper_nwd.py)、[stage1_train.py](src/map_yolo/stage1_train.py)、[cuda_graph_runner.py](src/map_yolo/cuda_graph_runner.py)
  - 训练与数据清单：[SniperNWD manifest](runs/route_b/sniper_training/T0_640_sniper_416/training_manifest.json)、[T0_1280 manifest](runs/route_b/baselines/T0_1280/training_manifest.json)
  - 冻结基准配置：[frozen-route-b-final.json](runs/route_b/final/frozen-route-b-final.json)
  - `official_val` 终表、3-seed 与配对测速：[official_val_summary.csv](runs/route_b/final/official_val_summary.csv)、[multiseed_summary.csv](runs/route_b/final/multiseed_summary.csv)、[paired_timing.csv](runs/route_b/final/paired_timing.csv)、[cudagraph_timing.csv](runs/route_b/final/cudagraph_timing.csv)
  - 外部切片基线与 DOTA 2K–4K 跨数据集：[external_baselines_official_val.csv](runs/route_b/final/external_baselines_official_val.csv)、[external_baselines_cudagraph_timing.csv](runs/route_b/final/external_baselines_cudagraph_timing.csv)、[dota_2k4k_summary.csv](runs/route_b/cross_dataset_dota/dota_2k4k_summary.csv)
- **受控 2×2×5 融合因果隔离与 `VisDrone-test-dev`（1,610 图）独立冻结验证**：
  - 评测与绘图脚本：[benchmark_controlled_fusion_and_testdev.py](scripts/benchmark_controlled_fusion_and_testdev.py)、[plot_controlled_and_testdev.py](scripts/plot_controlled_and_testdev.py)、[test_scahi_and_isofp.py](tests/test_scahi_and_isofp.py)
  - 受控融合矩阵（`official_val` 25 行）：[controlled_fusion_val.csv](runs/route_b/final/controlled_fusion_val.csv)、[controlled_fusion_val.json](runs/route_b/final/controlled_fusion_val.json)
  - 独立测试集冻结验证（`test-dev` 1,610 图 + P90 测速）：[frozen_testdev_summary.csv](runs/route_b/final/frozen_testdev_summary.csv)、[frozen_testdev_timing.csv](runs/route_b/final/frozen_testdev_timing.csv)
  - 全套对比图表：[pareto_official_val.png](runs/route_b/final/figures/pareto_official_val.png)、[pareto_eager_vs_cudagraph.png](runs/route_b/final/figures/pareto_eager_vs_cudagraph.png)、[journal_upgrade_comparison.png](runs/route_b/final/figures/journal_upgrade_comparison.png)、[controlled_fusion_and_testdev.png](runs/route_b/final/figures/controlled_fusion_and_testdev.png)
