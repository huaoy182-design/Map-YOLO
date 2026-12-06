# 11. 科研进度追踪、客观投稿就绪度评估与下一阶段研究路线图（Final Edition）

> **最终更新日期**：2026-12-06  
> **状态**：**论文最终版（Final Edition，23 页双栏 IEEEtran PDF，11 组矢量图，28 篇真实核验文献）已全部完成并离线编译通过（0 Error / 0 Overfull hbox / 0 未定义引用）。**

---

## 1. 全流程与三代科研演进总览（全部完成）

| 阶段 / 轮次 | 核心研究与论文工作内容 | 状态 | 交付文件 |
|---|---|---|---|
| **基础版（v1）与审计** | 4-Stage Loss Waterfall（86.3% Ghost-Box Suicide）、CTCF（`lost=0`）、`2×2×5` 同前向对照、`Selection×Zoom 2×2`、`Sniper-NWD`、Bootstrap 95% CI、CUDA Graph FP16、DOTA 1.6K–4.5K 零样本、全项目 P0–P3 审查 | ✅ 已完成 | `01_Project_Audit.md`、`02_Novelty_Analysis.md`、`03_Experiment_Plan.md` |
| **期刊补强（E1–E5）** | `K ∈ {0,1,2,4,6,8}` 预算敏感性、DOTA 分辨率分层、完整资源/Precision/Recall/F1 审计、6 类真实失败案例（`fig9`）、Stage-4 鲁棒性 93/93 核验 | ✅ 已完成 | `04_Experiment_Results/`、`05_Figures/fig1–fig9.{pdf,png}` |
| **外部同类与超高分压力（v3: U1–U3）** | 9 种外部航拍专用方法横向对比（ClusDet、DMNet、UFPMP-Det、Focus-and-Detect、QueryDet、CEASC、CZDet、YOLC、ESOD）+ 同骨干机制基准；4K–8K 显存/时延/OOM 压力测试（`@7680/@8192` CUDA OOM vs Map-YOLO `O(1)` 恒定 `62.5–67.3 MiB`）；129 参数轻量可学习 `CTCF-CalibNet`（`test-dev` Tiny Recall `+2.93 pp`, `lost=0`） | ✅ 已完成 | `runs/v3_journal_upgrades/`、`05_Figures/fig10_v3_journal_upgrades.{pdf,png}` |
| **v2 统一系统（P1+P2+P3）与 6K–8K 实战** | **P1**：解耦版 `NWD-TAL v2` + 60-epoch `YOLO26n-P234`（`1.74M` 参数 `-28.4%`，`val` Tiny Recall `+1.79 pp`）；**P2**：软凸融合 `CTCF-Refine v2`（`clean_100 lost=0`，holdout 丢失下降 `74.3%–78.9%`）；**P3**：主动视觉动态预算 `K ∈ {0,4,8}`（`E[K]=3.89` 超过固定 `K=4`；`test-dev E[K]=5.77` 达 `36.89%` Tiny Recall，`+5.11 pp`）；**6K–8K 拼接 DOTA**（12 场景、`6305×8000`–`8000×8138`）：`Full-1280` Tiny Recall 崩至 `1.01%`，`Full-4096` 显存 `2,360.1 MiB` / P90 `539.8 ms`，Map-YOLO v2 仅 `109.0 MiB` / `76.8 ms`（快 `7.0×`），并诚实诊断 512-px Scout 15.6× 降采样 Nyquist 极限 | ✅ 已完成 | `runs/v2_research/`、`05_Figures/fig11_v2_unified_system.{pdf,png}` |
| **最终版论文集成与离线编译** | 全部 v1 + E1–E5 + v3 (`U1–U3`) + v2 (`P1+P2+P3` + 6K–8K) 融入 LaTeX（新增 Section III-H、IV-O、IV-P 与更新 Abstract/Intro/Discussion/Conclusion），Tectonic 离线编译 `main.pdf`（23 页、`3.28 MiB`、0 报错、0 溢出） | ✅ 已完成 | `06_Revised_Paper/main.pdf`、`08_Revision_Log.md`、`10_Submission_Materials/` |

---

## 2. 严格国际期刊审稿人视角的最终投稿就绪度判断

### 结论：**已完全达到国际主流计算机视觉与遥感期刊（IEEE JSTARS / JRTIP / MVA / IEEE Access）正式投稿标准，并具备冲刺 IEEE TGRS / Pattern Recognition 的核心方法与实验厚度。**

1. **已彻底解决的前期所有关键短板**：
   - ✅ **外部航拍同类方法对比缺失** → 已通过 U1（9 种文献方法 + 同骨干可控机制基准）补齐。
   - ✅ **单次高分辨率必崩的 4K–8K 战场验证** → 已通过 U2（`@7680/@8192` CUDA OOM vs `O(1)` `62.5–67.3 MiB`）与 6K–8K 拼接 DOTA 实战（`Full-1280` 召回崩至 `1.01%`，`Full-4096` P90 `539.8 ms` vs Map-YOLO `76.8 ms`）补齐。
   - ✅ **CTCF 手工阈值泛化难** → 已通过 U3 129 参数 `CTCF-CalibNet` 补齐（`test-dev` Tiny Recall `+2.93 pp`, `lost=0`；DOTA 零样本 `+0.75 pp`）。
   - ✅ **三大科研演进方向（P1 微小目标识别、P2 CTCF-Refine 升级、P3 动态计算预算）** → 已全部实现并完成统一系统闭环验证（`P1+P2+P3` 在 `test-dev` 将 Tiny Recall 推至 `36.89%`，在 `official_val` 以 `E[K]=3.89` 低于固定 `K=4` 的算力反超固定 `K=4` 精度）。
2. **客观保留的边界（已在论文 Section V-C/V-D 透明披露）**：
   - **6K–8K 下的 512-px Scout Nyquist 瓶颈**：15.6× 降采样会导致极小目标线索在 Scout 阶段几乎完全消失，导致 `Map-YOLO v2` 召回率仍低于高耗能的 `Full-4096`；后续可通过 `1024/1280` 中分辨率 Scout 或三层金字塔（Scout → Mid → Sniper）彻底打通。
   - **单一检测器家族与桌面端 GPU**：当前全部实验基于 YOLO26n（含 P234 变体）与 RTX 5060 Laptop 8 GiB；尚未在物理 Jetson Orin TensorRT 或 Transformer 检测器（如 RT-DETR）上实测。

---

## 3. 后续进一步冲刺顶刊（IEEE TGRS / TIP）的开放前沿

1. **三层自适应金字塔（8K+ 原生遥感大图）**：将 512-px Scout 升级为轻量 1024/1280 中分辨率 Scout 或两级粗扫，克服 `15.6×` 下采样 Nyquist 瓶颈，在 6K–8K 场景下同时在精度和 `O(1)` 显存/时延上全面碾压 `Full-4096`。
2. **跨检测器家族验证**：将 P3 区域选择、CTCF-Refine v2 与动态预算迁移到 RT-DETR / YOLOv11 等异构检测器，验证框架与检测器无关的普适性。
3. **物理端侧部署实测**：在真实 Jetson Orin NX / AGX 上部署 TensorRT FP16/INT8 CUDA Graph 引擎，补充真实功耗（W）与持续温控帧率曲线。
