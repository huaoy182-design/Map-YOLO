# 01. Map-YOLO 项目完整性与科研真实性审查报告

> **审查范围**：`E:\论文\Map-YOLO` 全仓代码（`src/map_yolo/`、`scripts/`、`tests/`）、已冻结实验产物（`runs/route_b/{final,revision,cross_dataset_dota,sniper_training}/`）、现有论文手稿（`paper/`）及历史阶段报告（`ROUTE_B_REPORT.md`、`ROBUSTNESS_REPORT.md`、`STAGE4_REPORT.md`）。  
> **备份保护声明**：原始论文目录 `paper/` 与全部冻结实验产物保持只读不覆盖，本次投稿级完善工作全部在独立目录 `journal_submission/` 中增量完成。

---

## 1. 研究现状总览

| 维度 | 当前状态 | 核验依据 |
|---|---|---|
| 论文初稿与二轮修订版 | 已完成 13 页 IEEEtran 双栏 PDF（`paper/main.pdf`，`717.08 KiB`），0 处 Overfull、0 处未定义引用 | `paper/main.log`、`scripts/compile_paper_tectonic.py` |
| 核心算法实现 | 全部 4 个核心模块（P3 Submodular Selector、2×2 Gutter Mosaic Packing、Sniper-NWD、CTCF / CTCF-Refine）及多形状 CUDA Graph 静态执行均已代码化 | `src/map_yolo/{semantic_prior,canvas_packing,sniper_nwd,ctcf_fusion,cuda_graph_runner,scahi_fusion,scene_bootstrap}.py` |
| 单元测试覆盖 | 251/251 项单元测试全部通过（含 CUDA Graph 数值零误差与 `COCOeval` 向量化一致度 `<1e-10` 测试） | `scripts/test.py` 实测输出 |
| 数据泄漏与划分隔离 | VisDrone 训练集、100 张校准集（`clean_100`，26 场景）、548 张官方验证集（76 场景）、1,610 张 `test-dev`（61 场景）严格按场景隔离，带 SHA-256 校验锁 | `runs/route_b/final/frozen-route-b-final.json`、`runs/route_b/revision/frozen-ctcf-refine.json` |
| 已有但尚未并入论文的真实实验 | Stage-4 复杂环境鲁棒性实验（7 类合成扰动 + 自然低照度 + 自然遮挡 0/1/2 级）已完整落盘但未写入当前论文 | `ROBUSTNESS_REPORT.md`、`configs/stage4/` |

---

## 2. 一致性与真实性核查结果

1. **论文与代码一致性**：
   - `Sniper-NWD` 分类损失解耦标志在 `scale_mode=null`（均匀前景权重 $w_i=1$）下退化为标准掩码归一化，该事实已在当前 `paper/sections/03_method.tex` 中如实澄清，无夸大。
   - `P3 Submodular Selector` 的 $1-1/e$ 理论界仅适用于纯基数约束，代码中额外加入的 pairwise IoU $> 0.35$ 排斥会改变可行域，论文已如实限定该理论界的适用范围。
   - `CTCF` 保护受保护 Scout 框坐标不变在所有验证集与测试集均测得 `lost=0`；`CTCF-Refine` 在 `clean_100` 全部 9 组网格点均出现 `lost=1–9`，论文已如实报告并给出几何反例。
2. **实验数据与原始日志一致性**：
   - 核对 `controlled_fusion_val.csv`、`frozen_testdev_summary.csv`、`frozen_testdev_timing.csv`、`selection_zoom_2x2.csv`、`sniper_nwd_ablation.csv`、`ctcf_refine_summary.csv`、`scene_bootstrap_ci.csv`，论文表 I–X 数值与 CSV 源数据一致（四舍五入至小数点后两位）。
3. **无数据泄漏确认**：
   - `test-dev` 1,610 张图像仅在冻结配置后执行一次评估；`CTCF-Refine` 超参 `(0.55, -0.05)` 仅在 `clean_100` 冻结后在 `official_val` 与 `test-dev` 上单次验证。

---

## 3. 问题分级清单（P0 / P1 / P2 / P3）

### P0（影响论文真实性或有效性的严重问题）
- **无未解决的 P0 缺陷**。此前自审中发现的两项高风险点（`decouple_neg_denom` 在均匀权重下无独立作用；`G2 vs T0_1280@1280` 0.21 pp 点估计缺乏统计检验）均已完成实证补强与诚实修正。

### P1（可能导致国际期刊审稿人拒稿或大修的关键问题）
1. **[P1-1] 缺乏端到端算法伪代码与显式复杂度/收益边界定理**：当前 Section III 有模块公式，但缺少完整推理伪代码（Algorithm 1）、原始像素到画布的统一映射符号、以及“何时多阶段复检比全图高分辨率单次推理更省算力（计算收益不等式）”的定量推导。
2. **[P1-2] 缺乏专门的失败案例分析（Failure Case Analysis）与方法边界图**：尚未从真实预测中挖掘并可视化典型失败模式（低分辨率目标消失、阴影/杂波诱导误选、$K=4$ 预算溢出漏检、高密度饱和、`CTCF-Refine` 边界移位丢帧、以及 `Full-1280` 优于 Map-YOLO 的场景）。
3. **[P1-3] 缺乏参数敏感性曲线与处理像素比例审计**：论文固定报告 $K=4$（VisDrone）与 $K\in\{4,8\}$（DOTA），缺少 $K\in\{0,1,2,4,6,8\}$ 的完整预算敏感性曲线、CTCF/CTCF-Refine 超参敏感性分析，以及“实际处理的高分辨率像素比例 $\rho_{\mathrm{px}}$”、Precision/F1/参数量/峰值显存等完整资源指标汇总表。
4. **[P1-4] 相关工作缺少 2023–2026 年近期代表性顶会/顶刊文献**：当前参考文献缺少 CEASC (CVPR 2023)、CZDet (CVPRW 2023)、FFCA-YOLO (IEEE TGRS 2024)、DAHI (Pattern Recognition 2026) 等直接竞品对比。
5. **[P1-5] 复杂环境鲁棒性实验已存在但未纳入论文**：仓库中已完成的 `ROBUSTNESS_REPORT.md`（7 类合成扰动 + 自然低照度 + 自然严重遮挡）未在论文呈现，导致审稿人容易质疑单阶段 Scout 在恶劣成像条件下的可靠性。

### P2（影响论文说服力与期刊录用档次的问题）
1. **[P2-1] 缺乏独立 Discussion 章节**：当前论文直接从 Experiments 跳到 Conclusion，缺少对“为何在 1360×765 VisDrone 上相对 `T0_1280@1280` 无绝对精度优势，而在更高像素图像（如 DOTA 2K–4.5K）上算力与覆盖优势开始显现”的深度机理解释。
2. **[P2-2] DOTA 跨数据集结果未按分辨率分层检验**：用户指出“超高像素图上复检优势更明显”，可对本地已有的 57 张 DOTA 1.6K–4.5K 图像按分辨率分层统计，直接验证分辨率临界点假说。

### P3（语言、排版与投稿材料细节）
1. **[P3-1] 缺少完整投稿配套材料**：需补齐 Cover Letter、Highlights、数据/代码可用性声明、作者贡献与可复现性核对清单。
2. **[P3-2] 英文学术润色与摘要结构微调**：部分长句可进一步精简，确保 Abstract 严格遵循“背景 → 问题 → 方法 → 核心机制 → 定量结果 → 意义”六段逻辑。

---

## 4. 解决路线

本次工作将通过实际运行补充实验（阶段三）、绘制新增矢量图表与真实失败案例图（阶段四）、重构带 Algorithm 1 与独立 Discussion 的完整论文（阶段五–六）、执行四维模拟审稿与二轮修订（阶段七–八）以及联网核实期刊并生成投稿材料（阶段九），**逐项闭环 P1-1 至 P3-2 全部问题**。
