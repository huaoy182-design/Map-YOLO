# 09. 国际期刊筛选与分级投稿定位策略

> **诚信与核实声明**：下表中的开放获取模式、版面费（APC）与篇幅限制均基于 2025–2026 年出版商官方公开政策联网核实；对于随年度波动的期刊影响因子、最新中科院/JCR 分区及真实审稿周期，本文**绝不编造录用概率或未经实时核验的数值**，凡未在官方当期页面确认的字段均明确标注 `[待官网/JCR实时核实]`。

---

## 1. 候选国际期刊多维度评估表

| 期刊名称 | 出版商 | 开放获取与费用政策（2025–2026 核实） | 篇幅限制（核实） | 研究范围匹配度 | 创新性与实验门槛 | 本文当前匹配差距 | 推荐层级 |
|---|---|---|---|---|---|---|---|
| **IEEE Transactions on Geoscience and Remote Sensing (IEEE TGRS)** | IEEE GRSS | 混合 OA；OA APC **\$2,800 USD**（GRSS 会员 8 折）；传统订阅超出 **10 页**收超页费（约 \$200–\$230/页） | 常规建议 ≤10 页（超页收费） | 高（遥感/航拍小目标检测热门阵地，如 FFCA-YOLO 2024） | 极高：通常要求多遥感数据集（如 DOTA 完整训练、DIOR、AI-TOD）及显著 SOTA 提升 | VisDrone 上相对 Full-1280 无显著 AP 领先，且 DOTA 为零样本车辆子集；当前篇幅 >10 页 | **冲刺（需补 4K+ 完整遥感基准）** |
| **Pattern Recognition (PR)** | Elsevier | 混合 OA；Gold OA APC 约 **\$3,000–\$3,500+ USD**（传统订阅免费） | **严格 20–35 页**（单栏双倍行距 `elsarticle` 模板） | 高（如 DAHI 2026 录用于 PR vol. 171） | 极高：强调强理论/方法原创性与跨检测器家族普适验证 | 单检测器家族（YOLO26n），理论创新偏诊断与系统闭环而非全新表示学习 | **冲刺** |
| **IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (IEEE JSTARS)** | IEEE GRSS | **100% 全 OA**；2025 年起标准 APC **\$1,800 USD** | 无严格硬性页数上限（鼓励精炼） | **极高**：专注对地观测、无人机航拍与遥感应用算法及实证分析 | 中高：看重完整消融、跨数据集迁移、计算成本分析与工程可复现性 | 非常契合当前工作定位（诊断+预算复检+DOTA 迁移+CUDA Graph 实测），差距主要在嵌入式端侧实测 | **主投（首选）** |
| **Journal of Real-Time Image Processing (JRTIP)** | Springer | 混合 OA（传统订阅免费；Open Choice Gold OA 约 **\$2,990 USD**） | 无严格硬性页数上限 | **极高**：直接聚焦实时图像处理、端到端尾延迟（P90）、GPU 静态图优化与精度-延迟权衡 | 中高：核心看重真实硬件端到端时延拆解、内存占用与可复现加速比 | 与本文 Eager vs. CUDA Graph 内核启动下限、2×2 静态打包、P90 < 35 ms 定位**高度吻合** | **主投（并列首选 / 零版面费订阅首选）** |
| **Machine Vision and Applications (MVA)** | Springer | 混合 OA（传统订阅免费；Gold OA 约 **\$2,990–\$3,900 USD**） | 无严格硬性页数上限 | 高：计算机视觉系统、无人机检测、诊断与工程部署实证 | 中等：看重问题清晰、对照公平、失败案例与系统可复现性 | 基本满足录用门槛，无致命短板 | **主投（备选一）** |
| **Signal, Image and Video Processing (SIVP)** | Springer | 混合 OA（传统订阅免费；Gold OA 约 **\$2,990–\$3,900 USD**） | 传统建议约 **8–10 页**（以投稿系统最新指南为准） | 中高：图像/视频检测与轻量加速 | 中等：要求结构紧凑、消融完整 | 需将当前 13–15 页正文精简压缩至 8–10 页以契合篇幅习惯 | **备选** |
| **IEEE Access** | IEEE | **100% 全 OA**；APC **\$2,160 USD**（IEEE 会员 95 折 / 学会会员 8 折） | 无硬性页数限制、无超页费（建议 <20 页） | 高：工程与计算视觉综合实证 | 中等：核心审查方法正确性、实验完整度与可复现性（不苛求单点刷榜 SOTA） | 已完全满足技术完整性要求，需评估预算（\$2,160）及所在单位对 OA 期刊的认定政策 | **备选** |
| **Multimedia Tools and Applications (MTAP)** | Springer | 混合 OA（传统订阅免费；Gold OA 约 **\$3,190 USD / €3,090 EUR**） | 无严格硬性页数上限 | 中：多媒体与目标检测应用 | 中等 | 聚焦度略弱于 JSTARS / JRTIP / MVA | **备选** |
| **IEEE Geoscience and Remote Sensing Letters (IEEE GRSL)** | IEEE GRSS | 混合 OA；OA APC **\$2,800 USD** | **严格 5 页上限**（含参考文献与作者简介，超页直接拒稿） | 高（遥感小目标快报） | 中高：要求单点核心发现高度凝练 | 本文包含大量消融、2×2×5 对照、Bootstrap CI 与 DOTA 迁移，**不适合**强行压缩至 5 页 | **不建议（篇幅结构不匹配）** |

> **分区与审稿周期说明**：各期刊最新中科院分区、JCR Q1/Q2 归属及官方中位初审周期均为动态指标，请投稿前 1 周在 Clarivate JCR、中科院文献情报中心期刊分区表及各期刊官网（Editorial Manager / IEEE Author Portal）执行 `[待官网/JCR实时核实]`。

---

## 2. 三层投稿策略建议

### 第一梯队（主投首选，建议二选一立即准备）
1. **Journal of Real-Time Image Processing (JRTIP, Springer)** — **强烈推荐（尤其在希望免 APC 传统订阅发表时）**：
   - **核心优势**：本文最具差异化的两大硬核贡献——“桌面 GPU Eager 内核启动下限实证 + 固定 2×2 画布多形状 CUDA Graph 0.00 误差静态复放”与“端到端 P90 < 35 ms 实时预算复检”——完美击中 JRTIP 读者与编委最关心的核心议题；且支持传统订阅零版面费、无硬性页数上限。
2. **IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (IEEE JSTARS)** — **强烈推荐（若有 \$1,800 OA 经费且偏重遥感/航拍领域认可度）**：
   - **核心优势**：直接使用当前 `IEEEtran` 双栏格式几乎无需重排，VisDrone 无人机航拍 + DOTA 2K–4.5K 卫星遥感零样本迁移 + 复杂环境鲁棒性（雾霾/低光/阴影/遮挡）完全契合 JSTARS 征稿范围。

### 第二梯队（冲刺档，需先完成下一阶段 B 类工作）
- **IEEE TGRS / Pattern Recognition**：建议在完成“4K–8K 超高像素遥感基准验证 + P2 高分局部头（攻克 $16,000\to 3,664$ 瓶颈）+ 至少两种检测器家族对比”后再冲击，否则在 VisDrone 1360×765 上与 `T0_1280@1280` 统计持平的结论易被顶刊审稿人以“创新幅度不足”拒稿。

### 第三梯队（稳妥备选）
- **Machine Vision and Applications (MVA)**（免 APC 混合 OA）、**Signal, Image and Video Processing (SIVP)**（需精简篇幅）或 **IEEE Access**（\$2,160 OA，审稿节奏快，重实验完整性与诚实披露）。

---

## 3. 本次配套投稿材料选定
考虑到当前手稿已采用标准 `IEEEtran` 双栏排版且同时具备“航拍/遥感应用”与“实时静态图推理”双重特色，本次 `10_Submission_Materials/` 将以 **IEEE JSTARS** 与 **Journal of Real-Time Image Processing (JRTIP)** 为双首选目标，分别提供定制化 Cover Letter、Highlights、数据/代码可用性声明与可复现性核对清单（**未经作者本人授权，绝不执行任何实际投稿操作**）。
