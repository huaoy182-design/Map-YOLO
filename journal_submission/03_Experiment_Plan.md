# 03. 补充实验方案与执行优先级

本方案严格遵循“优先复用已冻结权重与推理结果、避免无意义重复训练、零测试集调参、全量留痕”原则，将补充实验分为 **A 类（本次立即执行，基于现有冻结模型与本地数据）** 与 **B 类（下一阶段大周期研究，需新数据集或新网络重训）**。

---

## A 类：本次立即执行的补充实验（总计预估 ~4–6 分钟 GPU/CPU，显存 < 2 GB，磁盘 < 50 MB）

| 编号 | 实验名称 | 目的与对应审稿缺口 | 复用资产 | 预估开销 | 输出文件（`04_Experiment_Results/`） |
|---|---|---|---|---|---|
| **E1** | **窗口预算敏感性扫描（$K \in \{0, 1, 2, 4, 6, 8\}$）** | 填补 P1-3（参数敏感性曲线），量化 VisDrone `official_val` 上不同预算 $K$ 对应的 Missed-Tiny Coverage、Tiny AP50:95、Tiny AP50、Tiny Recall、Iso-FP Tiny Recall、实际高分辨率像素处理比例 $\rho_{\mathrm{px}}$ 与理论 GFLOPs | 复用冻结 `T0_512` Scout、`SniperNWD`（seed 42）及冻结 `CTCF`（$\tau=0.20$）与 `NMS` | ~2.5 min GPU + CPU，VRAM < 1.5 GB | `k_budget_sensitivity.csv` / `.json` |
| **E2** | **DOTA 1.6K–4.5K 分辨率分层分析 & 计算收益边界验证** | 填补 P2-2 与第四阶段理论验证：将本地 57 张 DOTA 图像按长边分辨率分层（如 `1600–2499 px` vs `2500–4500 px`），直接检验“超高像素图上全图 1280 退化 vs Map-YOLO 复检优势”假说，并计算精确高分辨率像素比例 $\rho_{\mathrm{px}}$ | 复用 `runs/route_b/cross_dataset_dota/` 与本地 DOTA 标注及推理日志（零重训） | ~1.5 min GPU/CPU，VRAM < 1.5 GB | `dota_resolution_stratified.csv` / `.json` |
| **E3** | **完整资源与检测指标全量审计表** | 填补 P1-3（4.5 节要求）：汇总 Precision、Recall、F1、mAP@0.5、mAP@0.5:0.95、AP_small、Tiny Recall、FPS、E2E 延迟（均值/中位数/P90）、FLOPs、参数量（Params）、峰值显存（Peak VRAM）、平均窗数与**实际高分辨率像素处理比例 $\rho_{\mathrm{px}}$** | 汇总现有 `official_val`、`frozen_testdev`、`cudagraph_timing` 日志并精确计算 Params 与 $\rho_{\mathrm{px}}$ | < 15 s CPU | `complete_resource_and_metrics_audit.csv` / `.json` |
| **E4** | **真实失败案例自动挖掘与可视化（6 类失败模式）** | 填补 P1-2（4.6 节失败案例分析）：从 `official_val` / `test-dev` 真实预测结果中筛选并可视化 6 类典型失败样本（1. 低分消失；2. 杂波/阴影诱导无效裁剪；3. $K=4$ 预算溢出漏检；4. 高密度目标拥挤；5. `CTCF-Refine` 边界微移丢帧；6. `Full-1280` 显著优于 `RB8` 的帧） | 复用冻结预测与真值标注，脚本自动化筛选并绘制高分辨率对比图 | ~30 s GPU/CPU | `failure_cases_manifest.json` + `05_Figures/fig7_failure_cases.{pdf,png}` |
| **E5** | **已有 Stage-4 复杂环境鲁棒性结果核验归档** | 填补 P1-5（4.4 节鲁棒性）：核对 `ROBUSTNESS_REPORT.md` 与 `runs/stage4/` 原始结果，提取干净/7 类合成扰动/自然低照度/自然遮挡 0–2 级汇总表并入论文 | 复用 `ROBUSTNESS_REPORT.md` 与 Stage-4 冻结日志（零重训） | < 10 s CPU | `robustness_summary_verified.csv` |

---

## B 类：下一阶段中长期实验（不纳入本次投稿宣称，记录于 `11_Research_Progress.md`）

| 编号 | 研究方向 | 预估资源与周期 | 科研价值 |
|---|---|---|---|
| **F1** | **超高像素数据集（4K–8K：xView / SODA-A / 完整 DOTA-v2.0 高分切片）跨数据集验证** | 需下载 10–30 GB 数据集，推理 ~1–2 h | 直接验证用户假说：在 4K–8K 图像上全图 1280 严重欠采样，Map-YOLO 仅需微调 $(K, \text{crop size})$ 即可形成显著优势 |
| **F2** | **第一优先级：提升局部极小目标识别率（P2 高分检测头 + RFLA/SimOTA 小目标标签分配 + 上下文保留）** | 需修改 YOLO26n 结构并重训 30–100 epoch（约 4–8 h GPU，显存 6–8 GB） | 攻克 $16,000 \to 9,389 \to 3,664$ 的核心局部识别瓶颈 |
| **F3** | **第二优先级：下一代 CTCF-Refine（软门控/不确定度加权精修或双假设保留）** | 校准与评测 ~30 min | 进一步收窄 `lost` 成本同时保持或扩大 AP50:95 收益 |
| **F4** | **第三优先级：动态计算预算（Active Vision：$\max_{\pi}\mathbb{E}[U_{\mathrm{detection}}-\lambda C_{\mathrm{compute}}]$，每图自适应 $K\in[0,16]$）** | 策略网络/停止准则设计与训练 ~2–4 h GPU | 解决空旷场景算力浪费与极密集场景覆盖不足，实现真正自适应推理 |
| **F5** | **嵌入式端侧部署（Jetson Orin / TensorRT + C++ 融合）与多检测器家族（RT-DETR / YOLOv11）验证** | 需嵌入式硬件与跨家族重训 | 补齐硬件平台与检测器家族泛化边界 |
