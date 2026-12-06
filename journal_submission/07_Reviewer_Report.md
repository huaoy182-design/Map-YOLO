# 07. 四维严格模拟同行评审报告与二轮核查闭环

> **评审对象**：`journal_submission/06_Revised_Paper/main.pdf`（18 页 IEEEtran 双栏，9 组矢量图、12+ 核心实验表、Algorithm 1、28 篇真实核验文献）  
> **评审标准**：按 IEEE JSTARS / Springer JRTIP / IEEE TGRS 严格审稿标准独立审查，**不迎合作者、直指实质优劣与拒稿风险**。

---

## Reviewer 1：原创性与学术贡献（Originality & Academic Contribution）

- **总体评价**：**Minor Revision（面向 JRTIP / IEEE JSTARS） / Major Revision（面向 IEEE TGRS / Pattern Recognition）**
- **主要优点**：
  1. **问题诊断扎实而非盲目堆模块**：四阶段损失瀑布首次定量定位了 `86.3%` 的传统融合损失源自 Ghost-Box Suicide，这一实证发现对航拍多视角融合研究具有明确启发意义。
  2. **学术诚实度极高**：没有将 `Sniper-NWD` 解耦标志在 `scale_mode=null` 下的退化或与 `T0_1280@1280` 的统计持平包装为“全面领先”，而是以 2,000 次场景级 Bootstrap 置信区间与几何反例（CTCF-Refine 打破 `lost=0`）给出了清晰的科学边界。
  3. **Selection × Zoom 2×2 超线性交互（`+1.92–2.22 pp`）** 提供了清晰的机制解释，超越了简单工程拼接。
- **主要问题（Major Comments）**：
  1. 宏观“粗检→选窗→马赛克打包→精检→融合”范式与 ClusDet、UFPMP-Det、CZDet、DAHI 同属一大类，创新点集中在**诊断、零丢失保留边界与静态图系统闭环**，而非全新的表征学习理论；若投向顶级理论/遥感主刊（如 PR / IEEE TGRS），审稿人可能以“方法范式原创度偏工程系统化”提出质疑。
  2. 局部识别阶段仍存在 $16{,}000 \to 9{,}389 \to 3{,}664$ 的显著衰减，说明 Sniper-NWD 虽有提升（含 `+0.37–0.49 pp` NWD 净增益），但尚未从根本上解决极小目标局部特征表征瓶颈。
- **次要问题（Minor Comments）**：
  1. 文献中 DAHI (`suarez2026dahi`) 使用了简称标题，投稿前建议按 Elsevier 官方网页补全长标题以防出版校对退修。
- **可能导致拒稿的原因**：若错投要求“VisDrone SOTA 刷榜 + 多检测器家族”的顶刊（TGRS / TIP / PR），极易因 VisDrone 上未显著超越 `T0_1280@1280` 而被拒。
- **修改建议**：在 Cover Letter 与 Abstract 中始终锚定“诊断驱动 + 零丢失保留 + 静态图尾延迟控制 + 高分辨率可扩展性”，主投 **JRTIP** 或 **IEEE JSTARS**。

---

## Reviewer 2：实验设计、公平性与真实性（Experimental Design, Fairness & Authenticity）

- **总体评价**：**Accept with Minor Revision（面向 JRTIP / IEEE JSTARS）**
- **主要优点**：
  1. **实验控制极其严格**：采用场景级隔离（Train / `clean_100` / `official_val` / 冻结 `test-dev` 1,610 张）、SHA-256 锁定、零测试集调参、同前向 `2×2×5` 因子实验与分辨率匹配全图 1280 强基线，杜绝了“训练收益冒充切片收益”的常见学术陷阱。
  2. **统计与边界完备**：补充了 $B=2{,}000$ 配对场景级 Bootstrap 95% CI、$K\in\{0,1,2,4,6,8\}$ 预算敏感性、DOTA 1.6K–4.5K 分辨率分层、Stage-4 复杂环境鲁棒性（明确区分合成扰动与自然低照度/遮挡）以及 6 类真实失败案例图（Fig. 9）。
- **主要问题（Major Comments）**：
  1. **DOTA 超高分分层样本量较小**：`2500–4500 px` 层仅含 18 张图与 277 个极小车辆，且属于跨图群描述性对比，不足以单独宣称“在 4K–8K 图上形成压倒性优势”。（*核查：论文 Section IV 与 Section V 已明确限定为描述性先导证据并指出 18 张样本量限制，未过度宣称。*）
  2. **Sniper-CIoU vs. Sniper-NWD 消融与检测器家族单一**：损失消融仅在 seed 42 单次训练对比，且全部实验局限于 YOLO26n 单一检测器家族；鲁棒性实验仅针对 512 Scout，而非端到端 RB8 完整流程。
  3. **硬件平台单一**：端到端 P90 时延仅在 RTX 5060 Laptop GPU 实测，缺少 Jetson Orin 等真实机载嵌入式平台数据。
- **修改建议**：保持当前高度诚实的 Scope & Limitations 表述，切勿删除任何关于单硬件、单检测器家族或 18 张超高分样本的限制说明。

---

## Reviewer 3：算法、数学推导与计算复杂度（Algorithm, Math & Complexity）

- **总体评价**：**Accept with Minor Revision**
- **主要优点**：
  1. **符号体系统一且与代码严格对齐**：新增的 Algorithm 1 与 Section III-G 清晰给出了降采样尺度 $s_{\mathrm{scout}}$、四阶段条件概率召回传递链（无需独立性假设）、名义高分像素处理比例 $\rho_{\mathrm{px}}(K) = K w_c h_c / (HW)$、步进画布 FLOPs 公式 $F_{\mathrm{Map}}(K) = F_{\mathrm{scout}}(S_0) + \lceil K/4 \rceil F_{\mathrm{sniper}}(S_c)$ 以及墙钟延迟收益不等式 $T_{\mathrm{dispatch}} + T_{\mathrm{aux}} < \Delta T_{\mathrm{fwd}}$。
  2. **几何反例极具说服力**：在 Section III-E(d) 中用单位宽矩形 1/3 位移的解析构造严格证明：即使裁剪框与 Scout 框重叠度趋近于 1，也无法保证保住 $\mathrm{IoU}=0.50$ 边缘的真值匹配，并与 Fig. 9(e) 的真实案例（$\mathrm{IoU}: 0.73 \to 0.43$）形成闭环。
- **次要问题（Minor Comments）**：
  1. $\rho_{\mathrm{px}}(K)$ 为未去重叠加的名义像素比（在 $K=8$ 或重叠切片时可超过 1.0），论文已在正文明确说明，建议保持该定义以免读者误解为像素并集覆盖率。
  2. P3 次模选窗的 $1-1/e$ 经典界因加入 `IoU > 0.35` 排斥而不再严格成立，正文已准确限定其适用前提，无数学漏洞。

---

## Reviewer 4：论文表达、可复现性与期刊匹配度（Writing, Reproducibility & Journal Fit）

- **总体评价**：**Accept with Minor Revision（JRTIP / IEEE JSTARS）**
- **主要优点**：
  1. **排版与图表达到发表水准**：18 页 IEEEtran 编译零 `Overfull \hbox`/`\vbox`、零未定义引用；9 组矢量图配色统一（色盲友好）、信息密度高，Fig. 8(b) 图例遮挡已在二轮检查中修复。
  2. **学术英文克制规范**：全文避免 `groundbreaking` / `revolutionary` 等夸大形容词，所有统计差异均与 Bootstrap 置信区间一致，逻辑结构（Abstract → Intro → Related Work → Method + Alg. 1 + III-G → Experiments → Discussion → Conclusion）完整流畅。
  3. **可复现性极强**：251 项自动化单元测试、冻结 SHA-256 校验与完整阶段耗时/显存/参数量（`2.54M`）审计表远超同类论文平均水平。
- **次要问题（Minor Comments）**：
  1. 当前篇幅 18 页非常适合 **JRTIP**、**IEEE JSTARS**、**MVA** 与 **IEEE Access**（均无硬性页数上限）；但若改投 **IEEE TGRS**（超 10 页收超页费）或 **SIVP**（建议 8–10 页），需另行精简表格或将部分补充实验移入 Supplementary Material。

---

## 二轮审查闭环核对（Post-Review Verification）

| 审稿发现项 | 严重程度 | 核查与处理结果 |
|---|---|---|
| `05_discussion.tex` 中 `\mathbb{E}` 导致离线 `msbm10.pfb` 缺失 | 排版阻断 | ✅ 已按 IEEE 规范改为 `\mathrm{E}` 并成功离线编译 18 页 `main.pdf` |
| `Fig. 8(b)` 右上角 GFLOPs 图例遮挡 `Full SAHI-640` 数据点 | 次要视觉缺陷 | ✅ 已将图例移至右下角空白处，重渲染 `fig8` 并视觉复核零遮挡 |
| 全部表格与正文交叉引用、公式编号、Overfull 检查 | 排版质量 | ✅ `main.log` 核验 **0 处 `Overfull \hbox`、0 处 `Overfull \vbox`、0 处未定义引用** |
| VisDrone 统计持平、DOTA 18 图样本量、单硬件/单检测器边界 | 诚实性底线 | ✅ 已在 Abstract、Section IV、Section V Discussion 与 Conclusion 全面如实披露，无任何夸大 |
| 下一阶段超高像素验证与三大优先方向（P2/CTCF-Refine/动态预算） | 未来工作边界 | ✅ 严格写入 Section V-D Future Research Directions 与 `11_Research_Progress.md`，未混充已完成成果 |
