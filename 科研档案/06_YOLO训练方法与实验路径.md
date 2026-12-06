# Map-YOLO 的 YOLO 训练方法与实验路径

记录日期为 2026-12-04。检索范围为 2024-01 至 2026-12，以 2025–2026 年公开的 YOLO 检测训练和航拍极小目标文献为主，并保留少量定义评价方法的早期研究。使用“YOLO26 training / assignment / optimizer”“VisDrone tiny object training / augmentation”“aerial small object loss / calibration”等组合检索官方文档、原始论文和预印本。这是按方法族组织的调查，来源的技术路线和结果需分别核对，覆盖范围有限。

## 方法如何用于本项目

| 方法族 | 证据与原理 | Map-YOLO 可执行对照 |
|---|---|---|
| 预训练与域内迁移 | 从通用权重改为同域数据微调；项目中训练更充分的 T0 权重在同一类全图 1280 归档评价上表现更好。训练数据量、轮数和初始化同时变化，已有数据无法拆出各自的贡献。 | 训练初始权重统一为 `T0_640/weights/last.pt`，记录 SHA-256。分辨率和评估阈值是独立变量。[高召回训练报告](../HIGH_RECALL_TRAINING_REPORT.md) |
| 优化器和日程 | YOLO26 提供 MuSGD，原项目 T0 使用 AdamW。显式设置优化器、学习率、预热及更新次数，避免自动选择改变多个变量。 | 后续分别检查优化器与学习率日程，以相等的调参预算给各优化器设置工作点。短跑失利只能筛除该配方，不能否定优化器。 [YOLO26 官方训练说明](https://www.ultralytics.com/blog/how-ultralytics-yolo26-trains-smarter-with-progloss-stal-and-musgd) · [训练参数](https://docs.ultralytics.com/modes/train/) |
| Mosaic、MixUp 和训练末期分布 | Mosaic 扩展尺度与上下文；`close_mosaic` 在末段关闭混合增强，使训练分布接近自然输入。 | 首轮只比较 `close_mosaic=0/2`。通过后再比较更长训练和不同关闭比例。 [Ultralytics 训练文档](https://docs.ultralytics.com/modes/train/) |
| 航拍和环境增强 | CASA-Net 同时改变分配器、特征和航拍增强。YOLO-ROSS 将退化鲁棒性和结构联合设计；论文整体收益不能直接归给任一组件。 | 复用项目已有低照、雾、模糊等配置，按条件分别消融。真实自然遮挡单列，合成扰动单列。[CASA-Net](https://www.mdpi.com/2072-4292/18/14/2327) · [YOLO-ROSS](https://www.mdpi.com/2072-4292/18/17/2997) · [项目鲁棒性报告](../ROBUSTNESS_REPORT.md) |
| 重采样、困难样本与类别平衡 | AD-Det 将小目标局部增强与动态类别平衡 Copy-Paste 组合。检测训练数据选择的研究也使用图像级难度来筛样。 | 仅训练池内做困难图像重复、稀有类采样或实例拷贝，逐项消融。按总更新次数配平，记录每张训练图的实际重复次数。边界无效框和忽略区保留。 [AD-Det 预印本](https://arxiv.org/abs/2504.05601) · [CVPRW 数据选择](https://openaccess.thecvf.com/content/CVPR2024W/VDU/papers/Zhou_Optimizing_Object_Detection_via_Metric-driven_Training_Data_Selection_CVPRW_2024_paper.pdf) |
| 多尺度、局部切片与课程 | SNIP 在不同尺度选择适用的监督，SNIPER 用高效局部片段训练。近期可微分辨率分配工作进一步研究窗口预算。 | 将相同裁剪窗口和验证输入分布用于对照，先检验全图初始化的裁剪专用微调。训练窗口可使用 GT 或训练池候选，正式推理只能使用图像及预测信号。窗边被截断的实例标为忽略，按场景拆分。 [SNIP](https://arxiv.org/abs/1711.08189) · [SNIPER](https://arxiv.org/abs/1805.09300) · [Differentiable Resolution Allocation](https://www.mdpi.com/1424-8220/26/19/6157) |
| 标签分配与双头监督 | YOLOv10 有一致双分配机制，YOLO26 文档描述 ProgLoss 和 STAL。CASA-Net 提出增强的小目标分配。论文名词与本机实现需逐项核对。 | 先沿用本机 YOLO26 双头及项目已测试的忽略策略。新分配只在诊断证实正样本不足时单独研究，分别审计一对一与一对多分支。 [YOLOv10 原始论文](https://arxiv.org/abs/2405.14458) · [YOLO26 官方说明](https://docs.ultralytics.com/models/yolo26/) |
| 尺度损失、边界框回归与不确定性 | UGS 在小目标上研究不确定性感知的梯度稳定，Scale-Adaptive Loss 预印本研究按尺度调节监督。这些方法的收益依赖原始训练和基线。 | 先看目标已被窗覆盖时的低置信、错类、定位失败比例。若定位误差主导才单独引入一种损失；若是分类混淆，先测试校准和训练采样。 [ICCV 2025 UGS](https://openaccess.thecvf.com/content/ICCV2025/papers/Sun_Uncertainty-Aware_Gradient_Stabilization_for_Small_Object_Detection_ICCV_2025_paper.pdf) · [尺度自适应损失预印本](https://arxiv.org/abs/2511.09891) · [项目尺度对照](../SCALE_SPECIALIZATION_REPORT.md) |
| 蒸馏与伪标签 | 大模型教师可给轻量 YOLO 提供类别或定位监督；师生方案可能扩大错误伪标签和场景泄漏。 | 等监督对照稳定后固定全图 1280 教师，仅在训练池生成软标签。以同等数据和步数的无蒸馏学生为对照，分开记录已有标签与新增伪标签。 [ICCVW 2025 检测蒸馏](https://openaccess.thecvf.com/content/ICCV2025W/AICity/papers/Duong_Augmentation_Distillation_and_Optimization_A_Practical_Pipeline_for_Fisheye_Object_ICCVW_2025_paper.pdf) |
| 模型容量和架构 | YOLOv12 经注意力提高建模能力，YOLO-ROSS 和 SET 考察航拍纹理及频域信号。项目现有 n/s/m 测试已提供容量对照。 | 保留原 YOLO26n。只有统一训练策略在独立场景成立后，额外比较同一监督与预算下的模型容量。 [YOLOv12](https://arxiv.org/abs/2502.12524) · [CVPR 2025 SET](https://openaccess.thecvf.com/content/CVPR2025/papers/Sun_SET_Spectral_Enhancement_for_Tiny_Object_Detection_CVPR_2025_paper.pdf) · [阶段四报告](../STAGE4_REPORT.md) |
| 部署量化 | 低精度推理与量化感知训练会变动部署误差，需要分别验收。 | 模型及阈值冻结后，对比 FP32、FP16、INT8；INT8 有可重复的精度退化才比较 QAT，设备与后处理固定。 [Ultralytics 导出文档](https://docs.ultralytics.com/modes/export/) |

## 执行顺序和停止条件

1. **首轮训练与流程验证。** 复用按同一清单冻结的 192 张训练图和 24 张监测图，两个实验臂同为 YOLO26n、640、4 轮、batch 8、种子 142、AdamW、AMP。模型初始权重和标签校验值必须一致。A 全程使用 `mosaic=0.5`，B 只在最后两轮关闭 Mosaic。最终用固定轮次 `last.pt` 做评价。4 轮属于可运行性与方向筛查。
2. **迁移验证且避免反复挑选正式集。** 保留 0.25 工作点指标与从 0.001 收集的 AP 指标。参数集用每图同类 FP≤10 选择常规目标同类召回最高的工作点，冻结后应用在开发集。若高于误报预算、常规召回不升或极小 AP 明显下降，不升格为正式配方。阶段一需要报告常规及较大目标同类召回和每图误报，补检分支另报极小 AP 与找回率。极小使用 640 参考尺度 `<12 px`，常规及较大使用 `≥24 px`。
3. **验证局部微调能否减少补检错类与低置信。** 用相同权重起点和训练步数比较自然全图微调与匹配窗口上下文的局部微调，先冻结一批候选窗口。分开统计强全图 1280 已检出对象与漏检对象，在统一预算下评价多找回几个对象、增加几个误报。把窗口选择作为后续独立变量。
4. **只扩大有可重复收益的训练策略。** 按场景留出调参与开发图像，使用至少三个固定种子复核候选；同一训练种子配对，不把重复推理当成新样本。固定主要指标与门槛后才运行正式验证集。大幅扩展前记录图像聚类的配对区间，来源序列清楚时用场景或序列为聚类单位。整套方案最终与同权重全图 1280、同预算 SAHI 比较。

## 初始复现指令

在项目根目录运行。第一行只检查现有数据和 CUDA。第二行开始训练与评估，产物写入 `runs/opencode-yolo-20261204/pilot/`。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/run_yolo_training_pilot.py
.\.venv\Scripts\python.exe -B -X utf8 scripts/run_yolo_training_pilot.py --run
```

[冻结配置](../configs/yolo_training_pilot.json) · [训练入口](../scripts/run_yolo_training_pilot.py)
