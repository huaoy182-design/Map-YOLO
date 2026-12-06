# OpenCode 协作与 YOLO 训练阶段记录

## 阶段 0　工作环境和边界

- OpenCode CLI `1.19.6` 与桌面版会话数据库结构不兼容。使用独立数据库后，`odyfree/gemini-4-hydrogen-单u1M支持工具` 连通测试实际返回 `READY`。
- 默认沙箱出现 `ENOTFOUND`。自动审批随后拒绝了包含本地实验设计的研究提示；改以隔离目录仅提交公开文献检索，项目配置、原始数据和权重留在本地。
- PyTorch `2.15.0+cu132`、CUDA `13.2`、Ultralytics `8.4.219`，设备为 RTX 5060 Laptop GPU。数据清单、训练标签和留出集分离检查已通过。阶段四、尺度专项和多分辨率相关测试通过 15 项。

## 公开文献调研

指定模型实际调用了 5 次 `webfetch`，其中 Ultralytics 训练文档读取成功，另 4 次返回网络传输错误。后续模型请求被上游以不支持 `grep_search` 中止。用本地独立核对的一手公开来源作为证据输入，禁用工具后，同一模型成功输出比较表与三步实验路线。保留[工具调用事件](../runs/opencode-yolo-20261204/public-research.events.jsonl)与[模型原始综述](../runs/opencode-yolo-20261204/public-synthesis.md)。

项目采用同阶段单因素对照。模型综述把量化与增强放在同一个阶段，项目实际将量化推迟到部署阶段，并单独比较精度损失。补检训练优先验证与部署一致的局部输入分布，再决定是否增加尺度损失或修改结构。

## 阶段 1　实验设计与未继续训练的参考点

首轮两臂共用 192 张训练图、24 张监测图、YOLO26n 域内权重、640 输入、4 轮、batch 8 和种子 142。各臂计划 96 个训练批次。A 维持 Mosaic 概率 0.5，B 在末两轮关闭。参数集与开发集各 50 张。只在参数集找满足每图同类误报 ≤10 的工作点，并冻结应用到开发集。

以下是本轮用 `T0_640` 初始化权重实际推理得到的起点，均按 640 有效尺度定义极小 `<12 px`、常规及较大 `≥24 px`。召回和误报采用参数集锁定的置信度 0.30。AP 从 0.001 的低阈值预测计算。

| 拆分 | 极小 AP50:95 | 常规及较大 AP50:95 | 常规及较大同类召回 | 每图同类误报 |
|---|---:|---:|---:|---:|
| 参数集 | 4.76% | 23.74% | 64.86% | 9.88 |
| 开发集 | 4.43% | 31.35% | 67.42% | 10.58 |

同一工作点迁移到开发集后超出 10 FP/图，训练结果将同时报告两组独立数据上的预算是否满足。起点实测独立于首轮训练，原始预测与指标保存在 `runs/opencode-yolo-20261204/reference/evaluation/T0_640_reference/`。

[调研与执行路线](06_YOLO训练方法与实验路径.md) · [冻结训练配置](../configs/yolo_training_pilot.json) · [训练入口](../scripts/run_yolo_training_pilot.py)

## 阶段 2　OpenCode 实际启动的双臂训练

指定模型调用 OpenCode `bash` 工具运行白名单内的本地启动器，返回 `TRAINING_COMPLETED`。两臂都完成 4 轮并生成 `results.csv`、`args.yaml`、`last.pt`。关闭组出现 `Closing dataloader mosaic`，全程组没有该事件。两份最终权重的 SHA-256 与训练记录一致。显存列是 PyTorch 在训练进程内记录的已分配峰值，包含该臂从初始化开始到训练结束的分配。

| 实验臂 | 轮数 | 训练墙钟 | 峰值显存 | 训练记录 |
|---|---:|---:|---:|---|
| A 全程 Mosaic | 4 | 34.46 秒 | 1,493.12 MiB | [配置与校验值](../runs/opencode-yolo-20261204/pilot/training/mosaic-throughout/training.json) · [逐轮指标](../runs/opencode-yolo-20261204/pilot/training/mosaic-throughout/results.csv) · [权重](../runs/opencode-yolo-20261204/pilot/training/mosaic-throughout/weights/last.pt) |
| B 末两轮关闭 Mosaic | 4 | 31.39 秒 | 1,541.49 MiB | [配置与校验值](../runs/opencode-yolo-20261204/pilot/training/mosaic-close-2/training.json) · [逐轮指标](../runs/opencode-yolo-20261204/pilot/training/mosaic-close-2/results.csv) · [权重](../runs/opencode-yolo-20261204/pilot/training/mosaic-close-2/weights/last.pt) |

[本地训练日志](../runs/opencode-yolo-20261204/pilot-command.log) · [OpenCode 启动与返回事件](../runs/opencode-yolo-20261204/training.events.jsonl)

## 阶段 3　留出集评价和推进决定

两组在参数集选择的工作点都是置信度 0.30。常规及较大召回与每图同类误报按该工作点统计；AP 从 0.001 起累计，IoU 取 0.50 至 0.95。原始低阈值预测、工作点曲线和 AP 分别保存。

| 拆分 | 方法 | 常规及较大同类召回 | FP/图 | 常规及较大 AP50:95 | 极小 AP50:95 |
|---|---|---:|---:|---:|---:|
| 参数集 | A 全程 Mosaic | 58.66% | 8.06 | 18.89% | 3.17% |
| 参数集 | B 末两轮关闭 | 56.60% | 7.76 | 18.88% | 3.03% |
| 开发集 | A 全程 Mosaic | 59.59% | 9.60 | 24.16% | 4.38% |
| 开发集 | B 末两轮关闭 | 58.76% | 9.80 | 23.68% | 2.81% |

开发集上 B 相对 A 的常规及较大同类召回下降 0.82 个百分点，极小 AP 下降 1.57 个百分点，误报增加 0.20 个/图。在固定 0.25 的另一工作点，B 的极小召回为 16.03%，A 为 15.17%，B 的总误报为 13.88 个/图，A 为 13.42 个/图。固定阈值的局部召回变化与跨阈值 AP 变化需要分别解释。

两种短程微调的开发集常规及较大召回也低于原始权重的 67.42%，但把其误报从 10.58 个/图降到了预算内。正式验证集未用于这轮启动、选择或评价。按预先写下的推进逻辑，B 不满足常规召回提升，且极小 AP 下降，本轮不扩到多种子长训练。这是单种子、192 张、4 轮的筛查，只支持淘汰这组具体配方。

下一项优先检验**与部署窗口同分布的局部检测微调**。训练池内独立制作固定位置和足够上下文的 320 px 窗口。使用相同训练步数和强全图权重作为起点，比较全图微调与局部微调。冻结候选窗口和类别映射，主要统计强基线漏检且能经裁剪找回的标注，以及增加的误报。确认有收益后再比较采样或损失，最后才进行量化感知训练。

[完整评价汇总](../runs/opencode-yolo-20261204/pilot/pilot-summary.json) · [A 原始预测与曲线](../runs/opencode-yolo-20261204/pilot/evaluation/mosaic-throughout/) · [B 原始预测与曲线](../runs/opencode-yolo-20261204/pilot/evaluation/mosaic-close-2/)
