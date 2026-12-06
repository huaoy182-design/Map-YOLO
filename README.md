# Map-YOLO · 第一阶段

项目的研究主线、论文链接、阶段进展与投稿建议见 [科研档案](科研档案/README.md)。

低分辨率尺度专项检查训练损失和双头分配。多分辨率实验沿用独立的冻结权重，评价尺度与降采样对选区的影响。参见 [尺度专项](SCALE_SPECIALIZATION_REPORT.md)、[降采样](DOWNSAMPLING_REPORT.md)、[中间分辨率选择](RESOLUTION_SELECTION_REPORT.md) 与 [架构对照](MULTI_RESOLUTION_COMPARISON.md)。

第四阶段研究低分辨率下常规及较大目标的高召回检测。分辨率、专项训练、复杂环境、双阈值与面向背景比对的输出，见 [第四阶段报告](STAGE4_REPORT.md)。

第三阶段在 VisDrone2019-DET 上检验尺度感知双分支。实验顺序、数据校验和各阶段证据见 [第三阶段计划](STAGE3_PLAN.md) 与 [第三阶段实验报告](STAGE3_REPORT.md)。

第二阶段在独立入口实现单帧背景估计、残差候选与高清裁剪，沿用本页的 YOLO26n 和 SAHI 基线。运行方式、参数、真实标注与对照结果见 [第二阶段实验报告](STAGE2_REPORT.md)。

本项目为无人机小目标检测建立两个可复现的参照实验：把整张图交给 YOLO26n，以及让 SAHI 把同一张图切成多个重叠窗口，逐窗调用同一份 YOLO26n 权重。两条路径都输出原图上的类别编号、置信度和边界框。本阶段只运行预训练模型推理。[Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) · [SAHI 与 Ultralytics 的接口](https://obss.github.io/sahi/guides/models/)

## 本机实测

后续科研验收执行了两种方法顺序，每种顺序下每图逐轮记录 YOLO 推理阶段耗时及端到端耗时，并增加坐标与融合验证。完整结果、验收口径和变更原因见 [BASELINE_REPORT.md](BASELINE_REPORT.md)。以下数据保留为第一阶段交付时的历史记录。

2026-11-26 在 Windows 11、Python 3.12.9、单张 RTX 5060 Laptop GPU 上完成。驱动 596.13，GPU 计算能力 12.0，PyTorch 2.15.0+cu132、torchvision 0.29.2+cu132、Ultralytics 8.4.219、SAHI 0.14.1、OpenCV 5.1.0.95、NumPy 2.5.4。CUDA 可用，PyTorch 构建包含 sm_120，GPU 上的矩阵乘法与 torchvision NMS 实测均得到预期结果。[环境和算子报告](runs/20261126-194444-176249/environment.json)

两种方法使用相同输入、权重、网络输入尺寸 640 和置信度阈值 0.25。每张图、每种方法各预热 3 次，正式计时 5 次。SAHI 每批处理 1 个窗口，切片为 640×640，横纵重叠率均为 0.2，关闭额外全图预测。下表的框数在各自五次正式运行中一致。

| 图像 | 方法 | 每轮框数 | 耗时中位数 ms | 最小–最大 ms | 峰值已分配 / 已保留 MiB |
|---|---|---:|---:|---:|---:|
| 猫近景，451×300 | 全图 | 1 | 11.34 | 11.01–24.81 | 51.59 / 66 |
| 猫近景，451×300 | SAHI，1 片 | 1 | 17.21 | 13.95–30.31 | 61.71 / 96 |
| 牛群航拍，2000×1500 | 全图 | 1 | 41.95 | 33.73–44.60 | 52.38 / 68 |
| 牛群航拍，2000×1500 | SAHI，12 片 | 19 | 160.48 | 152.81–326.83 | 66.52 / 96 |

猫近景的两条路径均输出类别 15（猫）。航拍图的全图预测为类别 61（马桶）1 个，切片预测为类别 14（鸟）18 个、类别 55（蛋糕）1 个。两者标为类别 19（牛）的框都是 0 个。这张图上切片耗时中位数约为全图的 3.83 倍。只凭框数无法判断定位是否正确，也无法据此给出数据集上的漏检率或 mAP。[全图逐次预测](runs/20261126-194444-176249/full/predictions.jsonl) · [切片逐次预测](runs/20261126-194444-176249/sahi/predictions.jsonl) · [航拍全图输出](runs/20261126-194444-176249/full/001.png) · [航拍切片输出](runs/20261126-194444-176249/sahi/001.png)

## 运行项目

在 PowerShell 中进入项目根目录。当前工作区已有独立环境、权重和两张 CC0 示例图，直接执行即可。以下命令用虚拟环境内的解释器运行，无需激活脚本。

```powershell
cd 'E:\论文\Map-YOLO'
.\.venv\Scripts\python -X utf8 scripts\test.py --integration
```

在另一台 Windows x64 机器上从源文件重建时，使用 64 位 Python 3.12 和支持所锁定 CUDA 13.2 运行时的 NVIDIA 驱动。在项目根目录执行以下命令。requirements.txt 固定本次环境的依赖版本，包含 PyTorch 官方 CUDA 软件包索引。权重约 5.54 MB，校验通过后可重复离线使用。[PyTorch CUDA 13.2 软件包](https://download.pytorch.org/whl/cu132/) · [官方权重发布](https://github.com/ultralytics/assets/releases/tag/v8.4.0)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -X utf8 scripts\fetch_weights.py
.\.venv\Scripts\python -X utf8 src\map_yolo\environment.py --device cuda:0
.\.venv\Scripts\python -X utf8 scripts\test.py --integration
```

仅做单元测试时运行 `scripts\test.py`，仅做实验时运行 `scripts\run_experiment.py`。集成测试还会核对逐轮记录与摘要、实际设备、模型输入数、可解码的结果图以及边界框。命令 `scripts\test.py --verify-run <结果目录>` 可核验已有结果。章节上方链接的验收报告列出了两个阶段的测试记录。

## 文件结构与阅读顺序

```text
Map-YOLO/
├── configs/baseline.json          默认实验配置
├── data/examples/                两张公开示例图、来源和授权说明 SOURCE.md
├── weights/yolo26n.pt            两种方法共用的官方检测权重
├── src/map_yolo/
│   ├── __init__.py               声明 Python 包
│   ├── config.py                 检查参数类型、范围和输入路径
│   ├── environment.py            记录环境并运行兼容性检查
│   ├── detectors.py              调用 YOLO 与 SAHI，统一输出格式
│   └── experiment.py             读图、预热、计时、测显存、保存预测
├── scripts/
│   ├── fetch_weights.py          从官方地址取权重并验证 SHA-256
│   ├── run_experiment.py         创建实验目录，按顺序启动独立进程
│   └── test.py                   运行单元测试和可选的真实推理校验
├── tests/                        配置、环境、适配器、实验、启动器、权重测试
├── runs/<运行时间>/              每次运行一个目录
├── requirements.txt              本次 Windows 环境的固定依赖
└── README.md
```

1. 先看配置。JSON 可以理解成 Python 的字典。启动器把它读入，再交给 `load_config` 检查。配置中写的图像、权重和输出目录都相对于项目根目录，也可以填写绝对路径。[配置文件](configs/baseline.json) · [配置读取](src/map_yolo/config.py)
2. 跟一张图走过检测器。OpenCV 将文件解码成形状为“高 × 宽 × 3”的 NumPy 数组，三个通道依次为蓝、绿、红。全图路径直接调用 `model.predict`。SAHI 路径先换成红、绿、蓝通道，再把切片、推理、坐标平移和跨片合并交给库。两条路径都返回普通 Python 列表，零个框时返回空列表。[检测器](src/map_yolo/detectors.py)
3. 看一条真实预测。猫近景全图首轮的 `class_id=15`、`confidence≈0.896`、`xyxy≈[0, 0, 393.1, 295.1]`。四个数是左、上、右、下边界，单位为**输入文件中的像素**，原点在左上角。置信度是模型给这个框的分数。输出用类别编号，无个体标识。[首轮猫近景框图](runs/20261126-194444-176249/full/000.png)
4. 再看循环。`run_mode` 每种方法加载一次模型，对每张图先预热，再调用 `measure` 多次。`summarize` 只汇总正式轮次，首轮另存带框 PNG。脚本用新的进程跑下一种方法，前一种模型的显存缓存随进程退出释放。[实验循环](src/map_yolo/experiment.py) · [启动器](scripts/run_experiment.py)
5. 最后看环境、权重和测试。`environment.py` 读取驱动和库信息，再以矩阵乘法及重叠框抑制检查 CUDA 算子。`fetch_weights.py` 验证完整下载后才保存模型。`tests` 目录里的断言说明每个模块应给出什么结果，例如一张图没有框时仍应有一条耗时记录。[环境检查](src/map_yolo/environment.py) · [权重下载](scripts/fetch_weights.py) · [测试入口](scripts/test.py)

## 修改实验参数

复制配置后再改，可以把原始基线保留下来。比如只比较相同图片在 320 和 640 两种输入尺寸下的全图预测，可以复制两份配置，将 `modes` 均设为 `["full"]`，分别设置 `imgsz`，其他字段保持一致。增添图片时，将公开或已获授权的文件路径加入 `images`，一并记录来源。[示例图来源、授权和文件指纹](data/examples/SOURCE.md)

```powershell
Copy-Item configs\baseline.json configs\comparison.json
# 编辑 comparison.json 后运行
.\.venv\Scripts\python -X utf8 scripts\run_experiment.py --config configs\comparison.json
```

| 字段 | 对实验的影响 |
|---|---|
| weights、images、output_root | 权重路径、按顺序处理的图像列表、输出根目录 |
| modes、device | 运行 full、sahi 或两者。设备可选 cuda:0、cpu |
| seed、warmup、repeats | Python、NumPy、PyTorch 使用的随机种子，每图每方法的预热和正式次数 |
| imgsz、conf | 模型输入目标边长、候选框置信度阈值。框架按输入比例和步长处理尺寸 |
| prediction.iou、max_det、agnostic_nms | YOLO 预测配置中的 NMS 重叠阈值、每次预测的框数上限、是否跨类别抑制。NMS 选项的作用取决于所用权重和框架预测头 |
| slicing.slice_height、slice_width | 每个窗口在原图覆盖的高度、宽度，单位为像素 |
| slicing.overlap_height_ratio、overlap_width_ratio | 相邻窗口在纵向、横向的重叠比例，范围为 [0, 1) |
| slicing.batch_size、perform_standard_pred | 每批切片数，以及多片场景下是否额外执行全图预测 |
| slicing.postprocess_type | 跨片去重方法。NMS 抑制重复框，NMM 与 GREEDYNMM 合并匹配框 |
| slicing.postprocess_match_metric、postprocess_match_threshold | IOU 为交集除以并集，IOS 为交集除以较小框面积。阈值决定两个框是否匹配 |
| slicing.postprocess_class_agnostic | 设为 false 时按类别合并，true 时允许跨类别合并 |

## 计时、显存和复核

每轮从本地文件读取开始，包含解码、缩放等预处理、模型推理、后处理、切片合并（如启用）及转为 CPU 上的 Python 检测列表。GPU 操作异步执行，脚本在计时前后同步设备。模型加载、预热、绘图、写 JSON 和 PNG 均在计时区间之外。重复读取会受到操作系统文件缓存影响，表中耗时描述预热后的单图处理延迟。中位数为五个耗时排序后的第三个值。

新日志中的 `inference_ms` 是原图一次请求内各 YOLO 批次的推理阶段耗时之和，`e2e_ms` 是同一次请求的端到端耗时。`model_inputs` 和 `model_batches` 来自框架实际处理记录。`slice_count` 和 `standard_passes` 分别记录切片数及全图调用次数。历史日志只含端到端耗时。

每轮开始前重置 PyTorch 显存峰值计数。allocated 包括当时仍驻留的权重和运算张量，reserved 还包含 PyTorch 缓存分配器持有的空间。汇总表取五轮中的最大值，单位 MiB（2²⁰ 字节）。驱动上下文、桌面和其他程序占用不在此统计中。CPU 模式将两项记为 null。相同输入、版本和种子可用于复核框与类别，耗时仍受系统负载和 GPU 频率影响。[PyTorch 显存统计](https://docs.pytorch.org/docs/stable/generated/torch.cuda.max_memory_allocated.html)

每次结果目录含 `manifest.json`（运行状态、起止时间、输入和代码 SHA-256）、`config.json`（实际配置）、`environment.json`、`pip-freeze.txt` 和 `run.log`。每个方法的 `predictions.jsonl` 每行对应一张图的一次正式推理，`summary.json` 按图汇总。PNG 按输入顺序从 000 编号。使用集成测试入口时，还会保存 `tests.log`。再次运行会创建新目录。[本次运行清单](runs/20261126-194444-176249/manifest.json)

## 实际遇到的问题

- 首选 GitHub 权重下载地址在本机连接重置。改用同一官方发布的 GitHub API 资产地址后下载成功，核对 SHA-256 为 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`。下载脚本内置两个地址和相同校验逻辑。[官方发布](https://github.com/ultralytics/assets/releases/tag/v8.4.0)
- 环境检查在 PATH 中找不到 nvcc。本机直接在隔离环境安装带 CUDA 13.2 运行时的 PyTorch 与 torchvision 预编译包，复用了已有的 wheel 缓存，并核对了两个安装包的官方 SHA-256。GPU 算子、两条模型路径和 `pip check` 均通过。安装前解析也在忽略已安装包的条件下通过，使用本地 CUDA 安装包缓存和在线索引。
- 近景样本尺寸小于窗口，只会产生一片，无法单独检验跨片流程。加入有明确授权的牛群航拍图后，在同一套参数下生成了 12 片。项目同时保留两种输入以覆盖这两条路径。
