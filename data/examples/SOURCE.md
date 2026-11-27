# 示例照片

## 航拍牛群

`aerial_cows.jpg` 取自 G.J. Franke 和 Sander Mucher 在 Harvard Dataverse 发表的 *Annotated cows in aerial images for use in deep learning models*。数据集采用 CC0 1.0。实验使用其中一幅草地牛群航拍图。压缩包内的文件路径为 `Annotated cows GenTORE/Carus_2018/20181001/annotated/20181001 (196).JPG`。[数据集及许可](https://doi.org/10.7910/DVN/N7GJYU)

原图为 4000×3000，SHA-256 为 `564ceb27fc8cfb2664277c71c3bef961e634ef596f11229494dac7f3cb5513e1`。为便于在笔记本上重复推理，实验将两边各缩小一半。以下 Python 代码在 Pillow 13.0.0 上生成了与随附文件逐字节相同的 JPEG。实验输入 SHA-256 为 `a72ea3cacf8060fc580f9a2fb3f4fb666889bc4bb00b1af2feba2d9f07f78536`。

```python
from PIL import Image

with Image.open("20181001 (196).JPG") as original:
    resized = original.convert("RGB").resize((2000, 1500), Image.Resampling.LANCZOS)
    resized.save("aerial_cows.jpg", quality=95, subsampling=0)
```

### 航拍图的人工标注

`aerial_cows.annotations.json` 来源于同一目录下与原图同名的 `20181001 (196).xml`，SHA-256 为 `c526353421ce555e81df531a8e13a2f0c5530290072251bf24db03469599fba2`。该文件包含 21 个类别为 `cow` 的 Pascal VOC 框，全部的 `difficult` 字段都等于 0。转换时核对了 XML 中的文件名、图像尺寸、四个坐标的取值范围以及原始 ZIP 条目的 CRC32。原图也可从 Zenodo 的单文件镜像取得，其 MD5 为 `d84d3487b4fea5a769b754fcd7655527`。[原始数据集](https://doi.org/10.7910/DVN/N7GJYU) · [Zenodo 单图镜像](https://zenodo.org/records/14218941)

这里按 Pascal VOC 常用的“从 1 起算，含两端”的像素坐标约定解释原始 XML，并在缩放前转换为从 0 起算的连续像素边界。以下公式将原始坐标 `(xmin, ymin, xmax, ymax)` 换算为新 JSON 中的 COCO 框 `[左, 上, 宽, 高]`。

```python
bbox = [(xmin - 1) / 2, (ymin - 1) / 2, (xmax - xmin + 1) / 2, (ymax - ymin + 1) / 2]
```

例如，第一个原框 `(2152, 1771, 2220, 1848)` 转换为 `[1075.5, 885.0, 34.5, 39.0]`。JSON 保留半像素坐标以免舍入误差，`area` 是宽乘高。`category_id=19` 沿用本项目 Ultralytics COCO80 从 0 起算的类别编号。与原版 COCO 2017 标注合并时，应将牛映射到该数据集的编号 21。配置采用标准 COCO 文件结构时，类别表和检测结果都要使用同一套编号。

### 第二天的牧场样图

`aerial_cows_day2.jpg` 取自同一 CC0 数据集的 `Annotated cows GenTORE/Carus_2018/20181002/annotated/20181002 (228).JPG`，对应标注文件为同名 XML。研究者记录了该项目于 2018 年在 CARUS 牧场开展的无人机影像采集与标注。图像分辨率从 4000×3000 缩小到 2000×1500，采用与第一张图相同的缩放与 JPEG 编码。图中 4 个牛框均来自原 XML，使用上文的坐标公式转换。[采集说明](https://doi.org/10.1080/01431161.2022.2051634) · [数据集](https://doi.org/10.7910/DVN/N7GJYU)

| 文件 | SHA-256 |
| --- | --- |
| 原始 `20181002 (228).JPG` | `dbc85f150622fd93b2222a85c485309a011764317fff44560109961f9eec2d6e` |
| 原始 `20181002 (228).xml` | `c26d4c8f00d386c81f8cc0e8de7bded4ec2c2af4855d556419a8cc23969c6075` |
| 项目内 `aerial_cows_day2.jpg` | `b96b25ebd2f7915463e7cdf7f8e0a4698e6ae5cb0aeac95414533bcbad23152c` |

`aerial_cows_pair.annotations.json` 收录两幅航拍图，`image_id` 分别是 1 和 2，对应 21 和 4 个牛框。第一张图的 21 个框也包含在前述单图 JSON 中，请按需要选择一份标注文件，以免重复计数。这两张样图适合核对程序是否能在多图上正确汇总结果。它们拍摄于同一牧场，样本量仅为两幅。

## 近景猫

`sample.png` 是 scikit-image v0.25.2 随包发布的猫咪照片 *Chelsea*。摄影者 Stefan van der Walt 以 CC0 公开了这张照片。项目保留原始 PNG 字节，仅修改了文件名。[摄影者与授权记录](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) · [原始文件](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/chelsea.png)

照片宽 451 像素，高 300 像素。它是一张地面近景照片，供检查图像解码、全图检测、切片合并和结果记录。项目没有提供这张照片的人工标注，检测结果不能用于计算召回率或推断无人机小目标检测性能。

原始文件 SHA-256 为 `596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb`。

在项目根目录运行以下 PowerShell 命令，可核对实验图片。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\data\examples\sample.png
Get-FileHash -Algorithm SHA256 -LiteralPath .\data\examples\aerial_cows.jpg
Get-FileHash -Algorithm SHA256 -LiteralPath .\data\examples\aerial_cows_day2.jpg
```
