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

## 近景猫

`sample.png` 是 scikit-image v0.25.2 随包发布的猫咪照片 *Chelsea*。摄影者 Stefan van der Walt 以 CC0 公开了这张照片。项目保留原始 PNG 字节，仅修改了文件名。[摄影者与授权记录](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) · [原始文件](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/chelsea.png)

照片宽 451 像素，高 300 像素。它是一张地面近景照片，供检查图像解码、全图检测、切片合并和结果记录。项目没有提供这张照片的人工标注，检测结果不能用于计算召回率或推断无人机小目标检测性能。

原始文件 SHA-256 为 `596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb`。

在项目根目录运行以下 PowerShell 命令，可核对两张实验图片。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\data\examples\sample.png
Get-FileHash -Algorithm SHA256 -LiteralPath .\data\examples\aerial_cows.jpg
```
