"""用无标注的图像亮度划分自然低照度子集。阈值只看开发+参数拆分的亮度分布确定，再应用到官方验证。

规则（事先确定）：取 HSV 的 V 通道均值；在开发+参数拆分的 100 张图上做 Otsu 双峰分割，
若两峰之间的阈值把图像分为两组且较暗组均值 < 70，则以该阈值作为“低照度”分界。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import OUT, image_path, imread, load_split, save_json  # noqa: E402
import cv2
import numpy as np

vals = {}
for split in ("development", "parameters", "official_val"):
    gt = load_split(split)
    vals[split] = {im["id"]: float(cv2.cvtColor(imread(image_path(gt, im)), cv2.COLOR_BGR2HSV)[..., 2].mean())
                   for im in gt["images"]}
dev = np.array(list(vals["development"].values()) + list(vals["parameters"].values()))
hist = np.clip(dev, 0, 255).astype(np.uint8).reshape(-1, 1)
thr, _ = cv2.threshold(hist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
dark = dev[dev < thr]
rule_ok = bool(len(dark) and dark.mean() < 70)
out = dict(threshold_v_mean=float(thr), dev_dark_mean=float(dark.mean()) if len(dark) else None,
           rule_satisfied=rule_ok, dev_values=sorted(dev.tolist()),
           low_light_image_ids={s: [k for k, v in d.items() if v < thr] for s, d in vals.items()} if rule_ok else {},
           counts={s: int(sum(v < thr for v in d.values())) for s, d in vals.items()},
           brightness=vals)
save_json(OUT / "data/lowlight.json", out)
print({k: out[k] for k in ("threshold_v_mean", "dev_dark_mean", "rule_satisfied", "counts")})
