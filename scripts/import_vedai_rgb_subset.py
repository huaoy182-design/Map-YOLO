"""按 VEDAI 官方 fold01 抽固定子集，用原始官方标签和可公开访问的 RGB 镜像。"""

import random
import tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import requests

from import_yolo_expansion_data import ARCHIVES, BASE, hbb
from stage4_common import save_json, sha256


def publish_subset():
    source = ARCHIVES / "Annotations512.tar"
    dest = BASE / "vedai_rgb_subset"
    if dest.exists():
        raise FileExistsError(dest)
    # GitHub 提交状态 API 在当前网络限流，记录下载后的逐图签名以核对数据版本。
    base_url = "https://raw.githubusercontent.com/liaoxuanzhi/VEDAI/master/image_512"
    with tarfile.open(source) as archive, TemporaryDirectory(dir=BASE) as scratch:
        root = Path(scratch) / "subset"
        manifests = {}
        for split, filename, count in (("train", "fold01.txt", 64), ("val", "fold01test.txt", 24)):
            entries = archive.extractfile(f"Annotations512/{filename}").read().decode().split()
            ids = random.Random(142).sample(sorted(set(entries)), count)
            boxes = Counter()
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)

            def download(image_id):
                url = f"{base_url}/{image_id}.jpg"
                r = requests.get(url, timeout=(8, 15))
                r.raise_for_status()
                picture = cv2.imdecode(np.frombuffer(r.content, dtype=np.uint8), cv2.IMREAD_COLOR)
                if picture is None or picture.shape != (512, 512, 3):
                    raise ValueError(f"镜像尺寸不一致：{image_id}")
                path = root / "images" / split / f"{image_id}.jpg"
                path.write_bytes(r.content)
                return image_id, sha256(path)

            with ThreadPoolExecutor(max_workers=4) as pool:
                image_hashes = dict(pool.map(download, ids))
            for image_id in ids:
                raw = archive.extractfile(f"Annotations512/{image_id}.txt").read().decode().splitlines()
                yolo = []
                for line in raw:
                    row = line.split()
                    if len(row) != 14:
                        raise ValueError(f"VEDAI 行格式错误：{image_id}")
                    yolo.append(hbb(0, [float(x) / 512 for x in row[6:10]], [float(y) / 512 for y in row[10:14]]))
                    boxes[row[3]] += 1
                (root / "labels" / split / f"{image_id}.txt").write_text("".join(yolo), encoding="utf-8")
            manifests[split] = dict(images=len(ids), boxes=sum(boxes.values()), native_classes=dict(boxes),
                                    image_sha256=image_hashes)
        if (set(manifests["train"]["image_sha256"]) & set(manifests["val"]["image_sha256"])
                or set(manifests["train"]["image_sha256"].values()) & set(manifests["val"]["image_sha256"].values())):
            raise ValueError("VEDAI 子集出现跨拆分重复")
        save_json(root / "dataset.yaml", dict(path=dest.as_posix(), train="images/train", val="images/val", names=["vehicle"]))
        save_json(root / "import.json", dict(rgb_mirror=base_url, official_label_sha256=sha256(source),
                                             terms="VEDAI2014 academic and non-commercial use",
                                             seed=142, split_protocol="official fold01 sample", splits=manifests))
        root.replace(dest)
    print({split: (row["images"], row["boxes"]) for split, row in manifests.items()}, flush=True)


if __name__ == "__main__":
    publish_subset()
