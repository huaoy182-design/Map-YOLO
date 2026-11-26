"""下载官方 YOLO26n 检测权重，校验 SHA-256 后再放入 weights 目录。"""

import hashlib
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path


DEST = Path(__file__).resolve().parents[1] / "weights/yolo26n.pt"
DIGEST = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
URLS = (
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
    "https://api.github.com/repos/ultralytics/assets/releases/assets/340096055",
)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(dest=DEST):
    if dest.is_file() and checksum(dest) == DIGEST:
        print(f"校验通过 {dest}")
        return
    if dest.exists():
        raise FileExistsError(f"已有文件与官方指纹不符。请先移走并检查：{dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # 临时文件与最终文件同卷，可在完整性校验后原子替换。
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        part = Path(temp) / "download.pt"
        for url in URLS:
            req = urllib.request.Request(url, headers={"Accept": "application/octet-stream",
                                                        "User-Agent": "Map-YOLO-stage1"})
            try:
                with urllib.request.urlopen(req, timeout=45) as response, part.open("wb") as out:
                    shutil.copyfileobj(response, out)
                if checksum(part) != DIGEST:
                    raise ValueError("下载内容与官方权重指纹不符")
            except (OSError, ValueError) as exc:
                print(f"下载失败 {url}  {exc}")
                continue
            os.replace(part, dest)
            print(f"下载并校验通过 {dest}")
            return
    raise RuntimeError("两个官方地址均未取得完整权重")


if __name__ == "__main__":
    fetch()
