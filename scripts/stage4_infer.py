"""对单张图执行冻结的第四阶段第一级推理，输出下一阶段可读的 JSON。"""

import argparse
from pathlib import Path

from stage4_common import ROOT, imread, read_json, save_json, sha256

from map_yolo.stage1 import Stage1Detector
from map_yolo.stage1_interface import build_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage4/stage1_corrected_operating_point.json")
    parser.add_argument("--weights", type=Path, help="替换同类别权重，保持输入和各阈值配置一致")
    args = parser.parse_args()
    cfg = read_json(args.config)
    image = imread(args.image)
    if image is None:
        raise ValueError(f"无法解码图像：{args.image}")

    weights = args.weights or ROOT / cfg["weights"]
    detect_args = cfg["predict"]
    detector = Stage1Detector(weights, cfg["imgsz"], device=cfg["device"], e2e=detect_args["mode"] == "e2e")
    preds = detector.detect(image, **detect_args)
    output = build_output(preds, image.shape, detector.imgsz, image=image, encode=True, **cfg["interface"])
    output.update(image=str(args.image), weights_sha256=sha256(weights), config_sha256=sha256(args.config))
    save_json(args.output, output)
    print(args.output)


if __name__ == "__main__":
    main()
