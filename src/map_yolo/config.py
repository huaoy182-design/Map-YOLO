"""读取 JSON 配置，并在加载模型前检查输入。所有相对路径都从项目根目录起算。"""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path, root: Path = ROOT) -> dict:
    """拒绝未知参数或错误类型，避免拼写错误悄悄改变实验。"""
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError("JSON 配置最外层应为对象")
    expected = {"weights", "images", "output_root", "modes", "device", "seed",
                "imgsz", "conf", "warmup", "repeats", "slicing", "prediction"}
    slice_keys = {"slice_height", "slice_width", "overlap_height_ratio",
                  "overlap_width_ratio", "perform_standard_pred", "postprocess_type",
                  "postprocess_match_metric", "postprocess_match_threshold",
                  "postprocess_class_agnostic", "batch_size"}
    for section, keys in ((cfg, expected), (cfg.get("slicing"), slice_keys),
                          (cfg.get("prediction"), {"iou", "max_det", "agnostic_nms"})):
        if not isinstance(section, dict) or set(section) != keys:
            raise ValueError(f"配置字段须与 configs/baseline.json 一致，预期 {sorted(keys)}")
    sl = cfg["slicing"]
    pred = cfg["prediction"]
    for value, minimum, maximum in (
        (cfg["imgsz"], 1, None), (cfg["seed"], 0, 2**32 - 1),
        (cfg["warmup"], 0, None), (cfg["repeats"], 1, None),
        (sl["slice_height"], 1, None), (sl["slice_width"], 1, None),
        (sl["batch_size"], 1, None), (pred["max_det"], 1, None),
    ):
        if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
            raise ValueError(f"整数参数超出范围：{value}")
    for value in (cfg["conf"], sl["overlap_height_ratio"], sl["overlap_width_ratio"],
                  sl["postprocess_match_threshold"], pred["iou"]):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"比例或阈值须位于 [0, 1]：{value}")
    if sl["overlap_height_ratio"] == 1 or sl["overlap_width_ratio"] == 1:
        raise ValueError("切片重叠率必须小于 1")
    if any(type(val) is not bool for val in (sl["perform_standard_pred"], sl["postprocess_class_agnostic"],
                                              pred["agnostic_nms"])):
        raise ValueError("布尔参数只接受 true 或 false")
    if sl["postprocess_type"] not in ("NMS", "NMM", "GREEDYNMM") or sl["postprocess_match_metric"] not in ("IOU", "IOS"):
        raise ValueError("无效的 SAHI 合并方式或匹配指标")
    if cfg["device"] not in ("cuda:0", "cpu"):
        raise ValueError("单卡项目支持 cuda:0 或 cpu")
    modes = cfg["modes"]
    if (not isinstance(modes, list) or not modes or any(m not in ("full", "sahi") for m in modes)
            or len(modes) != len(set(modes))):
        raise ValueError("modes 应为不重复的 full、sahi 非空列表")
    if not isinstance(cfg["images"], list) or not cfg["images"]:
        raise ValueError("images 应为非空文件路径列表")
    for name in [cfg["weights"], *cfg["images"]]:
        if not isinstance(name, str) or not (root / name).is_file():
            raise FileNotFoundError(f"找不到输入文件：{name}")
    if not isinstance(cfg["output_root"], str) or not cfg["output_root"].strip():
        raise ValueError("output_root 应为目录路径")
    return cfg
