"""Load the frozen VisDrone validation cohort when the Stage 3 export is absent."""

from pathlib import Path
from types import SimpleNamespace

from benchmark_external_baselines import load_official_gt
from eval_route1_ctcf_confirm_and_6k8k import load_holdout, visdrone_membership
from run_route_b_final_benchmark import _names_digest


def load_official_val(cohort):
    try:
        return load_official_gt(cohort)
    except (FileNotFoundError, PermissionError):
        pass

    image_root = Path(cohort["official_image_root"])
    frames = visdrone_membership(image_root.parent)
    names = {frame.image.name for frame in frames}
    if (len(names) != 548 or _names_digest(names) != cohort["official_names_sha256"]
            or {frame.scene_id for frame in frames} != set(cohort["scene_ids"]["official_val"])):
        raise ValueError(f"Raw official_val membership differs from the freeze at {image_root}")

    # The Route 1 loader also checks the reconstructed annotation digest.
    gt, _ = load_holdout("official_val", cohort, SimpleNamespace(official_image_root=image_root),
                         {"official_val": names})
    return gt
