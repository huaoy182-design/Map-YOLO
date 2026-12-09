"""Unit tests verifying scene-weight preservation and exact P90(A)-P90(B) paired bootstrap."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "revision/shared/scripts"))

from paired_bootstrap import paired_p90_bootstrap, paired_scene_ap_bootstrap


def test_paired_p90_not_p90_of_differences():
    # Construct A and B where P90(A) - P90(B) = 0, even though P90(A - B) > 0!
    # A has 9 values of 10ms and 1 value of 20ms -> P90 = 11ms (linear interp at 0.9*9=8.1)
    # B has the exact same multiset permuted -> P90(B) = 11ms -> P90(A)-P90(B) = 0!
    a = np.array([20.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    b = np.array([10.0, 20.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    res = paired_p90_bootstrap(a, b, n_resamples=500, seed=42)
    assert res["delta_p90_ms"] == pytest.approx(0.0, abs=1e-9)
    assert res["delta_p90_ci95"][0] <= 0.0 <= res["delta_p90_ci95"][1]


def test_scene_bootstrap_preserves_multiplicity_and_direction():
    # Method A gets 1.0 AP on every scene; Method B gets 0.0 AP on every scene -> delta = +100 pp, CI = [100, 100]
    sa = {f"s{i}": {"1_0": {"gt": 2, "scores": np.array([0.9, 0.8]), "tp": np.array([1, 1])}} for i in range(10)}
    sb = {f"s{i}": {"1_0": {"gt": 2, "scores": np.array([0.9, 0.8]), "tp": np.array([0, 0])}} for i in range(10)}
    res = paired_scene_ap_bootstrap(sa, sb, n_resamples=400, seed=42)
    assert res["delta_ap_pp"] == pytest.approx(100.0, abs=1e-6)
    assert res["ci95_pp"][0] == pytest.approx(100.0, abs=1e-6)
    assert res["ci95_pp"][1] == pytest.approx(100.0, abs=1e-6)
