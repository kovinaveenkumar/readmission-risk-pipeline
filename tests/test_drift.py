import numpy as np
import pandas as pd

from src.drift import check_drift, psi


def test_psi_identical_distributions_is_near_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6


def test_psi_detects_a_mean_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    cur = rng.normal(1.0, 1, 5000)
    assert psi(ref, cur) > 0.2


def test_check_drift_flags_only_the_shifted_feature():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 5000), "b": rng.normal(0, 1, 5000)})
    cur = pd.DataFrame({"a": rng.normal(0, 1, 5000), "b": rng.normal(2, 1, 5000)})
    report = check_drift(ref, cur, columns=["a", "b"])
    assert report["alert"] is True
    assert report["features"]["a"]["alert"] is False
    assert report["features"]["b"]["alert"] is True
