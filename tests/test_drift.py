import numpy as np
import pandas as pd

from creditrisk.drift import build_reference, drift_report, psi, status


def test_same_distribution_is_stable():
    rng = np.random.default_rng(0)
    ref = build_reference(pd.DataFrame({"x": rng.normal(size=20_000)}))
    report = drift_report(ref, pd.DataFrame({"x": rng.normal(size=20_000)}))
    assert report["psi"].iloc[0] < 0.02
    assert report["status"].iloc[0] == "stable"


def test_shifted_distribution_is_flagged():
    rng = np.random.default_rng(0)
    ref = build_reference(pd.DataFrame({"x": rng.normal(size=20_000)}))
    report = drift_report(ref, pd.DataFrame({"x": rng.normal(1.0, 1.0, size=20_000)}))
    assert report["psi"].iloc[0] > 0.25
    assert report["status"].iloc[0] == "significant shift"


def test_discrete_feature_collapses_bins():
    ref = build_reference(pd.DataFrame({"pay": [0] * 900 + [1] * 80 + [2] * 20}))
    assert len(ref["pay"]["edges"]) < 9
    assert abs(sum(ref["pay"]["props"]) - 1) < 1e-9


def test_psi_is_zero_for_identical_and_status_bands():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0
    assert status(0.05) == "stable" and status(0.15) == "moderate shift" and status(0.4) == "significant shift"
