import numpy as np

from creditrisk.model import Calibrator
from creditrisk.modeling import choose_threshold, evaluate, expected_cost


def test_expected_cost_by_hand():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.1, 0.9, 0.1, 0.9])
    # approve p < 0.5: one defaulter approved (5), one good customer declined (1)
    assert expected_cost(y, p, 0.5, cost_fn=5, cost_fp=1) == 6 / 4


def test_threshold_matches_decision_theory_for_calibrated_scores():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    y = rng.binomial(1, p)
    t, costs = choose_threshold(y, p, cost_fn=5, cost_fp=1)
    assert abs(t - 1 / 6) <= 0.02  # decline when p * 5 > (1 - p) * 1
    assert len(costs) == 99


def test_evaluate_reports_sane_metrics():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=5000)
    y = rng.binomial(1, p)
    m = evaluate(y, p, 0.3, cost_fn=5, cost_fp=1)
    assert 0.7 < m["roc_auc"] < 0.9
    assert 0 < m["ks"] < 1
    assert 0 <= m["approval_rate"] <= 1
    assert m["expected_cost"] < m["expected_cost_approve_all"]


def test_calibrator_clips_and_interpolates():
    cal = Calibrator(x=[0.1, 0.5, 0.9], y=[0.0, 0.4, 1.0])
    out = cal(np.array([0.0, 0.3, 0.5, 2.0]))
    assert np.allclose(out, [0.0, 0.2, 0.4, 1.0])
