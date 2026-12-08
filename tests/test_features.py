import numpy as np
import pandas as pd
import pytest

from creditrisk.features import MODEL_FEATURES, PROTECTED, add_features, model_matrix


def test_protected_attributes_are_not_model_inputs():
    assert not set(PROTECTED) & set(MODEL_FEATURES)


def test_model_matrix_shape_order_and_finite(raw):
    X = model_matrix(raw)
    assert list(X.columns) == MODEL_FEATURES
    assert len(X) == len(raw)
    assert np.isfinite(X.to_numpy()).all()


def test_zero_bill_counts_as_paid_in_full(raw):
    row = raw.iloc[[0]].copy()
    for k in range(1, 7):
        row[f"BILL_AMT{k}"] = 0
        row[f"PAY_AMT{k}"] = 0
    out = add_features(row)
    assert out["pay_ratio_1"].iloc[0] == 1.0
    assert out["paid_total_ratio"].iloc[0] == 1.0
    assert out["util_avg"].iloc[0] == 0.0


def test_delay_counts(raw):
    row = raw.iloc[[0]].copy()
    row[["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]] = [2, -1, 0, 3, -2, 1]
    out = add_features(row).iloc[0]
    assert out["months_late"] == 3
    assert out["late_recent_3"] == 1
    assert out["max_delay"] == 3


def test_extreme_ratios_are_clipped(raw):
    row = raw.iloc[[0]].copy()
    row["LIMIT_BAL"] = 1
    row["BILL_AMT1"] = 1_000_000
    assert add_features(row)["util_1"].iloc[0] == 5.0


def test_missing_column_raises(raw):
    with pytest.raises(KeyError, match="PAY_3"):
        model_matrix(raw.drop(columns=["PAY_3"]))
