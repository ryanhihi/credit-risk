import pandas as pd
import pytest

from creditrisk.data import TARGET, clean, split


def test_clean_folds_undocumented_codes(raw):
    df = raw.head(4).copy()
    df["EDUCATION"] = [0, 5, 6, 2]
    df["MARRIAGE"] = [0, 1, 2, 3]
    out = clean(df)
    assert out["EDUCATION"].tolist() == [4, 4, 4, 2]
    assert out["MARRIAGE"].tolist() == [3, 1, 2, 3]


def test_clean_rejects_duplicate_clients(raw):
    with pytest.raises(ValueError):
        clean(pd.concat([raw.head(3), raw.head(1)]))


def test_split_is_disjoint_stratified_and_sized(raw):
    train, val, test = split(raw, seed=1)
    ids = [set(d["ID"]) for d in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(train) + len(val) + len(test) == len(raw)
    assert abs(len(test) / len(raw) - 0.2) < 0.01 and abs(len(val) / len(raw) - 0.2) < 0.01
    rate = raw[TARGET].mean()
    for d in (train, val, test):
        assert abs(d[TARGET].mean() - rate) < 0.01


def test_split_is_reproducible(raw):
    a, _, _ = split(raw, seed=3)
    b, _, _ = split(raw, seed=3)
    assert a["ID"].tolist() == b["ID"].tolist()
