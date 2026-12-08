"""Synthetic applicants shaped like the UCI data, so tests and CI never need the real file."""
import numpy as np
import pandas as pd
import pytest

from creditrisk.features import BILL_COLS, PAY_COLS, PAYAMT_COLS


def make_raw(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n)
    limit = rng.choice([10_000, 50_000, 100_000, 200_000, 500_000], n).astype(float)
    pay = np.clip(np.round(risk[:, None] + rng.normal(0, 0.7, (n, 6))), -2, 8).astype(int)
    bills = limit[:, None] * np.clip(rng.uniform(0, 1, (n, 6)) + 0.1 * risk[:, None], -0.1, 1.2)
    paid = np.abs(bills) * rng.uniform(0, 0.3, (n, 6)) * np.where(risk[:, None] > 1, 0.3, 1.0)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-1.5 + 1.2 * risk))))
    df = pd.DataFrame(
        {
            "ID": np.arange(1, n + 1),
            "LIMIT_BAL": limit,
            "SEX": rng.integers(1, 3, n),
            "EDUCATION": rng.integers(1, 5, n),
            "MARRIAGE": rng.integers(1, 4, n),
            "AGE": rng.integers(21, 70, n),
        }
    )
    for k in range(6):
        df[PAY_COLS[k]] = pay[:, k]
        df[BILL_COLS[k]] = bills[:, k].round()
        df[PAYAMT_COLS[k]] = paid[:, k].round()
    df["default"] = y
    return df


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def trained(raw):
    from creditrisk.data import split
    from creditrisk.modeling import train_model

    train, val, test = split(raw, seed=0)
    result = train_model(train, val, n_trials=2, seed=0, nfold=3, max_rounds=200)
    return result, test


@pytest.fixture(scope="session")
def model(trained):
    return trained[0].model


@pytest.fixture(scope="session")
def test_df(trained):
    return trained[1]
