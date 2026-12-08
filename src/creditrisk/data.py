"""Load, clean and split the UCI "Default of Credit Card Clients" dataset.

Source: I-Cheng Yeh, UCI Machine Learning Repository, CC BY 4.0.
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

30,000 credit-card holders in Taiwan, April-September 2005: credit limit,
demographics, six months of repayment status, bill amounts and payments, and
whether the holder defaulted the following month.

Run `python -m creditrisk.data` to download it into data/raw/.
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW_FILE = "default of credit card clients.xls"
TARGET = "default"
DEFAULT_DATA_DIR = Path("data/raw")


def download(dest: Path = DEFAULT_DATA_DIR) -> Path:
    """Download and unzip the dataset; returns the path of the .xls file."""
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / RAW_FILE
    if target.exists():
        return target
    with urllib.request.urlopen(UCI_URL, timeout=60) as resp:  # noqa: S310 - fixed, trusted URL
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extract(RAW_FILE, dest)
    return target


def load_raw(path: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Read the .xls (or a directory holding it) into a frame with tidy column names."""
    path = Path(path)
    if path.is_dir():
        path = path / RAW_FILE
    df = pd.read_excel(path, header=1)  # row 0 holds X1..X23 codes, row 1 the names
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": TARGET})
    return clean(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fold undocumented category codes into 'other' and check one row per client."""
    out = df.copy()
    # EDUCATION: 1 graduate school, 2 university, 3 high school, 4 other; 0/5/6 are undocumented.
    out["EDUCATION"] = out["EDUCATION"].where(out["EDUCATION"].isin([1, 2, 3]), 4)
    # MARRIAGE: 1 married, 2 single, 3 other; 0 is undocumented.
    out["MARRIAGE"] = out["MARRIAGE"].where(out["MARRIAGE"].isin([1, 2]), 3)
    out[TARGET] = out[TARGET].astype(int)
    if out["ID"].duplicated().any():
        raise ValueError("expected one row per client ID")
    return out


def split(
    df: pd.DataFrame, seed: int = 42, val_size: float = 0.2, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation/test split by client.

    Each client appears once, so a stratified split cannot leak a client across
    sets. The data has no application date, so an out-of-time split (the right
    choice for a live credit model) is not possible here.
    """
    train_val, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val[TARGET], random_state=seed)
    ids = [set(part["ID"]) for part in (train, val, test)]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise AssertionError("client IDs leak across splits")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the UCI credit default dataset.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    path = download(args.dest)
    df = load_raw(path)
    print(f"{path}: {len(df):,} clients, default rate {df[TARGET].mean():.1%}")


if __name__ == "__main__":
    main()
