import numpy as np
import pandas as pd

from creditrisk.fairness import audit, to_markdown


def test_audit_covers_every_group(raw):
    rng = np.random.default_rng(0)
    table = audit(raw, raw["default"].to_numpy(), rng.uniform(size=len(raw)), threshold=0.5)
    assert set(table["attribute"]) == {"sex", "age", "marital status", "education"}
    assert table.groupby("attribute")["n"].sum().eq(len(raw)).all()
    assert np.allclose(table.groupby("attribute")["adverse_impact_ratio"].max(), 1.0)


def test_four_fifths_flag(raw):
    df = raw.copy()
    p = np.where(df["SEX"] == 2, 0.9, 0.1)  # decline every woman
    p[(df["SEX"] == 2).to_numpy().nonzero()[0][::2]] = 0.1  # ...then approve half of them
    table = audit(df, df["default"].to_numpy(), p, threshold=0.5)
    sex = table[table["attribute"] == "sex"].set_index("group")
    assert sex.loc["male", "approval_rate"] == 1.0
    assert abs(sex.loc["female", "adverse_impact_ratio"] - 0.5) < 0.01
    assert sex.loc["female", "flag"] == "below 0.80" and sex.loc["male", "flag"] == ""
    assert "| sex | female |" in to_markdown(table)


def test_small_groups_are_not_the_reference(raw):
    df = raw.copy()
    df.loc[df["EDUCATION"] == 4, "EDUCATION"] = 3
    df.loc[df.index[:40], "EDUCATION"] = 4  # a tiny group...
    p = np.where(df["EDUCATION"] == 4, 0.0, 0.4)  # ...that is always approved
    p = np.where(df["EDUCATION"] == 1, 0.1, p)
    table = audit(df, df["default"].to_numpy(), p, threshold=0.5).set_index(["attribute", "group"])
    small = table.loc[("education", "other/unknown")]
    assert small["n"] == 40 and small["flag"].startswith("n < 100")
    assert table.loc[("education", "graduate school"), "adverse_impact_ratio"] == 1.0
