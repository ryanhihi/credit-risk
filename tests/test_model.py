import numpy as np

from creditrisk.batch import score_frame
from creditrisk.model import CreditModel


def test_trained_model_ranks_better_than_chance(model, test_df):
    from sklearn.metrics import roc_auc_score

    p = model.predict_proba(test_df)
    assert ((p >= 0) & (p <= 1)).all()
    assert roc_auc_score(test_df["default"], p) > 0.7


def test_save_load_roundtrip_without_pickle(model, test_df, tmp_path):
    model.save(tmp_path)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["calibration.json", "metadata.json", "model.txt"]
    loaded = CreditModel.load(tmp_path)
    assert loaded.version == model.version and len(loaded.version) == 12
    assert np.allclose(loaded.predict_proba(test_df), model.predict_proba(test_df))
    assert "drift_reference" in loaded.metadata


def test_decision_follows_threshold(model, test_df):
    scores = model.score(test_df, top_k=0)
    for s in scores:
        assert s["decision"] == ("approve" if s["probability_of_default"] < model.threshold else "decline") \
            or abs(s["probability_of_default"] - model.threshold) < 1e-4  # rounding at the boundary
        assert s["reasons"] == []


def test_reason_codes_push_risk_up_and_are_sorted(model, test_df):
    riskiest = test_df.iloc[[int(np.argmax(model.predict_proba(test_df)))]]
    reasons = model.explain(riskiest, top_k=3)[0]
    assert 1 <= len(reasons) <= 3
    contribs = [r["contribution"] for r in reasons]
    assert all(c > 0 for c in contribs) and contribs == sorted(contribs, reverse=True)
    assert all(r["description"] for r in reasons)


def test_batch_scoring_adds_columns(model, test_df):
    out = score_frame(model, test_df.head(20), top_k=2)
    assert {"probability_of_default", "decision", "reason_1", "reason_2", "model_version"} <= set(out.columns)
    assert len(out) == 20 and out["ID"].tolist() == test_df.head(20)["ID"].tolist()
