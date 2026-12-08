import pytest
from fastapi.testclient import TestClient

from creditrisk.api import _EXAMPLE, create_app
from creditrisk.features import RAW_FEATURES


@pytest.fixture(scope="module")
def client(model):
    with TestClient(create_app(model)) as c:
        yield c


def applicant(row) -> dict:
    return {k: (int(row[k]) if k.startswith("PAY_") and not k.startswith("PAY_AMT") else float(row[k])) for k in RAW_FEATURES}


def test_health(client, model):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_version": model.version}


def test_model_info(client, model):
    body = client.get("/model").json()
    assert body["threshold"] == model.threshold and "LIMIT_BAL" in body["features"]


def test_score_single(client, model):
    r = client.post("/score", json=_EXAMPLE)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["probability_of_default"] <= 1
    assert body["decision"] in {"approve", "decline"}
    assert len(body["reasons"]) <= 3
    assert body["model_version"] == model.version


def test_reasons_can_be_turned_off(client):
    assert client.post("/score?reasons=0", json=_EXAMPLE).json()["reasons"] == []


def test_batch_matches_single(client, test_df):
    rows = [applicant(r) for _, r in test_df.head(5).iterrows()]
    batch = client.post("/score/batch", json={"applicants": rows}).json()["results"]
    assert len(batch) == 5
    single = client.post("/score", json=rows[2]).json()
    assert batch[2]["probability_of_default"] == single["probability_of_default"]


@pytest.mark.parametrize(
    "change",
    [{"SEX": 2}, {"AGE": 30}, {"PAY_1": 12}, {"LIMIT_BAL": 0}, {"PAY_AMT1": -5}],
    ids=["protected-sex", "protected-age", "pay-out-of-range", "zero-limit", "negative-payment"],
)
def test_invalid_or_protected_input_is_rejected(client, change):
    assert client.post("/score", json=_EXAMPLE | change).status_code == 422


def test_missing_field_and_empty_batch_rejected(client):
    body = dict(_EXAMPLE)
    body.pop("BILL_AMT3")
    assert client.post("/score", json=body).status_code == 422
    assert client.post("/score/batch", json={"applicants": []}).status_code == 422
