import json
import os

import pytest

from creditrisk import schema as S
from creditrisk.config import ROOT

MODEL_DIR = ROOT / os.environ.get("CREDITRISK_MODEL_DIR", "models")
pytestmark = pytest.mark.skipif(not (MODEL_DIR / "credit_model.joblib").exists(),
                                reason="trained model not present (run `make train`)")


def test_scorer_outputs_decision_and_band(small_df):
    from creditrisk.predict import Scorer
    out = Scorer().score(small_df.head(50))
    assert set(out["decision"]) <= {"APPROVE", "REJECT"}
    assert out["probability_of_default"].between(0, 1).all()


def test_scorer_rejects_missing_columns(small_df):
    from creditrisk.predict import Scorer
    with pytest.raises(ValueError):
        Scorer().score(small_df[S.MODEL_INPUTS].drop(columns=["credit_score"]))


def test_metadata_has_threshold():
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    assert 0 < meta["decision_threshold"] < 1


def test_fastapi_endpoints(small_df):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from api.app import app
    from fastapi.testclient import TestClient
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    rec = small_df[S.MODEL_INPUTS].iloc[0].where(small_df[S.MODEL_INPUTS].iloc[0].notna(), None).to_dict()
    r = client.post("/predict", json=rec)
    assert r.status_code == 200
    assert r.json()["decision"] in {"APPROVE", "REJECT"}
