from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import joblib
from fastapi.testclient import TestClient

from src.data import ALLOWED_BOSSES, POST_FEATURES, PRE_FEATURES, boss_difficulty_pairs, load_raid_data
from src.drift import psi, simulate
from src.explain import shap_values_for
from src.models import make_preprocessor, train_model

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "scrapper_raid_data.csv"


def test_schema_and_requested_filtering():
    frame = load_raid_data(CSV)
    assert len(frame) > 0
    assert set(frame.current_boss.unique()) <= set(ALLOWED_BOSSES)
    assert frame.cleared.eq(1).all()
    assert set(POST_FEATURES) <= set(frame.columns)


def test_boss_difficulty_pairs_are_nonempty_for_requested_bosses():
    pairs = boss_difficulty_pairs(load_raid_data(CSV))
    assert set(pairs) == set(ALLOWED_BOSSES)
    assert all(values for values in pairs.values())


def test_pre_and_post_feature_contracts():
    assert set(PRE_FEATURES) < set(POST_FEATURES)
    assert "support_ap" in POST_FEATURES


def test_preprocessor_handles_categorical_and_numeric_columns():
    X = pd.DataFrame({"class": ["Bard", "Artist"], "cp": [1.0, 2.0]})
    prep = make_preprocessor(["class"], ["cp"])
    transformed = prep.fit_transform(X)
    assert transformed.shape[0] == 2
    assert transformed.shape[1] >= 2


def test_drift_psi_zero_for_same_distribution():
    values = pd.Series(np.arange(100))
    assert psi(values, values) == pytest.approx(0.0)


def test_drift_simulation_changes_covariates():
    shifted, stats = simulate(load_raid_data(CSV), cp_inflation=.2, buff_decay=.15, boss_mix_shift=.25)
    assert shifted.scrapper_cp.mean() > load_raid_data(CSV).scrapper_cp.mean()
    assert shifted.support_ap.mean() < load_raid_data(CSV).support_ap.mean()
    assert not stats.empty


def test_api_health_and_metadata():
    from api.main import app
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    meta = client.get("/api/metadata")
    assert meta.status_code == 200
    assert "raid" in meta.json()


def test_prediction_endpoint_blocks_invalid_pair():
    from api.main import app
    client = TestClient(app)
    payload = {"mode":"Post-Raid","current_boss":"Archbishop Arcenos","difficulty":"Hard","support_class":"Bard","scrapper_cp":5000,"support_cp":4000,"support_ap":.8,"support_brand":.9,"support_identity":.7,"support_hyper":.4}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["valid"] is False


def test_model_training_serialization_and_shap_shape(tmp_path):
    frame = load_raid_data(CSV).head(80).reset_index(drop=True)
    X = frame[PRE_FEATURES]
    y = frame.scrapper_dps
    path = tmp_path / "ridge.joblib"
    metrics, predictions = train_model("Ridge", X, y, ["support_class", "current_boss", "difficulty"], ["support_cp", "scrapper_cp"], path, n_iter=1)
    assert path.exists()
    assert len(predictions) == len(X)
    model = joblib.load(path)
    values, names, matrix = shap_values_for(model, X.head(5))
    assert values.shape == (5, len(names))
    assert matrix.shape[1] == len(names)
    assert metrics["mae"] >= 0


def test_all_read_and_write_api_endpoints_with_artifacts():
    from api.main import app
    client = TestClient(app)
    assert client.get("/manus-routes.json").status_code == 200
    assert len(client.get("/api/leaderboard?dataset=Lost%20Ark%20Scrapper&mode=Post-Raid").json()) == 5
    diagnostics = client.get("/api/diagnostics?dataset=Lost%20Ark%20Scrapper&mode=Post-Raid&model=Gradient%20Boosting").json()
    assert {"shap_beeswarm", "shap_bar", "shap_dependence", "residuals", "actual_predicted", "learning_curve"} <= set(diagnostics)
    assert diagnostics["shap_dependence"].startswith("/artifacts/")
    assert client.get(diagnostics["shap_dependence"]).status_code == 200
    assert client.get("/api/slices?mode=Post-Raid&model=Gradient%20Boosting&slice_name=support_class").status_code == 200
    valid = {"mode":"Post-Raid","current_boss":"Archbishop Arcenos","difficulty":"Level 3","support_class":"Bard","scrapper_cp":5000,"support_cp":4000,"support_ap":0.8,"support_brand":0.9,"support_identity":0.7,"support_hyper":0.4}
    prediction = client.post("/api/predict", json=valid)
    assert prediction.status_code == 200 and prediction.json()["valid"] is True
    assert {x["model"] for x in prediction.json()["predictions"]} == {"Ridge", "Gradient Boosting", "MLP"}
    drift = client.get("/api/drift?cp_inflation=0.1&buff_decay=0.1&boss_mix_shift=0.1")
    assert drift.status_code == 200 and len(drift.json()["drift_stats"]) >= 7
