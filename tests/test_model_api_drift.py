import numpy as np
import pytest
from fastapi.testclient import TestClient

from matchrank.data import generate_dataset
from matchrank.drift import drift_report, population_stability_index
from matchrank.features import FEATURE_NAMES
from matchrank.model import load_artifact, save_artifact, train_and_evaluate


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    ds = generate_dataset(seed=42, n_jobs=200, n_candidates=300,
                          jobs_per_candidate=30)
    model, report = train_and_evaluate(dataset=ds)
    return model, report


def test_training_beats_keyword_baseline(trained):
    _model, report = trained
    assert report["test"]["ndcg@10"] > report["baseline"]["ndcg@10"]
    assert report["test"]["roc_auc"] > report["baseline"]["roc_auc"]
    assert report["selected_model"] in (
        "logistic_regression", "hist_gradient_boosting")


def test_metadata_is_versioned_and_complete(trained):
    model, _report = trained
    meta = model.metadata
    assert meta["model_version"].startswith("1.0.0+")
    assert len(meta["data_hash"]) == 64
    assert meta["split_sizes"]["train"] > meta["split_sizes"]["test"]
    assert "test_metrics" in meta and "baseline_test_metrics" in meta


def test_artifact_round_trip(trained, tmp_path):
    model, _report = trained
    save_artifact(model, directory=tmp_path)
    loaded = load_artifact(directory=tmp_path)
    assert loaded is not None
    assert loaded.metadata["data_hash"] == model.metadata["data_hash"]
    assert (tmp_path / "metadata.json").exists()
    assert load_artifact(directory=tmp_path / "missing") is None


def test_psi_identical_distributions_is_zero():
    sample = np.linspace(0, 1, 1000)
    assert population_stability_index(sample, sample.copy()) == pytest.approx(0.0, abs=1e-9)


def test_psi_detects_shift_and_grows_with_shift_size():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 5000)
    small = rng.normal(0.2, 1, 5000)
    large = rng.normal(1.5, 1, 5000)
    psi_small = population_stability_index(reference, small)
    psi_large = population_stability_index(reference, large)
    assert 0 < psi_small < psi_large
    assert psi_large > 0.25  # "significant" by the usual rule of thumb


def test_psi_rejects_empty():
    with pytest.raises(ValueError):
        population_stability_index(np.array([]), np.array([1.0]))


def test_drift_report_covers_all_features_sorted():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(500, len(FEATURE_NAMES)))
    cur = rng.normal(loc=0.5, size=(500, len(FEATURE_NAMES)))
    rows = drift_report(ref, cur)
    assert len(rows) == len(FEATURE_NAMES)
    assert rows[0]["psi"] >= rows[-1]["psi"]
    assert all(r["status"] in ("stable", "moderate", "significant") for r in rows)


@pytest.fixture(scope="module")
def client():
    from matchrank.api import app
    return TestClient(app)


def test_api_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model-info").json()
    assert info["model_version"]
    assert info["test_metrics"]["ndcg@10"] > 0


def test_api_match_ranks_and_explains(client):
    payload = {
        "candidate": {
            "skills": {"python": 3, "ml": 2, "sklearn": 2, "sql": 3},
            "years_experience": 3, "domain": "ml",
            "location": "Atlanta, GA", "wants_remote": True,
            "degree": "bachelor",
        },
        "jobs": [
            {"job_id": "ml-job", "title": "Machine Learning Engineer",
             "company": "Fernway", "domain": "ml",
             "core_skills": ["python", "machine learning", "scikit-learn", "sql"],
             "nice_skills": ["docker"], "min_years": 2, "remote": True},
            {"job_id": "fe-job", "title": "Frontend Software Engineer",
             "company": "Pixelbay", "domain": "frontend",
             "core_skills": ["javascript", "react", "css", "html"],
             "nice_skills": [], "min_years": 2, "remote": True},
        ],
        "top_k": 2,
    }
    response = client.post("/match", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["results"][0]["job_id"] == "ml-job"
    assert body["results"][0]["score"] > body["results"][1]["score"]
    assert "python" in body["results"][0]["matched_skills"]
    assert body["results"][0]["reasons"]


def test_api_match_uses_catalog_and_validates_input(client):
    ok = client.post("/match", json={
        "candidate": {"skills": {"swift": 2, "swiftui": 2},
                      "years_experience": 2, "domain": "mobile"},
        "top_k": 5,
    })
    assert ok.status_code == 200
    assert len(ok.json()["results"]) == 5
    bad = client.post("/match", json={
        "candidate": {"skills": {}, "years_experience": -1}, "top_k": 5})
    assert bad.status_code == 422
