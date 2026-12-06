import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def serving_module(monkeypatch):
    pytest.importorskip("flask")
    path = ROOT / "sagemaker" / "serve" / "serve.py"
    spec = importlib.util.spec_from_file_location("adaptive_tutor_sagemaker_serve_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "MODEL_DIR", ROOT / "results")
    monkeypatch.setattr(module, "MODEL_PATH", ROOT / "results" / "calibrated_model.joblib")
    monkeypatch.setattr(module, "MODEL", None)
    monkeypatch.setattr(module, "CLASSES", None)
    return module


def test_sagemaker_health_and_invocation_contract_with_real_project_model(serving_module):
    client = serving_module.app.test_client()
    threshold = json.loads((ROOT / "results" / "threshold.json").read_text(encoding="utf-8"))

    ping = client.get("/ping")
    response = client.post("/invocations", json={"answers": ["The convolution layer learns filters to detect image edges."]})

    assert ping.status_code == 200
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["classes"] == threshold["classes"]
    assert len(payload["probabilities"]) == 1
    assert sum(payload["probabilities"][0]) == pytest.approx(1.0)


def test_sagemaker_rejects_invalid_invocation_payload(serving_module):
    response = serving_module.app.test_client().post("/invocations", json={"answers": []})
    assert response.status_code == 400


def test_failed_model_class_validation_does_not_cache_partial_initialization(serving_module, monkeypatch, tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "threshold.json").write_text(
        json.dumps({"classes": ["expected-class"]}), encoding="utf-8"
    )
    candidate = SimpleNamespace(
        classes_=["different-class"],
        predict_proba=lambda answers: [[1.0] for _ in answers],
    )
    load_calls = []

    def fake_load(path):
        load_calls.append(path)
        return candidate

    monkeypatch.setattr(serving_module, "MODEL_DIR", model_dir)
    monkeypatch.setattr(serving_module, "MODEL_PATH", model_dir / "calibrated_model.joblib")
    monkeypatch.setattr(serving_module.joblib, "load", fake_load)

    for _ in range(2):
        with pytest.raises(ValueError, match="do not match"):
            serving_module.load_model()
        assert serving_module.MODEL is None
        assert serving_module.CLASSES is None

    assert len(load_calls) == 2
