from backend import modeling
from backend.data import FEATURES


def test_training_comparison_and_saved_model_inference(monkeypatch, tmp_path):
    model_path = tmp_path / "model.joblib"
    report_path = tmp_path / "evaluation.json"
    monkeypatch.setattr(modeling, "MODEL_PATH", model_path)
    monkeypatch.setattr(modeling, "REPORT_PATH", report_path)
    monkeypatch.setattr(modeling, "ARTIFACT_DIR", tmp_path)

    report = modeling.train_and_evaluate(rows=800, seed=13)
    assert len(report["models"]) == 3
    assert report["selected_model"] in {row["model"] for row in report["models"]}
    assert all(0 <= row["f1_macro"] <= 1 for row in report["models"])
    assert report_path.exists() and model_path.exists()

    input_values = {
        "age": 35, "temperature_c": 37.0, "heart_rate": 78,
        "systolic_bp": 120, "spo2": 98,
        "fever": 0, "cough": 0, "breathlessness": 0, "chest_pain": 0,
        "fatigue": 0, "headache": 0, "nausea": 0,
    }
    assert set(input_values) == set(FEATURES)
    result = modeling.predict_risk(input_values)
    assert result["risk_category"] in {"Low", "Moderate", "High", "Urgent"}
    assert abs(sum(result["probabilities"].values()) - 1) < 0.001