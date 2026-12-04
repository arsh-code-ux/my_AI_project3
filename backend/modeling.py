from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from backend.data import FEATURES, RISK_LABELS, TARGET, generate_demo_data

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "triage_model.joblib"
REPORT_PATH = ARTIFACT_DIR / "evaluation.json"


def _models(seed: int) -> dict[str, Pipeline]:
    return {
        "Decision Tree": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=seed)),
        ]),
        "Random Forest": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=180, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1)),
        ]),
        "Support Vector Machine": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", CalibratedClassifierCV(SVC(C=1.5, kernel="rbf", class_weight="balanced", random_state=seed), method="sigmoid", cv=3)),
        ]),
    }


def train_and_evaluate(rows: int = 2400, seed: int = 42) -> dict[str, Any]:
    """Train three comparable models and persist the best validation-F1 model."""
    dataset = generate_demo_data(rows=rows, seed=seed)
    train_x, test_x, train_y, test_y = train_test_split(
        dataset[FEATURES], dataset[TARGET], test_size=0.25, random_state=seed, stratify=dataset[TARGET]
    )
    comparison: list[dict[str, Any]] = []
    trained: dict[str, Pipeline] = {}
    for name, model in _models(seed).items():
        model.fit(train_x, train_y)
        predicted = model.predict(test_x)
        comparison.append({
            "model": name,
            "accuracy": round(float(accuracy_score(test_y, predicted)), 4),
            "precision_macro": round(float(precision_score(test_y, predicted, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(test_y, predicted, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(test_y, predicted, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(test_y, predicted, labels=RISK_LABELS).tolist(),
        })
        trained[name] = model

    best = max(comparison, key=lambda row: row["f1_macro"])
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": trained[best["model"]], "features": FEATURES, "labels": RISK_LABELS, "model_name": best["model"]}, MODEL_PATH)
    report = {
        "dataset": {"rows": len(dataset), "source": "synthetic educational demo data", "seed": seed},
        "split": {"train": len(train_x), "test": len(test_x), "strategy": "stratified 75/25 split"},
        "labels": RISK_LABELS,
        "models": comparison,
        "selected_model": best["model"],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_bundle() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        train_and_evaluate()
    return joblib.load(MODEL_PATH)


def predict_risk(values: dict[str, Any]) -> dict[str, Any]:
    bundle = load_bundle()
    record = {feature: values[feature] for feature in bundle["features"]}
    features_frame = pd.DataFrame([record], columns=bundle["features"])
    model = bundle["model"]
    probabilities = model.predict_proba(features_frame)[0]
    predicted = str(model.classes_[int(np.argmax(probabilities))])
    scores = {str(label): round(float(score), 4) for label, score in zip(model.classes_, probabilities)}
    drivers = []
    driver_checks = [
        ("spo2", values["spo2"] < 93, "Oxygen saturation is below the demo reference threshold."),
        ("breathlessness", values["breathlessness"] == 1, "Breathlessness was reported."),
        ("chest_pain", values["chest_pain"] == 1, "Chest pain was reported."),
        ("systolic_bp", values["systolic_bp"] < 90, "Systolic blood pressure is low relative to the demo rule."),
        ("temperature_c", values["temperature_c"] >= 39, "Temperature is elevated in this demo rule set."),
        ("heart_rate", values["heart_rate"] >= 115, "Heart rate is elevated in this demo rule set."),
        ("age", values["age"] >= 70, "Age contributes to risk grouping in the demo data."),
    ]
    for feature, condition, message in driver_checks:
        if condition:
            drivers.append({"feature": feature, "message": message})
    if not drivers:
        drivers.append({"feature": "profile", "message": "No prominent demo rule flags; this does not rule out illness."})
    return {"risk_category": predicted, "probabilities": scores, "drivers": drivers, "model_name": bundle["model_name"]}


def evaluation_report() -> dict[str, Any]:
    if not REPORT_PATH.exists():
        return train_and_evaluate()
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))