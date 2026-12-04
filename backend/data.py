from __future__ import annotations

import numpy as np
import pandas as pd


FEATURES = [
    "age",
    "temperature_c",
    "heart_rate",
    "systolic_bp",
    "spo2",
    "fever",
    "cough",
    "breathlessness",
    "chest_pain",
    "fatigue",
    "headache",
    "nausea",
]
TARGET = "risk_category"
RISK_LABELS = ["Low", "Moderate", "High", "Urgent"]


def generate_demo_data(rows: int = 1600, seed: int = 42) -> pd.DataFrame:
    """Generate explicitly synthetic examples for demonstrating the ML workflow."""
    if rows < 80:
        raise ValueError("At least 80 rows are required to create a useful demo dataset.")

    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 91, rows),
            "temperature_c": np.clip(rng.normal(37.0, 0.9, rows), 34.0, 41.5).round(1),
            "heart_rate": np.clip(rng.normal(82, 17, rows), 42, 155).round().astype(int),
            "systolic_bp": np.clip(rng.normal(122, 19, rows), 75, 205).round().astype(int),
            "spo2": np.clip(rng.normal(97, 2.2, rows), 82, 100).round().astype(int),
            "fever": rng.binomial(1, 0.28, rows),
            "cough": rng.binomial(1, 0.36, rows),
            "breathlessness": rng.binomial(1, 0.15, rows),
            "chest_pain": rng.binomial(1, 0.09, rows),
            "fatigue": rng.binomial(1, 0.32, rows),
            "headache": rng.binomial(1, 0.22, rows),
            "nausea": rng.binomial(1, 0.14, rows),
        }
    )

    severity = (
        (frame["temperature_c"] >= 39).astype(int)
        + (frame["heart_rate"] >= 115).astype(int)
        + (frame["systolic_bp"] < 90).astype(int)
        + (frame["spo2"] < 93).astype(int) * 2
        + frame["breathlessness"] * 2
        + frame["chest_pain"] * 2
        + frame["fever"]
        + (frame["age"] >= 70).astype(int)
    )
    severity += rng.binomial(1, 0.08, rows)
    frame[TARGET] = pd.cut(
        severity,
        bins=[-1, 1, 2, 4, np.inf],
        labels=RISK_LABELS,
    ).astype(str)
    return frame