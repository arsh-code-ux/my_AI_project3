from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.modeling import evaluation_report, predict_risk
from backend.precautions import precautionary_message

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "artifacts" / "screenings.sqlite3"

app = FastAPI(
    title="SymptomSense Educational Screening API",
    version="1.0.0",
    description="Synthetic-data educational risk grouping only; not a diagnostic or medical device.",
)


class ScreeningInput(BaseModel):
    age: int = Field(ge=18, le=120)
    temperature_c: float = Field(ge=34, le=42)
    heart_rate: int = Field(ge=30, le=220)
    systolic_bp: int = Field(ge=60, le=260)
    spo2: int = Field(ge=50, le=100)
    fever: int = Field(ge=0, le=1)
    cough: int = Field(ge=0, le=1)
    breathlessness: int = Field(ge=0, le=1)
    chest_pain: int = Field(ge=0, le=1)
    fatigue: int = Field(ge=0, le=1)
    headache: int = Field(ge=0, le=1)
    nausea: int = Field(ge=0, le=1)
    notes: str = Field(default="", max_length=1000)
    consent_to_save: bool = True


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS screenings (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            risk_category TEXT NOT NULL,
            input_json TEXT NOT NULL,
            result_json TEXT NOT NULL
        )"""
    )
    return connection


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "scope": "educational, non-diagnostic demo"}


@app.get("/evaluation")
def get_evaluation() -> dict:
    try:
        return evaluation_report()
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Model evaluation unavailable: {error}") from error


@app.post("/screen")
def screen(payload: ScreeningInput) -> dict:
    values = payload.model_dump()
    try:
        result = predict_risk(values)
    except Exception as error:
        raise HTTPException(status_code=503, detail="Screening model is unavailable. Please try again later.") from error

    emergency = payload.spo2 < 90 or payload.chest_pain == 1 or payload.breathlessness == 1
    result["urgent_message"] = (
        "Potential emergency sign reported. Contact local emergency services or seek urgent professional care now."
        if emergency else None
    )
    result["precautionary_message"] = precautionary_message(result["risk_category"], emergency)
    result["disclaimer"] = (
        "Educational demonstration only. This synthetic-data model cannot diagnose, rule out, or treat any condition. "
        "For health concerns, contact a qualified healthcare professional."
    )
    result["screening_id"] = str(uuid4())
    result["created_at"] = datetime.now(timezone.utc).isoformat()

    if payload.consent_to_save:
        stored_values = {key: value for key, value in values.items() if key != "notes"}
        with _connect() as connection:
            connection.execute(
                "INSERT INTO screenings VALUES (?, ?, ?, ?, ?)",
                (result["screening_id"], result["created_at"], result["risk_category"],
                 json.dumps(stored_values), json.dumps(result)),
            )
    return result


@app.get("/history")
def history(limit: int = 20) -> dict:
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id, created_at, risk_category, result_json FROM screenings ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {"items": [{"id": row[0], "created_at": row[1], "risk_category": row[2], "result": json.loads(row[3])} for row in rows]}


@app.delete("/history")
def clear_history() -> dict[str, int]:
    with _connect() as connection:
        cursor = connection.execute("DELETE FROM screenings")
        return {"deleted": cursor.rowcount}