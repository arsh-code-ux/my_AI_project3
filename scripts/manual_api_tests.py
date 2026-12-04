from __future__ import annotations

import json
import math
import sys

import requests


BASE_URL = "http://127.0.0.1:8000"
PROFILE = {
    "age": 35,
    "temperature_c": 37.0,
    "heart_rate": 78,
    "systolic_bp": 120,
    "spo2": 98,
    "fever": 0,
    "cough": 0,
    "breathlessness": 0,
    "chest_pain": 0,
    "fatigue": 0,
    "headache": 0,
    "nausea": 0,
    "notes": "",
    "consent_to_save": False,
}


def run_case(name: str, expected: str, operation) -> bool:
    try:
        actual = operation()
        passed = bool(actual[0])
        actual_text = actual[1]
    except requests.RequestException as error:
        passed = False
        actual_text = f"API request failed: {error}"
    except Exception as error:  # Keep the runner going so all cases are reported.
        passed = False
        actual_text = f"Unexpected test error: {type(error).__name__}: {error}"

    print(f"\nTEST: {name}")
    print(f"Expected: {expected}")
    print(f"Actual:   {actual_text}")
    print(f"Result:   {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> int:
    try:
        health = requests.get(f"{BASE_URL}/health", timeout=3)
        health.raise_for_status()
    except requests.RequestException as error:
        print(f"Backend unavailable at {BASE_URL}: {error}")
        print("Start it first: ./.venv/bin/uvicorn backend.api:app --host 127.0.0.1 --port 8000")
        return 2

    passed = []

    def normal_case():
        response = requests.post(f"{BASE_URL}/screen", json=PROFILE, timeout=8)
        body = response.json()
        score_total = sum(body.get("probabilities", {}).values())
        valid = response.status_code == 200 and body.get("risk_category") in {"Low", "Moderate", "High", "Urgent"} and math.isclose(score_total, 1, abs_tol=0.002) and bool(body.get("disclaimer"))
        return valid, f"HTTP {response.status_code}; risk={body.get('risk_category')}; probability_total={score_total:.3f}; disclaimer={'present' if body.get('disclaimer') else 'missing'}"

    passed.append(run_case("Normal profile", "HTTP 200, a valid risk group, probabilities totaling approximately 1, and disclaimer", normal_case))

    def ambiguous_case():
        payload = {**PROFILE, "cough": 1, "fatigue": 1, "headache": 1}
        response = requests.post(f"{BASE_URL}/screen", json=payload, timeout=8)
        body = response.json()
        valid = response.status_code == 200 and bool(body.get("risk_category")) and bool(body.get("probabilities"))
        return valid, f"HTTP {response.status_code}; risk={body.get('risk_category')}; result returned for mixed symptoms"

    passed.append(run_case("Ambiguous symptoms", "HTTP 200 and a scored result for cough + fatigue + headache", ambiguous_case))

    def emergency_case():
        payload = {**PROFILE, "chest_pain": 1}
        response = requests.post(f"{BASE_URL}/screen", json=payload, timeout=8)
        body = response.json()
        message = body.get("urgent_message") or ""
        valid = response.status_code == 200 and "emergency" in message.lower()
        return valid, f"HTTP {response.status_code}; urgent_message={message or 'missing'}"

    passed.append(run_case("Emergency-sign handling", "HTTP 200 and separate emergency-services warning for chest pain", emergency_case))

    def invalid_case():
        payload = {**PROFILE, "spo2": 120}
        response = requests.post(f"{BASE_URL}/screen", json=payload, timeout=8)
        body = response.json()
        detail = json.dumps(body.get("detail", []))
        valid = response.status_code == 422 and "spo2" in detail.lower()
        return valid, f"HTTP {response.status_code}; validation detail={detail}"

    passed.append(run_case("Invalid SpO2 boundary", "HTTP 422 with an SpO2 range validation error for value 120", invalid_case))

    def no_consent_case():
        before_response = requests.get(f"{BASE_URL}/history?limit=100", timeout=4)
        before_response.raise_for_status()
        before_ids = {row["id"] for row in before_response.json()["items"]}
        payload = {**PROFILE, "age": 36, "consent_to_save": False}
        submit_response = requests.post(f"{BASE_URL}/screen", json=payload, timeout=8)
        body = submit_response.json()
        after_response = requests.get(f"{BASE_URL}/history?limit=100", timeout=4)
        after_response.raise_for_status()
        after_ids = {row["id"] for row in after_response.json()["items"]}
        not_saved = body.get("screening_id") not in after_ids and before_ids == after_ids
        valid = submit_response.status_code == 200 and not_saved
        return valid, f"HTTP {submit_response.status_code}; returned screening ID absent from history={not_saved}"

    passed.append(run_case("No-consent privacy", "HTTP 200, but submitted record is not added to local history", no_consent_case))

    total_passed = sum(passed)
    print(f"\nSUMMARY: {total_passed}/{len(passed)} manual API cases passed")
    return 0 if total_passed == len(passed) else 1


if __name__ == "__main__":
    sys.exit(main())