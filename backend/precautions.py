from __future__ import annotations

import json
import os

import requests


def _fallback(emergency: bool) -> dict[str, str]:
    message = (
        "A demo emergency flag was triggered. This tool cannot assess an emergency; contact local emergency services or a qualified clinician now."
        if emergency else
        "This screening is an educational demonstration, not individualized health advice. For symptoms or concerns, contact a qualified healthcare professional."
    )
    return {"message": message, "source": "static safety fallback"}


def precautionary_message(risk_category: str, emergency: bool) -> dict[str, str]:
    """Optionally create generic, non-diagnostic copy; no patient inputs leave the app."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return _fallback(emergency)

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    schema = {
        "name": "precautionary_copy",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
            "additionalProperties": False,
        },
    }
    prompt = (
        "Write one short, generic safety disclaimer for a classroom symptom-screening demo. "
        "Do not diagnose, name diseases, suggest treatments, medication, or lifestyle changes. "
        "Say the tool is not medical advice and encourage a qualified professional for concerns. "
        "If emergency_flag is true, clearly say to contact local emergency services now. "
        f"Only these non-identifying demo values are provided: risk_band={risk_category}; emergency_flag={str(emergency).lower()}."
    )
    try:
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema", "json_schema": schema},
                "temperature": 0.1,
            },
            timeout=6,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        message = json.loads(content)["message"].strip()
        if not message or len(message) > 700:
            return _fallback(emergency)
        return {"message": message, "source": "optional LLM; coarse demo fields only"}
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return _fallback(emergency)