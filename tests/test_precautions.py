import requests

from backend.precautions import precautionary_message


def test_missing_key_uses_static_safety_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = precautionary_message("Low", False)
    assert result["source"] == "static safety fallback"
    assert "not individualized health advice" in result["message"]


def test_llm_timeout_falls_back_to_emergency_copy(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("backend.precautions.requests.post", lambda *args, **kwargs: (_ for _ in ()).throw(requests.Timeout()))
    result = precautionary_message("Urgent", True)
    assert result["source"] == "static safety fallback"
    assert "emergency services" in result["message"]