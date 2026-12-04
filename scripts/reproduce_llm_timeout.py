from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.precautions import precautionary_message


def main() -> int:
    os.environ["OPENAI_API_KEY"] = "test-key-for-timeout-reproduction"
    simulated_error = requests.Timeout("simulated upstream request timeout")
    with patch("backend.precautions.requests.post", side_effect=simulated_error):
        result = precautionary_message("Urgent", True)

    passed = result["source"] == "static safety fallback" and "emergency services" in result["message"]
    print("DEBUG EVIDENCE: OPTIONAL LLM TIMEOUT")
    print("Reproduced error: requests.Timeout: simulated upstream request timeout")
    print("Expected: timeout is caught; emergency-safe static fallback is returned")
    print("Actual:")
    print(json.dumps(result, indent=2))
    print(f"Result: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())