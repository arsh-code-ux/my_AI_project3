from __future__ import annotations

import json

from backend.modeling import train_and_evaluate


if __name__ == "__main__":
    report = train_and_evaluate()
    print(json.dumps({
        "selected_model": report["selected_model"],
        "dataset": report["dataset"],
        "models": [
            {key: row[key] for key in ("model", "accuracy", "precision_macro", "recall_macro", "f1_macro")}
            for row in report["models"]
        ],
    }, indent=2))