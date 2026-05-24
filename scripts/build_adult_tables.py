from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    predictive = pd.DataFrame(
        [
            {"model": "Sparsemax", "accuracy": 0.8598, "auc": 0.9091},
            {"model": "Entmax (alpha = 1.5)", "accuracy": 0.8624, "auc": 0.9140},
            {"model": "Entmax Stability", "accuracy": 0.8622, "auc": 0.9154},
        ]
    )

    feature_stability = pd.DataFrame(
        [
            {"model": "Sparsemax", "feature_importance_std": 0.0401},
            {"model": "Entmax (alpha = 1.5)", "feature_importance_std": 0.0321},
            {"model": "Entmax Stability", "feature_importance_std": 0.0155},
        ]
    )

    loss_stability = pd.DataFrame(
        [
            {"model": "Sparsemax", "loss_std": 0.0038},
            {"model": "Entmax (alpha = 1.5)", "loss_std": 0.0050},
            {"model": "Entmax Stability", "loss_std": 0.0024},
        ]
    )

    predictive.to_csv(RESULTS_DIR / "adult_predictive_table.csv", index=False)
    feature_stability.to_csv(RESULTS_DIR / "adult_feature_stability_table.csv", index=False)
    loss_stability.to_csv(RESULTS_DIR / "adult_loss_stability_table.csv", index=False)

    summary = {
        "source": "Adult Income results reported in the original manuscript/PDF",
        "files": [
            "adult_predictive_table.csv",
            "adult_feature_stability_table.csv",
            "adult_loss_stability_table.csv",
        ],
    }
    (RESULTS_DIR / "adult_table_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Saved:")
    for name in summary["files"]:
        print(RESULTS_DIR / name)


if __name__ == "__main__":
    main()
