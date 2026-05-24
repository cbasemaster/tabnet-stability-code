from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from run_additional_experiments import DATASETS, fit_tabnet, load_dataset

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []

    for spec in DATASETS:
        X, y, _ = load_dataset(spec)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

        for model_name, mask_type in [("Sparsemax", "sparsemax"), ("Entmax (alpha = 1.5)", "entmax")]:
            result = fit_tabnet(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                seed=0,
                mask_type=mask_type,
            )
            rows.append(
                {
                    "dataset": spec.name,
                    "model": model_name,
                    "accuracy": result["accuracy"],
                    "auc": result["auc"],
                }
            )

    out = RESULTS_DIR / "additional_predictive_single_run.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
