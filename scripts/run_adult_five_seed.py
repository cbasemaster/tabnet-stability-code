from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from run_additional_experiments import SEEDS, average_pairwise_correlation, fit_tabnet

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def load_adult() -> tuple[np.ndarray, np.ndarray]:
    bunch = fetch_openml(name="adult", version=2, as_frame=True)
    X = bunch.data.copy()
    y_raw = bunch.target.astype(str)
    y = (y_raw.str.contains(">50K")).astype(int).to_numpy()

    # Keep the representation compact for CPU experiments by ordinal-encoding
    # categorical columns and keeping numeric columns in their original scale.
    encoded = pd.DataFrame(index=X.index)
    for column in X.columns:
        series = X[column]
        if pd.api.types.is_numeric_dtype(series):
            encoded[column] = pd.to_numeric(series, errors="coerce").fillna(series.median()).astype(np.float32)
        else:
            filled = series.astype(str).fillna("__missing__")
            encoded[column] = pd.Categorical(filled).codes.astype(np.float32)

    X = encoded.to_numpy(dtype=np.float32)
    return X, y


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    X, y = load_adult()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    rows = []
    for model_name, mask_type in [("Sparsemax", "sparsemax"), ("Entmax (alpha = 1.5)", "entmax")]:
        accuracies = []
        aucs = []
        importances = []
        losses = []

        for seed in SEEDS:
            result = fit_tabnet(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                seed=seed,
                mask_type=mask_type,
            )
            accuracies.append(result["accuracy"])
            aucs.append(result["auc"])
            importances.append(result["feature_importance"])
            losses.append(result["final_train_loss"])

        stacked = np.vstack(importances)
        rows.append(
            {
                "model": model_name,
                "accuracy_mean": float(np.mean(accuracies)),
                "accuracy_std": float(np.std(accuracies, ddof=1)),
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)),
                "feature_importance_std": float(stacked.std(axis=0, ddof=1).mean()),
                "interprestability": float(average_pairwise_correlation(importances)),
                "loss_std": float(np.std(losses, ddof=1)),
            }
        )

    out = RESULTS_DIR / "adult_five_seed_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
