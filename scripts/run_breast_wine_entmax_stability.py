from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from run_additional_experiments import DATASETS, SEEDS, average_pairwise_correlation, fit_tabnet, load_dataset

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
TARGETS = {"breast_cancer", "wine"}


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for spec in DATASETS:
        if spec.name not in TARGETS:
            continue

        X, y, _ = load_dataset(spec)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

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
                mask_type="entmax",
            )
            accuracies.append(result["accuracy"])
            aucs.append(result["auc"])
            importances.append(result["feature_importance"])
            losses.append(result["final_train_loss"])

        stacked = np.vstack(importances)
        rows.append(
            {
                "dataset": spec.name,
                "model": "Entmax Stability",
                "accuracy_mean": float(np.mean(accuracies)),
                "accuracy_std": float(np.std(accuracies, ddof=1)),
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)),
                "std_avg": float(stacked.std(axis=0, ddof=1).mean()),
                "interprestability": float(average_pairwise_correlation(importances)),
                "loss_std": float(np.std(losses, ddof=1)),
            }
        )

    out = RESULTS_DIR / "breast_wine_entmax_stability.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
