from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pytorch_tabnet.tab_model import TabNetClassifier

from run_additional_experiments import SEEDS, batch_settings, patched_entmax_alpha

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "figures" / "generated"
ADULT_CACHE = ROOT / ".sklearn_data"


def load_adult() -> tuple[np.ndarray, np.ndarray]:
    bunch = fetch_openml(name="adult", version=2, as_frame=True, data_home=str(ADULT_CACHE))
    X = bunch.data.copy()
    y_raw = bunch.target.astype(str)
    y = (y_raw.str.contains(">50K")).astype(int).to_numpy()

    encoded = pd.DataFrame(index=X.index)
    for column in X.columns:
        series = X[column]
        if pd.api.types.is_numeric_dtype(series):
            encoded[column] = pd.to_numeric(series, errors="coerce").fillna(series.median()).astype(np.float32)
        else:
            filled = series.astype(str).fillna("__missing__")
            encoded[column] = pd.Categorical(filled).codes.astype(np.float32)

    return encoded.to_numpy(dtype=np.float32), y


def fit_model_masks(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    mask_type: str,
    alpha: float | None = None,
    n_samples: int = 50,
) -> dict[int, np.ndarray]:
    X_subtrain, X_valid, y_subtrain, y_valid = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=seed,
        stratify=y_train,
    )

    scaler = StandardScaler()
    X_subtrain = scaler.fit_transform(X_subtrain).astype(np.float32)
    X_valid = scaler.transform(X_valid).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    batch_size, virtual_batch_size = batch_settings(len(X_subtrain))

    model = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=1e-4,
        optimizer_params={"lr": 0.02},
        seed=seed,
        mask_type=mask_type,
        device_name="cpu",
        verbose=0,
    )

    context = patched_entmax_alpha(alpha) if mask_type == "entmax" else None
    if context is None:
        model.fit(
            X_subtrain,
            y_subtrain,
            eval_set=[(X_valid, y_valid)],
            eval_name=["valid"],
            eval_metric=["accuracy"],
            max_epochs=40,
            patience=8,
            batch_size=batch_size,
            virtual_batch_size=virtual_batch_size,
            num_workers=0,
            drop_last=False,
            pin_memory=False,
            compute_importance=True,
        )
    else:
        with context:
            model.fit(
                X_subtrain,
                y_subtrain,
                eval_set=[(X_valid, y_valid)],
                eval_name=["valid"],
                eval_metric=["accuracy"],
                max_epochs=40,
                patience=8,
                batch_size=batch_size,
                virtual_batch_size=virtual_batch_size,
                num_workers=0,
                drop_last=False,
                pin_memory=False,
                compute_importance=True,
            )

    _, masks = model.explain(X_test_scaled[:n_samples], normalize=True)
    return {step: np.asarray(mask, dtype=float) for step, mask in masks.items()}


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ADULT_CACHE.mkdir(parents=True, exist_ok=True)

    X, y = load_adult()
    X_train, X_test, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    sparse_masks = fit_model_masks(X_train, y_train, X_test, seed=0, mask_type="sparsemax")
    entmax_masks = fit_model_masks(X_train, y_train, X_test, seed=0, mask_type="entmax", alpha=1.5)

    entmax_seed_masks: list[dict[int, np.ndarray]] = []
    for seed in SEEDS:
        entmax_seed_masks.append(
            fit_model_masks(X_train, y_train, X_test, seed=seed, mask_type="entmax", alpha=1.5)
        )

    entmax_stability_masks = {
        step: np.mean([m[step] for m in entmax_seed_masks], axis=0) for step in [0, 1, 2]
    }

    fig, axes = plt.subplots(3, 3, figsize=(9.6, 8.6), constrained_layout=True)
    groups = [
        ("Sparsemax", sparse_masks),
        (r"Entmax ($\alpha = 1.5$)", entmax_masks),
        ("Entmax Stability", entmax_stability_masks),
    ]

    for row, (group_name, group_masks) in enumerate(groups):
        for col, step in enumerate([0, 1, 2]):
            ax = axes[row, col]
            im = ax.imshow(group_masks[step], cmap="viridis", aspect="auto", interpolation="nearest")
            ax.set_title(f"{group_name} Step {step}", fontsize=11, pad=6)
            ax.set_xticks([0, 5, 10, 13])
            ax.set_xticklabels(["0", "5", "10", "13"], fontsize=8)
            ax.set_yticks([0, 10, 20, 30, 40])
            ax.tick_params(axis="y", labelsize=8)

    cbar = fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label("Normalized mask value", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    out = FIGURES_DIR / "figure4_masks_adult.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
