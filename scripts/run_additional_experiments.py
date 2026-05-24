from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from entmax import entmax_bisect
from pytorch_tabnet import sparsemax, tab_network
from pytorch_tabnet.tab_model import TabNetClassifier
from scipy.stats import ttest_rel, wilcoxon
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures" / "generated"
SEEDS = [0, 1, 2, 3, 4]
TABNET_EPOCHS = 40
PATIENCE = 8
ALPHAS = [1.2, 1.5, 1.8]

torch.set_num_threads(1)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    loader: Callable


DATASETS = [
    DatasetSpec("breast_cancer", load_breast_cancer),
    DatasetSpec("digits", load_digits),
    DatasetSpec("wine", load_wine),
    DatasetSpec("iris", load_iris),
]


class AlphaEntmaxBisect(torch.nn.Module):
    def __init__(self, alpha: float, dim: int = -1):
        super().__init__()
        self.alpha = alpha
        self.dim = dim

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return entmax_bisect(inputs, alpha=self.alpha, dim=self.dim)


@contextmanager
def patched_entmax_alpha(alpha: float | None):
    if alpha is None:
        yield
        return

    original = tab_network.AttentiveTransformer

    class CustomAttentiveTransformer(torch.nn.Module):
        def __init__(
            self,
            input_dim,
            group_dim,
            group_matrix,
            virtual_batch_size=128,
            momentum=0.02,
            mask_type="sparsemax",
        ):
            super().__init__()
            self.fc = tab_network.Linear(input_dim, group_dim, bias=False)
            tab_network.initialize_non_glu(self.fc, input_dim, group_dim)
            self.bn = tab_network.GBN(
                group_dim,
                virtual_batch_size=virtual_batch_size,
                momentum=momentum,
            )
            if mask_type == "sparsemax":
                self.selector = sparsemax.Sparsemax(dim=-1)
            elif mask_type == "entmax":
                self.selector = AlphaEntmaxBisect(alpha=alpha, dim=-1)
            else:
                raise NotImplementedError("mask_type must be 'sparsemax' or 'entmax'")

        def forward(self, priors, processed_feat):
            x = self.fc(processed_feat)
            x = self.bn(x)
            x = torch.mul(x, priors)
            x = self.selector(x)
            return x

    tab_network.AttentiveTransformer = CustomAttentiveTransformer
    try:
        yield
    finally:
        tab_network.AttentiveTransformer = original


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)


def load_dataset(spec: DatasetSpec) -> tuple[np.ndarray, np.ndarray, list[str]]:
    bunch = spec.loader(as_frame=True)
    features = bunch.data.astype(np.float32).to_numpy()
    targets = np.asarray(bunch.target)
    feature_names = list(bunch.feature_names)
    return features, targets, feature_names


def compute_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    if proba.ndim == 1 or proba.shape[1] == 2:
        positive = proba if proba.ndim == 1 else proba[:, 1]
        return float(roc_auc_score(y_true, positive))
    return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))


def average_pairwise_correlation(vectors: list[np.ndarray]) -> float:
    corrs = []
    for left, right in combinations(vectors, 2):
        if np.std(left) < 1e-12 or np.std(right) < 1e-12:
            corrs.append(1.0 if np.allclose(left, right) else 0.0)
        else:
            corrs.append(float(np.corrcoef(left, right)[0, 1]))
    return float(np.mean(corrs))


def batch_settings(n_rows: int) -> tuple[int, int]:
    batch_size = min(256, max(32, n_rows))
    batch_size = min(batch_size, n_rows)
    if batch_size < 32:
        batch_size = n_rows
    virtual_batch = min(64, batch_size)
    if virtual_batch < 2:
        virtual_batch = batch_size
    return batch_size, virtual_batch


def fit_tabnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    mask_type: str,
    alpha: float | None = None,
) -> dict:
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

    context = patched_entmax_alpha(alpha) if mask_type == "entmax" else nullcontext()
    with context:
        model.fit(
            X_subtrain,
            y_subtrain,
            eval_set=[(X_valid, y_valid)],
            eval_name=["valid"],
            eval_metric=["accuracy"],
            max_epochs=TABNET_EPOCHS,
            patience=PATIENCE,
            batch_size=batch_size,
            virtual_batch_size=virtual_batch_size,
            num_workers=0,
            drop_last=False,
            pin_memory=False,
            compute_importance=True,
        )

    probabilities = model.predict_proba(X_test_scaled)
    predictions = model.predict(X_test_scaled)
    local_explain, _ = model.explain(X_test_scaled[:1], normalize=True)

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "auc": compute_auc(y_test, probabilities),
        "feature_importance": np.asarray(model.feature_importances_, dtype=float),
        "local_explanation": np.asarray(local_explain[0], dtype=float),
        "best_epoch": int(np.argmax(model.history["valid_accuracy"]) + 1),
        "final_valid_accuracy": float(model.history["valid_accuracy"][-1]),
        "final_train_loss": float(model.history.history["loss"][-1]),
    }


def summarize_tabnet_results(records: list[dict], importances: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_df = pd.DataFrame(records)
    rows = []
    test_rows = []
    for dataset_name in sorted(run_df["dataset"].unique()):
        for model_name in sorted(run_df["model"].unique()):
            subset = run_df[(run_df["dataset"] == dataset_name) & (run_df["model"] == model_name)]
            vectors = importances[(dataset_name, model_name)]
            stacked = np.vstack(vectors)
            rows.append(
                {
                    "dataset": dataset_name,
                    "model": model_name,
                    "accuracy_mean": subset["accuracy"].mean(),
                    "accuracy_std": subset["accuracy"].std(ddof=1),
                    "auc_mean": subset["auc"].mean(),
                    "auc_std": subset["auc"].std(ddof=1),
                    "std_avg": stacked.std(axis=0, ddof=1).mean(),
                    "interprestability": average_pairwise_correlation(vectors),
                    "loss_std": subset["final_train_loss"].std(ddof=1),
                    "best_epoch_mean": subset["best_epoch"].mean(),
                }
            )

        sparse_auc = run_df[(run_df["dataset"] == dataset_name) & (run_df["model"] == "Sparsemax")]["auc"].to_numpy()
        entmax_auc = run_df[(run_df["dataset"] == dataset_name) & (run_df["model"] == "Entmax-1.5")]["auc"].to_numpy()
        sparse_acc = run_df[(run_df["dataset"] == dataset_name) & (run_df["model"] == "Sparsemax")]["accuracy"].to_numpy()
        entmax_acc = run_df[(run_df["dataset"] == dataset_name) & (run_df["model"] == "Entmax-1.5")]["accuracy"].to_numpy()

        try:
            auc_p = float(wilcoxon(entmax_auc, sparse_auc).pvalue)
        except ValueError:
            auc_p = math.nan
        try:
            acc_p = float(wilcoxon(entmax_acc, sparse_acc).pvalue)
        except ValueError:
            acc_p = math.nan

        sparse_row = next(row for row in rows if row["dataset"] == dataset_name and row["model"] == "Sparsemax")
        entmax_row = next(row for row in rows if row["dataset"] == dataset_name and row["model"] == "Entmax-1.5")

        test_rows.append(
            {
                "dataset": dataset_name,
                "auc_paired_t": float(ttest_rel(entmax_auc, sparse_auc).pvalue),
                "auc_wilcoxon": auc_p,
                "accuracy_paired_t": float(ttest_rel(entmax_acc, sparse_acc).pvalue),
                "accuracy_wilcoxon": acc_p,
                "interprestability_gain": entmax_row["interprestability"] - sparse_row["interprestability"],
                "std_avg_reduction": sparse_row["std_avg"] - entmax_row["std_avg"],
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(test_rows)


def run_tabnet_main() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    records: list[dict] = []
    importances: dict[tuple[str, str], list[np.ndarray]] = {}
    local_explanations: dict[tuple[str, str], list[np.ndarray]] = {}
    feature_names_by_dataset: dict[str, list[str]] = {}

    for spec in DATASETS:
        X, y, feature_names = load_dataset(spec)
        feature_names_by_dataset[spec.name] = feature_names
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
        for model_name, mask_type in [("Sparsemax", "sparsemax"), ("Entmax-1.5", "entmax")]:
            importances[(spec.name, model_name)] = []
            local_explanations[(spec.name, model_name)] = []
            for seed in SEEDS:
                result = fit_tabnet(
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    seed=seed,
                    mask_type=mask_type,
                )
                importances[(spec.name, model_name)].append(result["feature_importance"])
                local_explanations[(spec.name, model_name)].append(result["local_explanation"])
                records.append(
                    {
                        "dataset": spec.name,
                        "model": model_name,
                        "seed": seed,
                        "accuracy": result["accuracy"],
                        "auc": result["auc"],
                        "best_epoch": result["best_epoch"],
                        "final_valid_accuracy": result["final_valid_accuracy"],
                        "final_train_loss": result["final_train_loss"],
                    }
                )

    summary_df, tests_df = summarize_tabnet_results(records, importances)
    return summary_df, tests_df, local_explanations, feature_names_by_dataset


def run_alpha_ablation() -> pd.DataFrame:
    records = []
    for spec in DATASETS:
        X, y, _ = load_dataset(spec)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
        for alpha in ALPHAS:
            importances = []
            accuracies = []
            aucs = []
            for seed in SEEDS:
                result = fit_tabnet(
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    seed=seed,
                    mask_type="entmax",
                    alpha=alpha,
                )
                importances.append(result["feature_importance"])
                accuracies.append(result["accuracy"])
                aucs.append(result["auc"])
            stacked = np.vstack(importances)
            records.append(
                {
                    "dataset": spec.name,
                    "alpha": alpha,
                    "accuracy_mean": np.mean(accuracies),
                    "accuracy_std": np.std(accuracies, ddof=1),
                    "auc_mean": np.mean(aucs),
                    "auc_std": np.std(aucs, ddof=1),
                    "std_avg": stacked.std(axis=0, ddof=1).mean(),
                    "interprestability": average_pairwise_correlation(importances),
                }
            )
    return pd.DataFrame(records)


def fit_baselines() -> pd.DataFrame:
    records = []
    for spec in DATASETS:
        X, y, _ = load_dataset(spec)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        for seed in SEEDS:
            models = {
                "RandomForest": RandomForestClassifier(
                    n_estimators=400,
                    random_state=seed,
                    n_jobs=1,
                ),
                "GradientBoosting": GradientBoostingClassifier(
                    learning_rate=0.05,
                    max_depth=6,
                    random_state=seed,
                ),
                "MLP": MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    learning_rate_init=1e-3,
                    max_iter=400,
                    random_state=seed,
                ),
            }
            for name, model in models.items():
                if name == "MLP":
                    model.fit(X_train_scaled, y_train)
                    probabilities = model.predict_proba(X_test_scaled)
                    predictions = model.predict(X_test_scaled)
                else:
                    model.fit(X_train, y_train)
                    probabilities = model.predict_proba(X_test)
                    predictions = model.predict(X_test)

                records.append(
                    {
                        "dataset": spec.name,
                        "model": name,
                        "seed": seed,
                        "accuracy": float(accuracy_score(y_test, predictions)),
                        "auc": compute_auc(y_test, probabilities),
                    }
                )
    run_df = pd.DataFrame(records)
    return (
        run_df.groupby(["dataset", "model"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            auc_mean=("auc", "mean"),
            auc_std=("auc", "std"),
        )
        .sort_values(["dataset", "auc_mean"], ascending=[True, False])
        .reset_index(drop=True)
    )


def plot_multidataset_stability(summary_df: pd.DataFrame) -> None:
    plot_df = summary_df.copy()
    datasets = plot_df["dataset"].unique().tolist()
    x = np.arange(len(datasets))
    width = 0.35

    sparse = plot_df[plot_df["model"] == "Sparsemax"].set_index("dataset").loc[datasets]
    entmax = plot_df[plot_df["model"] == "Entmax-1.5"].set_index("dataset").loc[datasets]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True)
    axes[0].bar(x - width / 2, sparse["interprestability"], width, label="Sparsemax", color="#4C78A8")
    axes[0].bar(x + width / 2, entmax["interprestability"], width, label="Entmax Stability", color="#F58518")
    axes[0].set_title("InterpreStability")
    axes[0].set_ylabel("Higher is better")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([d.replace("_", " ").title() for d in datasets], rotation=15)
    axes[0].legend(frameon=False)

    axes[1].bar(x - width / 2, sparse["std_avg"], width, label="Sparsemax", color="#4C78A8")
    axes[1].bar(x + width / 2, entmax["std_avg"], width, label="Entmax Stability", color="#F58518")
    axes[1].set_title("Mean Feature-Importance Std")
    axes[1].set_ylabel("Lower is better")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([d.replace("_", " ").title() for d in datasets], rotation=15)

    axes[2].bar(x - width / 2, sparse["loss_std"], width, label="Sparsemax", color="#4C78A8")
    axes[2].bar(x + width / 2, entmax["loss_std"], width, label="Entmax Stability", color="#F58518")
    axes[2].set_title("Training Loss Std")
    axes[2].set_ylabel("Lower is better")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([d.replace("_", " ").title() for d in datasets], rotation=15)

    fig.savefig(FIGURES_DIR / "multidataset_stability.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_alpha_ablation(alpha_df: pd.DataFrame) -> None:
    avg_df = (
        alpha_df.groupby("alpha", as_index=False)
        .agg(
            accuracy_mean=("accuracy_mean", "mean"),
            auc_mean=("auc_mean", "mean"),
            std_avg=("std_avg", "mean"),
            interprestability=("interprestability", "mean"),
        )
        .sort_values("alpha")
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), constrained_layout=True)

    axes[0].plot(avg_df["alpha"], avg_df["interprestability"], marker="o", color="#54A24B", label="InterpreStability")
    axes[0].plot(avg_df["alpha"], avg_df["auc_mean"], marker="s", color="#E45756", label="ROC-AUC")
    axes[0].plot(avg_df["alpha"], avg_df["accuracy_mean"], marker="D", color="#B279A2", label="Accuracy")
    axes[0].set_title("Higher is better")
    axes[0].set_xlabel(r"Entmax $\alpha$")
    axes[0].set_ylabel("Score")
    axes[0].set_xticks(avg_df["alpha"])
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].plot(avg_df["alpha"], avg_df["std_avg"], marker="^", color="#4C78A8", label="STDavg")
    axes[1].set_title("Lower is better")
    axes[1].set_xlabel(r"Entmax $\alpha$")
    axes[1].set_ylabel("Mean feature-importance std")
    axes[1].set_xticks(avg_df["alpha"])
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=9)

    fig.savefig(FIGURES_DIR / "alpha_ablation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_local_explanations(local_explanations: dict, feature_names: dict[str, list[str]]) -> None:
    dataset_name = "breast_cancer"
    sparse = np.vstack(local_explanations[(dataset_name, "Sparsemax")])
    entmax = np.vstack(local_explanations[(dataset_name, "Entmax-1.5")])
    combined = np.vstack([sparse, entmax])
    top_indices = np.argsort(combined.mean(axis=0))[::-1][:10]
    labels = [feature_names[dataset_name][idx] for idx in top_indices]

    entmax_std = entmax[:, top_indices].std(axis=0, ddof=1)[None, :]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 7.4),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.0, 1.0, 0.42]},
    )

    for ax, matrix, title in [
        (axes[0], sparse[:, top_indices], "Sparsemax: same held-out sample across seeds 0-4"),
        (axes[1], entmax[:, top_indices], r"Entmax ($\alpha=1.5$): same held-out sample across the same seeds"),
    ]:
        im_main = ax.imshow(matrix, cmap="viridis", aspect="auto")
        ax.set_yticks(np.arange(len(SEEDS)))
        ax.set_yticklabels([f"Seed {seed}" for seed in SEEDS])
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_title(title)

    im_std = axes[2].imshow(entmax_std, cmap="magma", aspect="auto")
    axes[2].set_yticks([0])
    axes[2].set_yticklabels(["Std"])
    axes[2].set_xticks(np.arange(len(labels)))
    axes[2].set_xticklabels(labels, rotation=35, ha="right")
    axes[2].set_title("Entmax Stability: per-feature standard deviation across the same seeds")

    fig.colorbar(im_main, ax=axes[:2], shrink=0.82, label="Normalized local importance")
    fig.colorbar(im_std, ax=axes[2], shrink=0.9, label="Across-seed std")
    fig.savefig(FIGURES_DIR / "local_explanation_consistency.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_outputs(
    summary_df: pd.DataFrame,
    tests_df: pd.DataFrame,
    alpha_df: pd.DataFrame,
    baseline_df: pd.DataFrame,
) -> None:
    summary_df.to_csv(RESULTS_DIR / "tabnet_multidataset_summary.csv", index=False)
    tests_df.to_csv(RESULTS_DIR / "paired_tests.csv", index=False)
    alpha_df.to_csv(RESULTS_DIR / "alpha_ablation.csv", index=False)
    baseline_df.to_csv(RESULTS_DIR / "baseline_performance.csv", index=False)

    overview = {
        "datasets": [spec.name for spec in DATASETS],
        "seeds": SEEDS,
        "alphas": ALPHAS,
        "tabnet_epochs": TABNET_EPOCHS,
        "patience": PATIENCE,
    }
    (RESULTS_DIR / "run_config.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    summary_df, tests_df, local_explanations, feature_names = run_tabnet_main()
    alpha_df = run_alpha_ablation()
    baseline_df = fit_baselines()

    plot_multidataset_stability(summary_df)
    plot_alpha_ablation(alpha_df)
    plot_local_explanations(local_explanations, feature_names)
    save_outputs(summary_df, tests_df, alpha_df, baseline_df)

    print("Saved:")
    for path in [
        RESULTS_DIR / "tabnet_multidataset_summary.csv",
        RESULTS_DIR / "paired_tests.csv",
        RESULTS_DIR / "alpha_ablation.csv",
        RESULTS_DIR / "baseline_performance.csv",
        FIGURES_DIR / "multidataset_stability.png",
        FIGURES_DIR / "alpha_ablation.png",
        FIGURES_DIR / "local_explanation_consistency.png",
    ]:
        print(path)


if __name__ == "__main__":
    main()
