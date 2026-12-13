"""Training and evaluation script for Dhaka-Rajshahi train delay prediction.

Steps:
1. Load raw CSV data and preprocess via `src.preprocess.preprocess_data`.
2. Split into 80/20 train and test sets.
3. Build a train-wise mean delay baseline and train LinearRegression,
   RandomForestRegressor, and XGBRegressor models.
4. Print MAE, RMSE, and R^2 comparison table.
5. Save the best ML model to `models/delay_model.pkl` and fitted category lists
   to `models/categories.pkl`.
6. Save the feature importance plot to `models/feature_importance.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, preprocess_data


class TrainMeanBaseline:
    """Baseline regressor predicting each train's historical mean delay."""

    def __init__(self) -> None:
        self.train_means_: dict[str, float] = {}
        self.global_mean_: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TrainMeanBaseline":
        self.global_mean_ = float(y.mean())
        grouped = y.groupby(X["train_name"].astype("string"), observed=False).mean()
        self.train_means_ = {
            str(train): float(val) for train, val in grouped.items() if pd.notna(val)
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = (
            X["train_name"]
            .astype("string")
            .map(self.train_means_)
            .fillna(self.global_mean_)
        )
        return preds.to_numpy(dtype=float)


def resolve_data_path(data_arg: str | None) -> Path:
    """Resolve input CSV path from --data or locate the CSV file inside data/."""
    if data_arg:
        path = Path(data_arg)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        return path

    data_dir = PROJECT_ROOT / "data"
    preferred = data_dir / "train_delay.csv"
    if preferred.exists():
        return preferred

    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV dataset found in '{data_dir}'. "
            "Place a CSV file in data/ or pass --data <path>."
        )
    return csv_files[0]


def build_models(random_state: int = 42) -> dict[str, object]:
    """Build LinearRegression, RandomForest, and XGBoost regressors."""
    cat_cols = list(CATEGORICAL_COLUMNS)

    # Encode category columns inside sklearn Pipelines so prediction accepts the
    # exact same DataFrame returned by preprocess_data() across all model types.
    lr_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        ],
        remainder="passthrough",
    )
    rf_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        ],
        remainder="passthrough",
    )

    models: dict[str, object] = {
        "LinearRegression": Pipeline(
            steps=[
                ("preprocessor", lr_preprocessor),
                ("model", LinearRegression()),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("preprocessor", rf_preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        max_depth=12,
                        min_samples_leaf=8,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": XGBRegressor(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=10,
            reg_lambda=5.0,
            subsample=0.85,
            colsample_bytree=0.85,
            enable_categorical=True,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        ),
    }
    return models


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 regression metrics."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def extract_feature_importances(
    model_name: str,
    model: object,
) -> pd.DataFrame:
    """Extract feature names and importance scores for plotting."""
    if isinstance(model, Pipeline):
        preprocessor = model.named_steps["preprocessor"]
        estimator = model.named_steps["model"]
        raw_names = preprocessor.get_feature_names_out()
        feature_names = [
            name.replace("cat__", "").replace("remainder__", "") for name in raw_names
        ]
        if hasattr(estimator, "feature_importances_"):
            scores = np.asarray(estimator.feature_importances_, dtype=float)
            metric_label = "Importance"
        else:
            scores = np.abs(np.asarray(estimator.coef_, dtype=float))
            metric_label = "|Coefficient|"
    else:
        feature_names = list(FEATURE_COLUMNS)
        scores = np.asarray(model.feature_importances_, dtype=float)
        metric_label = "Importance"

    imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "score": scores,
            "metric": metric_label,
        }
    )
    imp_df = imp_df.sort_values("score", ascending=False).head(15).reset_index(drop=True)
    imp_df["model_name"] = model_name
    return imp_df


def save_feature_importance_plot(
    model_name: str,
    model: object,
    output_path: Path,
) -> None:
    """Plot and save top feature importances for the selected best model."""
    imp_df = extract_feature_importances(model_name, model)
    metric_label = str(imp_df["metric"].iloc[0])

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(
        data=imp_df,
        x="score",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title(f"Top Feature Importances ({model_name})")
    ax.set_xlabel(metric_label)
    ax.set_ylabel("Feature")
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    data_path: Path,
    models_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run the full training, evaluation, and artifact saving workflow."""
    raw_df = pd.read_csv(data_path)
    X, y, categories = preprocess_data(raw_df, is_training=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    results: list[dict[str, float | str]] = []

    baseline = TrainMeanBaseline().fit(X_train, y_train)
    baseline_preds = baseline.predict(X_test)
    baseline_metrics = evaluate_predictions(y_test, baseline_preds)
    results.append({"Model": "Baseline (Train Mean)", **baseline_metrics})

    ml_models = build_models(random_state=random_state)
    trained_ml_models: dict[str, object] = {}

    for name, model in ml_models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate_predictions(y_test, preds)
        results.append({"Model": name, **metrics})
        trained_ml_models[name] = model

    results_df = pd.DataFrame(results)

    print("\n=== Model Evaluation Results (80/20 Split) ===")
    print(
        results_df.to_string(
            index=False,
            float_format=lambda val: f"{val:.4f}",
        )
    )

    ml_results = results_df[results_df["Model"].isin(trained_ml_models.keys())]
    best_row = ml_results.sort_values(by=["RMSE", "MAE"], ascending=[True, True]).iloc[0]
    best_model_name = str(best_row["Model"])
    best_model = trained_ml_models[best_model_name]

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "delay_model.pkl"
    categories_path = models_dir / "categories.pkl"
    plot_path = models_dir / "feature_importance.png"

    joblib.dump(best_model, model_path)
    joblib.dump(categories, categories_path)
    save_feature_importance_plot(best_model_name, best_model, plot_path)

    imp_df = extract_feature_importances(best_model_name, best_model).head(10)
    print(f"\n=== Top 10 Features ({best_model_name}) ===")
    print(imp_df[["feature", "score"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\nBest model selected: {best_model_name} (RMSE={best_row['RMSE']:.4f}, R2={best_row['R2']:.4f})")
    print(f"Saved best model to: {model_path}")
    print(f"Saved categories to: {categories_path}")
    print(f"Saved feature importance plot to: {plot_path}")

    return results_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Dhaka-Rajshahi train delay prediction models."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to raw CSV dataset (defaults to data/train_delay.csv or first CSV in data/).",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory to save delay_model.pkl, categories.pkl, and feature_importance.png.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = resolve_data_path(args.data)
    models_dir = Path(args.models_dir)
    if not models_dir.is_absolute():
        models_dir = PROJECT_ROOT / models_dir
    train_and_evaluate(data_path=data_path, models_dir=models_dir)


if __name__ == "__main__":
    main()
