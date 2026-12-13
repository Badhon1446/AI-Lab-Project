"""Training and GroupKFold + Holdout evaluation script for timetable-based delay prediction.

Steps:
1. Load data/train_delay.csv and preprocess via `src.preprocess.preprocess_data`.
2. Split into Dev (< 2026-10-01) and untouched Holdout (2026-10-01..2026-11-30).
3. Run 5-fold GroupKFold (grouped by ISO year-week of service_date) on Dev for:
   - Baseline (Always 0)
   - Baseline (Train+Station Mean)
   - LinearRegression
   - RandomForest
   - XGBoost
4. Select the best ML model from GroupKFold CV RMSE, refit on Dev, and evaluate
   once on the untouched Holdout set.
5. Print train-wise, season-wise (Nov-Jan vs Feb-Oct), station-wise, residual,
   and BR 30-min late Precision/Recall metrics, and save artifacts + residual plot.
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
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, preprocess_data

HOLDOUT_START_DATE = "2026-10-01"
BR_LATE_THRESHOLD_MIN = 30.0


class AlwaysZeroBaseline:
    """Baseline predicting 0.0 minutes delay for every arrival."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "AlwaysZeroBaseline":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


class TrainStationMeanBaseline:
    """Baseline predicting historical mean delay per (train_name, direction, station)."""

    def __init__(self) -> None:
        self.key_means_: dict[tuple[str, str, str], float] = {}
        self.train_means_: dict[str, float] = {}
        self.global_mean_: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TrainStationMeanBaseline":
        self.global_mean_ = float(y.mean())
        work = pd.DataFrame(
            {
                "train_name": X["train_name"].astype(str),
                "direction": X["direction"].astype(str),
                "station": X["station"].astype(str),
                "y": y.to_numpy(dtype=float),
            }
        )
        self.train_means_ = {
            str(k): float(v) for k, v in work.groupby("train_name")["y"].mean().items()
        }
        self.key_means_ = {
            (str(k[0]), str(k[1]), str(k[2])): float(v)
            for k, v in work.groupby(["train_name", "direction", "station"])["y"].mean().items()
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds: list[float] = []
        for t, d, s in zip(
            X["train_name"].astype(str),
            X["direction"].astype(str),
            X["station"].astype(str),
        ):
            val = self.key_means_.get((t, d, s))
            if val is None:
                val = self.train_means_.get(t, self.global_mean_)
            preds.append(val)
        return np.asarray(preds, dtype=float)


def resolve_data_path(data_arg: str | None) -> Path:
    if data_arg:
        path = Path(data_arg)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        return path
    preferred = PROJECT_ROOT / "data" / "train_delay.csv"
    if not preferred.exists():
        raise FileNotFoundError(f"Default dataset not found at '{preferred}'. Run generate_data.py first.")
    return preferred


def build_models(random_state: int = 42) -> dict[str, object]:
    """Build LinearRegression, RandomForest, and XGBoost regressors."""
    cat_cols = list(CATEGORICAL_COLUMNS)

    lr_pre = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
        remainder="passthrough",
    )
    rf_pre = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
        remainder="passthrough",
    )

    return {
        "LinearRegression": Pipeline(steps=[("preprocessor", lr_pre), ("model", LinearRegression())]),
        "RandomForest": Pipeline(
            steps=[
                ("preprocessor", rf_pre),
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
            n_estimators=260,
            learning_rate=0.05,
            max_depth=5,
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


def evaluate_predictions(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics plus BR 30-minute late classification precision/recall."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)

    actual_late = yt >= BR_LATE_THRESHOLD_MIN
    pred_late = yp >= BR_LATE_THRESHOLD_MIN

    return {
        "MAE": float(mean_absolute_error(yt, yp)),
        "RMSE": float(root_mean_squared_error(yt, yp)),
        "R2": float(r2_score(yt, yp)),
        "Late30_Precision": float(precision_score(actual_late, pred_late, zero_division=0)),
        "Late30_Recall": float(recall_score(actual_late, pred_late, zero_division=0)),
        "Late30_F1": float(f1_score(actual_late, pred_late, zero_division=0)),
    }


def extract_feature_importances(model_name: str, model: object) -> pd.DataFrame:
    """Extract top 15 feature importance scores."""
    if isinstance(model, Pipeline):
        preprocessor = model.named_steps["preprocessor"]
        estimator = model.named_steps["model"]
        raw_names = preprocessor.get_feature_names_out()
        feature_names = [n.replace("cat__", "").replace("remainder__", "") for n in raw_names]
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

    return (
        pd.DataFrame({"feature": feature_names, "score": scores, "metric": metric_label})
        .sort_values("score", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )


def save_feature_importance_plot(model_name: str, model: object, output_path: Path) -> None:
    imp_df = extract_feature_importances(model_name, model)
    metric_label = str(imp_df["metric"].iloc[0])

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    sns.barplot(
        data=imp_df,
        x="score",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title(f"Top 15 Feature Importances ({model_name})")
    ax.set_xlabel(metric_label)
    ax.set_ylabel("Feature")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_residual_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Save predicted-vs-actual and residual distribution diagnostic plot."""
    residuals = y_true - y_pred
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.25, s=12, color="#2b5c8f")
    axes[0].axhline(0.0, color="#d95f02", linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Residuals vs Predicted ({model_name})")
    axes[0].set_xlabel("Predicted Delay (min)")
    axes[0].set_ylabel("Residual (Actual - Predicted, min)")

    sns.histplot(residuals, bins=45, kde=True, color="#1b9e77", ax=axes[1])
    axes[1].axvline(0.0, color="#d95f02", linestyle="--", linewidth=1.5)
    axes[1].set_title(f"Residual Distribution ({model_name})")
    axes[1].set_xlabel("Residual (min)")
    axes[1].set_ylabel("Count")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _group_breakdown(
    df_eval: pd.DataFrame,
    group_col: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for key, grp in df_eval.groupby(group_col, observed=False):
        yt = grp["y_true"].to_numpy(dtype=float)
        yp = grp["y_pred"].to_numpy(dtype=float)
        rows.append(
            {
                group_col: key,
                "Count": len(grp),
                "Mean_Actual": float(yt.mean()),
                "MAE": float(mean_absolute_error(yt, yp)),
                "RMSE": float(root_mean_squared_error(yt, yp)),
                "R2": float(r2_score(yt, yp)) if len(np.unique(yt)) > 1 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def train_and_evaluate(
    data_path: Path,
    models_dir: Path,
    reports_dir: Path,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run GroupKFold CV + Holdout evaluation and persist the best model artifacts."""
    raw_df = pd.read_csv(data_path)
    X, y, categories = preprocess_data(raw_df, is_training=True)
    assert y is not None

    # Align service_date and week group keys from deduplicated valid records
    svc_dt = pd.to_datetime(raw_df["service_date"]).dt.normalize()
    # preprocess_data drops duplicates on (train_name, direction, _service_dt, station)
    clean_meta = raw_df.copy()
    clean_meta["_service_dt"] = svc_dt
    clean_meta = clean_meta.drop_duplicates(
        subset=["train_name", "direction", "_service_dt", "station"], keep="first"
    ).reset_index(drop=True)

    if len(clean_meta) != len(X):
        raise RuntimeError(f"Row alignment mismatch: meta={len(clean_meta)} vs X={len(X)}")

    iso = clean_meta["_service_dt"].dt.isocalendar()
    week_groups = (iso.year.astype(int) * 100 + iso.week.astype(int)).to_numpy()
    holdout_cutoff = pd.Timestamp(HOLDOUT_START_DATE)
    is_holdout = (clean_meta["_service_dt"] >= holdout_cutoff).to_numpy()
    is_dev = ~is_holdout

    X_dev, y_dev = X.loc[is_dev].reset_index(drop=True), y.loc[is_dev].reset_index(drop=True)
    groups_dev = week_groups[is_dev]
    X_hold, y_hold = X.loc[is_holdout].reset_index(drop=True), y.loc[is_holdout].reset_index(drop=True)

    print(
        f"Dataset rows: {len(X)} | Dev (< {HOLDOUT_START_DATE}): {len(X_dev)} "
        f"({len(np.unique(groups_dev))} weeks) | Holdout (>= {HOLDOUT_START_DATE}): {len(X_hold)}"
    )

    gkf = GroupKFold(n_splits=5)
    ml_templates = build_models(random_state=random_state)
    all_candidates: dict[str, object] = {
        "Baseline (Always 0)": AlwaysZeroBaseline(),
        "Baseline (Train+Station Mean)": TrainStationMeanBaseline(),
        **ml_templates,
    }

    cv_rows: list[dict[str, object]] = []
    oof_preds: dict[str, np.ndarray] = {}

    for name, template in all_candidates.items():
        oof = np.zeros(len(X_dev), dtype=float)
        for tr_idx, va_idx in gkf.split(X_dev, y_dev, groups=groups_dev):
            est = (
                AlwaysZeroBaseline()
                if name == "Baseline (Always 0)"
                else (TrainStationMeanBaseline() if name == "Baseline (Train+Station Mean)" else clone(template))
            )
            est.fit(X_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
            oof[va_idx] = np.clip(est.predict(X_dev.iloc[va_idx]), 0.0, None)
        oof_preds[name] = oof
        metrics = evaluate_predictions(y_dev, oof)
        cv_rows.append({"Model": name, **metrics})

    cv_df = pd.DataFrame(cv_rows)
    print("\n=== 5-Fold GroupKFold CV (Grouped by ISO Week, Dev Set) ===")
    print(cv_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Select best ML model strictly from GroupKFold CV RMSE
    ml_cv = cv_df[cv_df["Model"].isin(ml_templates.keys())]
    best_model_name = str(ml_cv.sort_values(["RMSE", "MAE"], ascending=[True, True]).iloc[0]["Model"])

    # Fit all candidates on Dev and evaluate once on untouched Holdout
    holdout_rows: list[dict[str, object]] = []
    fitted_dev_models: dict[str, object] = {}
    hold_preds: dict[str, np.ndarray] = {}

    for name, template in all_candidates.items():
        est = (
            AlwaysZeroBaseline()
            if name == "Baseline (Always 0)"
            else (TrainStationMeanBaseline() if name == "Baseline (Train+Station Mean)" else clone(template))
        )
        est.fit(X_dev, y_dev)
        preds = np.clip(est.predict(X_hold), 0.0, None)
        fitted_dev_models[name] = est
        hold_preds[name] = preds
        holdout_rows.append({"Model": name, **evaluate_predictions(y_hold, preds)})

    holdout_df = pd.DataFrame(holdout_rows)
    print(f"\n=== Untouched Holdout Test ({HOLDOUT_START_DATE} to 2026-11-30) ===")
    print(holdout_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Detailed breakdowns for the selected best model
    best_model = fitted_dev_models[best_model_name]
    dev_eval = X_dev[["train_name", "direction", "station", "month"]].copy()
    dev_eval["y_true"] = y_dev.to_numpy(dtype=float)
    dev_eval["y_pred"] = oof_preds[best_model_name]
    dev_eval["season"] = np.where(dev_eval["month"].isin([11, 12, 1]), "Nov-Jan (Fog)", "Feb-Oct (Normal)")

    hold_eval = X_hold[["train_name", "direction", "station", "month"]].copy()
    hold_eval["y_true"] = y_hold.to_numpy(dtype=float)
    hold_eval["y_pred"] = hold_preds[best_model_name]
    hold_eval["season"] = np.where(hold_eval["month"] == 11, "Nov (Mild Fog)", "Oct (Normal)")

    print(f"\n=== {best_model_name} Breakdown by Train (GroupKFold OOF) ===")
    print(_group_breakdown(dev_eval, "train_name").to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\n=== {best_model_name} Breakdown by Season (GroupKFold OOF) ===")
    print(_group_breakdown(dev_eval, "season").to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\n=== {best_model_name} Breakdown by Station (Holdout) ===")
    print(
        _group_breakdown(hold_eval, "station")
        .sort_values("RMSE", ascending=False)
        .to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )

    residuals_hold = hold_eval["y_true"].to_numpy() - hold_eval["y_pred"].to_numpy()
    print(
        f"\n=== Residual Analysis on Holdout ({best_model_name}) ===\n"
        f"Mean Residual (Actual - Pred): {residuals_hold.mean():+.3f} min | "
        f"Std: {residuals_hold.std():.3f} min | "
        f"Median |Err|: {np.median(np.abs(residuals_hold)):.3f} min | "
        f"P95 |Err|: {np.quantile(np.abs(residuals_hold), 0.95):.3f} min"
    )

    imp_df = extract_feature_importances(best_model_name, best_model)
    print(f"\n=== Top 15 Feature Importances ({best_model_name}) ===")
    print(imp_df[["feature", "score"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Save model artifacts and diagnostic plots
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "delay_model.pkl"
    categories_path = models_dir / "categories.pkl"
    fi_plot_path = models_dir / "feature_importance.png"
    res_plot_path = reports_dir / "residual_analysis.png"

    joblib.dump(best_model, model_path)
    joblib.dump(categories, categories_path)
    save_feature_importance_plot(best_model_name, best_model, fi_plot_path)
    save_residual_plot(
        hold_eval["y_true"].to_numpy(),
        hold_eval["y_pred"].to_numpy(),
        best_model_name,
        res_plot_path,
    )

    print(f"\nBest model selected (by GroupKFold RMSE): {best_model_name}")
    print(f"Saved model: {model_path}")
    print(f"Saved categories: {categories_path}")
    print(f"Saved feature importance: {fi_plot_path}")
    print(f"Saved residual plot: {res_plot_path}")

    return cv_df, holdout_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate timetable-based delay models.")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--reports-dir", type=str, default="reports")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = resolve_data_path(args.data)
    models_dir = Path(args.models_dir)
    if not models_dir.is_absolute():
        models_dir = PROJECT_ROOT / models_dir
    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = PROJECT_ROOT / reports_dir
    train_and_evaluate(data_path=data_path, models_dir=models_dir, reports_dir=reports_dir)


if __name__ == "__main__":
    main()
