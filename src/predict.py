"""Inference module for Dhaka-Rajshahi route-based train delay prediction.

Loads the trained model, saved categories, and stations reference table,
computes route features, and returns route details with predicted delay.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import load_stations_df, preprocess_data, route_features

DEFAULT_TRAINS: list[str] = [
    "Banalata Express",
    "Dhumketu Express",
    "Madhumati Express",
    "Padma Express",
    "Silkcity Express",
]

DEFAULT_STATIONS: list[str] = [
    "Dhaka",
    "Dhaka Airport",
    "Joydebpur",
    "Tangail",
    "Bangabandhu Bridge East",
    "Shaheed M. Mansur Ali",
    "Jamtail",
    "Ullapara",
    "Boral Bridge",
    "Chatmohar",
    "Ishwardi Bypass",
    "Abdulpur",
    "Arani",
    "Sardah Road",
    "Rajshahi",
]


def _resolve_models_dir(models_dir: Path | str | None = None) -> Path:
    """Resolve the models directory path relative to the project root."""
    if models_dir is None:
        return PROJECT_ROOT / "models"
    path = Path(models_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_artifacts(
    models_dir: Path | str | None = None,
) -> tuple[object, dict[str, list[str]]]:
    """Load the saved regression model and fitted category mapping."""
    resolved_dir = _resolve_models_dir(models_dir)
    model_path = resolved_dir / "delay_model.pkl"
    categories_path = resolved_dir / "categories.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at '{model_path}'. Run src/train.py first."
        )
    if not categories_path.exists():
        raise FileNotFoundError(
            f"Saved categories not found at '{categories_path}'. Run src/train.py first."
        )

    model = joblib.load(model_path)
    categories = joblib.load(categories_path)
    return model, categories


def get_available_options(
    models_dir: Path | str | None = None,
    stations_path: Path | str | None = None,
) -> tuple[list[str], list[str], bool]:
    """Return train dropdown options, ordered station options, and model readiness."""
    resolved_dir = _resolve_models_dir(models_dir)
    model_path = resolved_dir / "delay_model.pkl"
    categories_path = resolved_dir / "categories.pkl"

    is_model_ready = model_path.exists() and categories_path.exists()
    if is_model_ready:
        categories = joblib.load(categories_path)
        trains = list(categories.get("train_name", DEFAULT_TRAINS))
    else:
        trains = list(DEFAULT_TRAINS)

    try:
        stations_df = load_stations_df(stations_path)
        stations = stations_df["station"].astype(str).tolist()
    except FileNotFoundError:
        stations = list(DEFAULT_STATIONS)

    return trains, stations, is_model_ready


def predict_delay(
    train_name: str,
    from_station: str,
    to_station: str,
    date_str: str | dt.date,
    time_str: str | dt.time,
    models_dir: Path | str | None = None,
    stations_path: Path | str | None = None,
) -> dict[str, object]:
    """Predict expected train delay and return route details plus predicted delay in minutes.

    Args:
        train_name: Name of the train (e.g. 'Banalata Express').
        from_station: Origin station name (e.g. 'Dhaka').
        to_station: Destination station name (e.g. 'Rajshahi').
        date_str: Journey date string (e.g. '2026-12-10') or datetime.date.
        time_str: Scheduled departure time string (e.g. '07:30') or datetime.time.
        models_dir: Optional directory containing saved model and categories.
        stations_path: Optional path to stations reference CSV.

    Returns:
        Dictionary containing `train_name`, `from_station`, `to_station`,
        `direction`, `distance_km`, `stations_crossed`, `signals_count`,
        and `predicted_delay_min`.
    """
    model, categories = load_artifacts(models_dir=models_dir)
    stations_df = load_stations_df(stations_path)
    route = route_features(
        from_station=from_station,
        to_station=to_station,
        stations_df=stations_df,
    )

    input_df = pd.DataFrame(
        [
            {
                "train_name": train_name,
                "from_station": from_station,
                "to_station": to_station,
                "date": date_str,
                "scheduled_time": time_str,
            }
        ]
    )

    X_pred, _, _ = preprocess_data(
        input_df,
        categories=categories,
        is_training=False,
        stations_df=stations_df,
    )

    prediction = float(model.predict(X_pred)[0])
    predicted_delay_min = round(max(0.0, prediction), 2)

    return {
        "train_name": train_name,
        "from_station": from_station,
        "to_station": to_station,
        "direction": route["direction"],
        "distance_km": route["distance_km"],
        "stations_crossed": route["stations_crossed"],
        "signals_count": route["signals_count"],
        "km_in_recovery_zone": route["km_in_recovery_zone"],
        "predicted_delay_min": predicted_delay_min,
    }
