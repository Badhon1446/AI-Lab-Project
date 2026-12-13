"""Inference module for timetable-based Dhaka-Rajshahi train arrival delay prediction."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    FOG_OVERRIDE_MAP,
    VALID_DIRECTIONS,
    VALID_TRAINS,
    build_stop_metadata,
    load_holidays_df,
    load_stations_df,
    load_timetable_df,
    load_weather_df,
    preprocess_data,
)

BR_LATE_THRESHOLD_MINUTES = 30.0


def _resolve_models_dir(models_dir: Path | str | None = None) -> Path:
    if models_dir is None:
        return PROJECT_ROOT / "models"
    path = Path(models_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_artifacts(models_dir: Path | str | None = None) -> tuple[object, dict[str, list[str]]]:
    """Load saved regression model and fitted category mapping."""
    resolved_dir = _resolve_models_dir(models_dir)
    model_path = resolved_dir / "delay_model.pkl"
    categories_path = resolved_dir / "categories.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at '{model_path}'. Run src/train.py first.")
    if not categories_path.exists():
        raise FileNotFoundError(f"Saved categories not found at '{categories_path}'. Run src/train.py first.")

    return joblib.load(model_path), joblib.load(categories_path)


def get_available_options(
    models_dir: Path | str | None = None,
) -> tuple[list[str], list[str], bool]:
    """Return available trains, directions, and model readiness flag."""
    resolved_dir = _resolve_models_dir(models_dir)
    model_path = resolved_dir / "delay_model.pkl"
    categories_path = resolved_dir / "categories.pkl"
    is_model_ready = model_path.exists() and categories_path.exists()

    if is_model_ready:
        categories = joblib.load(categories_path)
        trains = [t for t in VALID_TRAINS if t in categories.get("train_name", VALID_TRAINS)]
        if not trains:
            trains = list(VALID_TRAINS)
    else:
        trains = list(VALID_TRAINS)

    return trains, list(VALID_DIRECTIONS), is_model_ready


def get_stops_for_train_direction(
    train_name: str,
    direction: str,
    timetable_path: Path | str | None = None,
) -> tuple[list[str], str]:
    """Return ordered arrival stop names (excluding origin) and weekly off-day."""
    tt = load_timetable_df(timetable_path)
    sub = tt[(tt["train_name"] == train_name) & (tt["direction"] == direction)].sort_values("stop_order")
    if sub.empty:
        raise ValueError(f"No timetable found for train='{train_name}', direction='{direction}'.")
    off_day = str(sub.iloc[0]["off_day"])
    stops = sub.loc[sub["stop_order"] > 1, "station"].astype(str).tolist()
    return stops, off_day


def is_train_off_day(
    train_name: str,
    direction: str,
    service_date: str | dt.date,
    timetable_path: Path | str | None = None,
) -> tuple[bool, str]:
    """Return (is_off_day, off_day_name) for the given service_date."""
    tt = load_timetable_df(timetable_path)
    sub = tt[(tt["train_name"] == train_name) & (tt["direction"] == direction)]
    if sub.empty:
        raise ValueError(f"No timetable found for train='{train_name}', direction='{direction}'.")
    off_day = str(sub.iloc[0]["off_day"])
    svc_dt = pd.to_datetime(service_date)
    return svc_dt.day_name().lower() == off_day.lower(), off_day


def predict_arrival_delay(
    train_name: str,
    direction: str,
    service_date: str | dt.date,
    station: str,
    fog_override: str | None = None,
    models_dir: Path | str | None = None,
    stations_path: Path | str | None = None,
    timetable_path: Path | str | None = None,
    holidays_path: Path | str | None = None,
    weather_path: Path | str | None = None,
) -> dict[str, object]:
    """Predict arrival delay and estimated arrival time for a scheduled stop."""
    model, categories = load_artifacts(models_dir=models_dir)
    st_df = load_stations_df(stations_path)
    tt_df = load_timetable_df(timetable_path)
    hol_df = load_holidays_df(holidays_path)
    w_df = load_weather_df(weather_path)

    svc_dt = pd.to_datetime(service_date).normalize()
    input_df = pd.DataFrame(
        [
            {
                "train_name": train_name,
                "direction": direction,
                "service_date": svc_dt.strftime("%Y-%m-%d"),
                "station": station,
            }
        ]
    )

    X_pred, _, _ = preprocess_data(
        input_df,
        categories=categories,
        is_training=False,
        stations_df=st_df,
        timetable_df=tt_df,
        holidays_df=hol_df,
        weather_df=w_df,
        fog_override=fog_override,
    )

    raw_pred = float(model.predict(X_pred)[0])
    predicted_delay_min = round(max(0.0, raw_pred), 1)

    stop_meta = build_stop_metadata(st_df, tt_df)
    stop_row = stop_meta[
        (stop_meta["train_name"] == str(X_pred.iloc[0]["train_name"]))
        & (stop_meta["direction"] == str(X_pred.iloc[0]["direction"]))
        & (stop_meta["station"] == str(X_pred.iloc[0]["station"]))
    ].iloc[0]

    dep_h, dep_m = map(int, str(stop_row["origin_dep_str"]).split(":"))
    sched_arr_dt = svc_dt + pd.Timedelta(
        minutes=dep_h * 60 + dep_m + int(stop_row["scheduled_min_from_origin"])
    )
    est_arr_dt = sched_arr_dt + pd.Timedelta(minutes=predicted_delay_min)

    if fog_override is not None and fog_override.lower() in FOG_OVERRIDE_MAP:
        weather_source = "manual_override"
    elif not w_df.empty and (
        (w_df["hub"] == str(stop_row["weather_hub"]))
        & (w_df["time_dt"] == sched_arr_dt.floor("h"))
    ).any():
        weather_source = "historical_open_meteo"
    else:
        weather_source = "seasonal_climatology"

    return {
        "train_name": str(X_pred.iloc[0]["train_name"]),
        "direction": str(X_pred.iloc[0]["direction"]),
        "service_date": svc_dt.strftime("%Y-%m-%d"),
        "station": str(X_pred.iloc[0]["station"]),
        "stop_order": int(X_pred.iloc[0]["stop_order"]),
        "km_from_origin": float(X_pred.iloc[0]["km_from_origin"]),
        "cumulative_signals": int(X_pred.iloc[0]["cumulative_signals"]),
        "crossing_pressure": int(X_pred.iloc[0]["crossing_pressure"]),
        "km_in_recovery_zone_so_far": float(X_pred.iloc[0]["km_in_recovery_zone_so_far"]),
        "scheduled_arr_dt": sched_arr_dt.strftime("%Y-%m-%d %H:%M"),
        "scheduled_arr_time": sched_arr_dt.strftime("%H:%M"),
        "estimated_arr_dt": est_arr_dt.strftime("%Y-%m-%d %H:%M"),
        "estimated_arr_time": est_arr_dt.strftime("%H:%M"),
        "predicted_delay_min": predicted_delay_min,
        "is_br_late": predicted_delay_min >= BR_LATE_THRESHOLD_MINUTES,
        "weather_fog_proxy": round(float(X_pred.iloc[0]["weather_fog_proxy"]), 3),
        "weather_source": weather_source,
    }
