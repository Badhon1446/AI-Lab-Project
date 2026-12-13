"""Shared data loading, timetable/weather feature engineering, and validation pipeline.

Provides deterministic feature computation for (train_name, direction, service_date, station)
so training, evaluation, and inference share identical columns, ordering, and dtypes.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATIONS_PATH = PROJECT_ROOT / "data" / "stations.csv"
DEFAULT_TIMETABLE_PATH = PROJECT_ROOT / "data" / "timetable.csv"
DEFAULT_HOLIDAYS_PATH = PROJECT_ROOT / "data" / "holidays.csv"
DEFAULT_WEATHER_PATH = PROJECT_ROOT / "data" / "weather_hourly.csv"

VALID_TRAINS: tuple[str, ...] = (
    "Banalata Express",
    "Silkcity Express",
    "Dhumketu Express",
    "Padma Express",
)
DIRECTION_FORWARD = "Dhaka-Rajshahi"
DIRECTION_REVERSE = "Rajshahi-Dhaka"
VALID_DIRECTIONS: tuple[str, ...] = (DIRECTION_FORWARD, DIRECTION_REVERSE)

CATEGORICAL_COLUMNS: tuple[str, ...] = ("train_name", "direction", "station")

FEATURE_COLUMNS: tuple[str, ...] = (
    "train_name",
    "direction",
    "station",
    "stop_order",
    "km_from_origin",
    "scheduled_min_from_origin",
    "scheduled_halt_min",
    "cumulative_signals",
    "scheduled_arr_hour",
    "is_night",
    "month",
    "day_of_week",
    "is_high_demand_day",
    "is_holiday",
    "days_to_nearest_eid",
    "is_fog_region",
    "km_in_recovery_zone_so_far",
    "crossing_pressure",
    "weather_fog_proxy",
    "weather_temp_c",
    "weather_humidity",
    "weather_wind_kmh",
    "weather_precip_mm",
)

# High passenger pressure days in Bangladesh intercity corridor: Thu(3), Fri(4), Sat(5).
HIGH_DEMAND_DAYS: tuple[int, ...] = (3, 4, 5)

# Fog hours (night and early morning: 21:00-08:59).
FOG_NIGHT_START_HOUR = 21
FOG_MORNING_END_HOUR = 9

MIN_VALID_DELAY_MINUTES = 0.0
MAX_VALID_DELAY_MINUTES = 600.0

FOG_OVERRIDE_MAP: dict[str, float] = {
    "none": 0.0,
    "light": 0.35,
    "dense": 0.85,
}

_WEEKDAY_TO_INT: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_INVALID_TEXT_TOKENS = {"", "nan", "none", "null", "na", "n/a", "unknown", "-"}


def _resolve_path(path: Path | str | None, default_path: Path) -> Path:
    resolved = Path(path) if path is not None else default_path
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.exists():
        raise FileNotFoundError(f"Required data file not found: '{resolved}'")
    return resolved


def load_stations_df(stations_path: Path | str | None = None) -> pd.DataFrame:
    """Load the ordered Dhaka-Rajshahi stations reference CSV."""
    path = _resolve_path(stations_path, DEFAULT_STATIONS_PATH)
    df = pd.read_csv(path)
    required = {
        "station",
        "order",
        "km_from_dhaka",
        "km_quality",
        "signals_to_next",
        "is_single_line_section",
        "is_recovery_zone",
        "is_fog_region",
        "lat",
        "lon",
        "weather_hub",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"stations.csv is missing required columns: {sorted(missing)}")

    out = df.copy()
    out["station"] = out["station"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    out["weather_hub"] = out["weather_hub"].astype(str).str.strip()
    out = out.sort_values("order").reset_index(drop=True)
    return out


def load_timetable_df(timetable_path: Path | str | None = None) -> pd.DataFrame:
    """Load the verified TrainJatri timetable CSV."""
    path = _resolve_path(timetable_path, DEFAULT_TIMETABLE_PATH)
    df = pd.read_csv(path, dtype={"train_no": str})
    required = {
        "train_name",
        "train_no",
        "direction",
        "stop_order",
        "station",
        "scheduled_arr",
        "scheduled_dep",
        "scheduled_halt_min",
        "min_from_origin",
        "off_day",
        "source_url",
        "retrieved_on",
        "source_quality",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"timetable.csv is missing required columns: {sorted(missing)}")

    out = df.copy()
    for col in ("train_name", "direction", "station", "off_day"):
        out[col] = out[col].astype(str).str.strip()
    out["scheduled_arr"] = out["scheduled_arr"].fillna("").astype(str).str.strip()
    out["scheduled_dep"] = out["scheduled_dep"].fillna("").astype(str).str.strip()
    out = out.sort_values(["train_name", "direction", "stop_order"]).reset_index(drop=True)
    return out


def load_holidays_df(holidays_path: Path | str | None = None) -> pd.DataFrame:
    """Load the 2025-2026 Bangladesh public & Eid holidays CSV."""
    path = _resolve_path(holidays_path, DEFAULT_HOLIDAYS_PATH)
    df = pd.read_csv(path)
    required = {"date", "holiday_name", "holiday_type", "is_eid_day"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"holidays.csv is missing required columns: {sorted(missing)}")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["is_eid_day"] = pd.to_numeric(out["is_eid_day"], errors="coerce").fillna(0).astype(int)
    return out


def load_weather_df(weather_path: Path | str | None = None) -> pd.DataFrame:
    """Load cached Open-Meteo hourly weather CSV (or empty fallback if unavailable)."""
    path = Path(weather_path) if weather_path is not None else DEFAULT_WEATHER_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["hub"] = df["hub"].astype(str).str.strip()
    df["time_dt"] = pd.to_datetime(df["time"])
    df["month"] = df["time_dt"].dt.month
    df["hour"] = df["time_dt"].dt.hour
    return df


def _hhmm_to_minutes(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return h * 60 + m


def build_stop_metadata(
    stations_df: pd.DataFrame,
    timetable_df: pd.DataFrame,
) -> pd.DataFrame:
    """Precompute static route, signal, recovery-zone, and schedule attributes per stop."""
    st_lookup = {
        str(r["station"]): r.to_dict() for _, r in stations_df.iterrows()
    }
    rec_rows = stations_df[stations_df["is_recovery_zone"] == 1]
    rec_min_km = float(rec_rows["km_from_dhaka"].min())
    rec_max_km = float(rec_rows["km_from_dhaka"].max())

    records: list[dict[str, object]] = []
    for (train_name, direction), grp in timetable_df.groupby(["train_name", "direction"], sort=False):
        grp_sorted = grp.sort_values("stop_order").reset_index(drop=True)
        origin_station = str(grp_sorted.iloc[0]["station"])
        origin_dep_str = str(grp_sorted.iloc[0]["scheduled_dep"])
        origin_km = float(st_lookup[origin_station]["km_from_dhaka"])
        origin_order = int(st_lookup[origin_station]["order"])
        off_day = str(grp_sorted.iloc[0]["off_day"])
        off_day_num = _WEEKDAY_TO_INT[off_day.lower()]

        for idx, row in grp_sorted.iterrows():
            station = str(row["station"])
            stop_order = int(row["stop_order"])
            if stop_order == 1:
                continue

            st_info = st_lookup[station]
            st_km = float(st_info["km_from_dhaka"])
            st_order = int(st_info["order"])

            low_order = min(origin_order, st_order)
            high_order = max(origin_order, st_order)
            seg_mask = (stations_df["order"] >= low_order) & (stations_df["order"] < high_order)
            cumulative_signals = int(stations_df.loc[seg_mask, "signals_to_next"].sum())

            low_km = min(origin_km, st_km)
            high_km = max(origin_km, st_km)
            km_in_rec = round(max(0.0, min(high_km, rec_max_km) - max(low_km, rec_min_km)), 2)

            prev_station = str(grp_sorted.iloc[idx - 1]["station"])
            prev_order = int(st_lookup[prev_station]["order"])
            step_low = min(prev_order, st_order)
            step_high = max(prev_order, st_order)
            step_mask = (stations_df["order"] >= step_low) & (stations_df["order"] < step_high)
            incoming_single_line = int((stations_df.loc[step_mask, "is_single_line_section"] == 1).any())

            records.append(
                {
                    "train_name": train_name,
                    "direction": direction,
                    "station": station,
                    "stop_order": stop_order,
                    "station_order": st_order,
                    "origin_dep_str": origin_dep_str,
                    "scheduled_arr": str(row["scheduled_arr"]),
                    "scheduled_halt_min": int(row["scheduled_halt_min"]),
                    "scheduled_min_from_origin": int(row["min_from_origin"]),
                    "km_from_origin": round(abs(st_km - origin_km), 2),
                    "cumulative_signals": cumulative_signals,
                    "is_fog_region": int(st_info["is_fog_region"]),
                    "km_in_recovery_zone_so_far": km_in_rec,
                    "weather_hub": str(st_info["weather_hub"]),
                    "off_day": off_day,
                    "off_day_num": off_day_num,
                    "incoming_single_line": incoming_single_line,
                }
            )

    return pd.DataFrame(records)


def build_crossing_pressure_lookup(
    stations_df: pd.DataFrame,
    timetable_df: pd.DataFrame,
) -> dict[tuple[str, str, str, int], int]:
    """Compute crossing_pressure[(train, direction, station, service_weekday)] from timetable.

    For each single-line arrival stop, counts how many scheduled opposite-direction
    intercity runs pass that station within +/-60 minutes on that calendar date.
    """
    km_map = {str(r["station"]): float(r["km_from_dhaka"]) for _, r in stations_df.iterrows()}
    all_km = stations_df.set_index("station")["km_from_dhaka"].to_dict()

    # Interpolate each run's passing minute-of-week offset relative to its service_date 00:00
    run_schedules: list[dict[str, object]] = []
    for (train_name, direction), grp in timetable_df.groupby(["train_name", "direction"], sort=False):
        g = grp.sort_values("stop_order").reset_index(drop=True)
        origin_dep_min = _hhmm_to_minutes(str(g.iloc[0]["scheduled_dep"]))
        off_day_num = _WEEKDAY_TO_INT[str(g.iloc[0]["off_day"]).lower()]

        stop_kms: list[float] = []
        stop_times: list[float] = []
        for _, r in g.iterrows():
            st = str(r["station"])
            m_off = float(r["min_from_origin"])
            halt = float(r["scheduled_halt_min"])
            stop_kms.append(km_map[st])
            # Midpoint of stop (departure for origin, arr+halt/2 for intermediates, arr for end)
            stop_times.append(origin_dep_min + m_off + (0.0 if int(r["stop_order"]) == 1 else halt / 2.0))

        # Linear interpolation by km_from_dhaka (monotone increasing or decreasing)
        order_idx = np.argsort(stop_kms)
        sorted_kms = np.asarray(stop_kms)[order_idx]
        sorted_times = np.asarray(stop_times)[order_idx]
        pass_time_by_station = {
            st: float(np.interp(km_val, sorted_kms, sorted_times))
            for st, km_val in all_km.items()
        }
        run_schedules.append(
            {
                "train_name": train_name,
                "direction": direction,
                "off_day_num": off_day_num,
                "origin_dep_min": origin_dep_min,
                "pass_time_by_station": pass_time_by_station,
            }
        )

    stop_meta = build_stop_metadata(stations_df, timetable_df)
    lookup: dict[tuple[str, str, str, int], int] = {}

    for _, row in stop_meta.iterrows():
        t_name = str(row["train_name"])
        direction = str(row["direction"])
        station = str(row["station"])
        single_line = int(row["incoming_single_line"])
        origin_dep_min = _hhmm_to_minutes(str(row["origin_dep_str"]))
        arr_abs_min = float(origin_dep_min + int(row["scheduled_min_from_origin"]))

        for weekday in range(7):
            if single_line == 0:
                lookup[(t_name, direction, station, weekday)] = 0
                continue

            count = 0
            for opp in run_schedules:
                if opp["direction"] == direction:
                    continue
                opp_off = int(opp["off_day_num"])
                opp_pass_rel = float(opp["pass_time_by_station"][station])
                # Check opposite runs originating on day -1, 0, +1 relative to service_date
                matched_opp = False
                for day_shift in (-1, 0, 1):
                    opp_weekday = (weekday + day_shift) % 7
                    if opp_weekday == opp_off:
                        continue
                    opp_abs_min = opp_pass_rel + day_shift * 1440.0
                    if abs(opp_abs_min - arr_abs_min) <= 60.0:
                        matched_opp = True
                        break
                if matched_opp:
                    count += 1

            lookup[(t_name, direction, station, weekday)] = count

    return lookup


def _normalize_text(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    text = " ".join(str(val).strip().split())
    return "" if text.lower() in _INVALID_TEXT_TOKENS else text


def _build_weather_tables(
    weather_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare exact hourly weather lookup and seasonal climatology fallbacks."""
    weather_cols = [
        "weather_fog_proxy",
        "weather_temp_c",
        "weather_humidity",
        "weather_wind_kmh",
        "weather_precip_mm",
    ]
    if weather_df.empty:
        empty = pd.DataFrame(columns=["weather_hub", "weather_hour_dt", *weather_cols])
        return empty, pd.DataFrame(), pd.DataFrame()

    w = weather_df.rename(
        columns={
            "hub": "weather_hub",
            "time_dt": "weather_hour_dt",
            "fog_proxy": "weather_fog_proxy",
            "temperature_2m": "weather_temp_c",
            "relative_humidity_2m": "weather_humidity",
            "wind_speed_10m": "weather_wind_kmh",
            "precipitation": "weather_precip_mm",
        }
    )
    exact = w[["weather_hub", "weather_hour_dt", *weather_cols]].drop_duplicates(
        subset=["weather_hub", "weather_hour_dt"]
    )
    clim_hub_mh = (
        w.groupby(["weather_hub", "month", "hour"], as_index=False)[weather_cols]
        .mean()
    )
    clim_mh = w.groupby(["month", "hour"], as_index=False)[weather_cols].mean()
    return exact, clim_hub_mh, clim_mh


def preprocess_data(
    df: pd.DataFrame,
    categories: dict[str, list[str]] | None = None,
    is_training: bool = True,
    stations_df: pd.DataFrame | None = None,
    timetable_df: pd.DataFrame | None = None,
    holidays_df: pd.DataFrame | None = None,
    weather_df: pd.DataFrame | None = None,
    target_col: str = "arrival_delay_min",
    fog_override: str | None = None,
) -> tuple[pd.DataFrame, pd.Series | None, dict[str, list[str]]]:
    """Preprocess train arrival records identically for training and prediction.

    Args:
        df: Input DataFrame containing `train_name`, `direction`, `service_date`
            (or `date`), and `station`, plus `target_col` when `is_training=True`.
        categories: Saved category mapping for categorical columns when `is_training=False`.
        is_training: When True, filters invalid/off-day rows and returns `y`.
            When False, validates strictly and returns `y=None`.
        stations_df: Optional preloaded stations DataFrame.
        timetable_df: Optional preloaded timetable DataFrame.
        holidays_df: Optional preloaded holidays DataFrame.
        weather_df: Optional preloaded hourly weather DataFrame.
        target_col: Name of target column (`arrival_delay_min`).
        fog_override: Optional UI fog level for future dates: `'none'`, `'light'`,
            `'dense'`, or `None` / `'auto'`.

    Returns:
        `(X, y, fitted_categories)` with exact columns `FEATURE_COLUMNS`.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    st_df = stations_df if stations_df is not None else load_stations_df()
    tt_df = timetable_df if timetable_df is not None else load_timetable_df()
    hol_df = holidays_df if holidays_df is not None else load_holidays_df()
    w_df = weather_df if weather_df is not None else load_weather_df()

    work = df.copy()
    if "service_date" not in work.columns and "date" in work.columns:
        work["service_date"] = work["date"]

    required_input = {"train_name", "direction", "service_date", "station"}
    missing = required_input - set(work.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    for col in ("train_name", "direction", "station"):
        work[col] = work[col].map(_normalize_text)

    work["_service_dt"] = pd.to_datetime(work["service_date"], format="mixed", errors="coerce").dt.normalize()

    stop_meta = build_stop_metadata(st_df, tt_df)
    pressure_lookup = build_crossing_pressure_lookup(st_df, tt_df)

    # Canonical station/train casing lookup from timetable
    valid_keys = {
        (str(r["train_name"]).lower(), str(r["direction"]).lower(), str(r["station"]).lower()): (
            str(r["train_name"]),
            str(r["direction"]),
            str(r["station"]),
        )
        for _, r in stop_meta.iterrows()
    }

    canon_trains: list[str] = []
    canon_dirs: list[str] = []
    canon_stations: list[str] = []
    key_valid: list[bool] = []
    for _, r in work.iterrows():
        k = (str(r["train_name"]).lower(), str(r["direction"]).lower(), str(r["station"]).lower())
        if k in valid_keys:
            ct, cd, cs = valid_keys[k]
            canon_trains.append(ct)
            canon_dirs.append(cd)
            canon_stations.append(cs)
            key_valid.append(True)
        else:
            canon_trains.append(str(r["train_name"]))
            canon_dirs.append(str(r["direction"]))
            canon_stations.append(str(r["station"]))
            key_valid.append(False)

    work["train_name"] = canon_trains
    work["direction"] = canon_dirs
    work["station"] = canon_stations
    work["_key_valid"] = key_valid

    merged = work.merge(
        stop_meta,
        on=["train_name", "direction", "station"],
        how="left",
        suffixes=("_raw", ""),
    )
    # Restore index alignment
    merged.index = work.index

    day_of_week = merged["_service_dt"].dt.day_of_week
    is_not_off_day = merged["_service_dt"].notna() & merged["off_day_num"].notna() & (
        day_of_week != merged["off_day_num"]
    )
    valid_mask = (
        merged["_key_valid"]
        & merged["train_name"].isin(VALID_TRAINS)
        & merged["direction"].isin(VALID_DIRECTIONS)
        & is_not_off_day
    )

    if is_training:
        if target_col not in merged.columns:
            raise ValueError(f"Missing target column '{target_col}' during training.")
        merged[target_col] = pd.to_numeric(merged[target_col], errors="coerce")
        valid_mask = valid_mask & merged[target_col].between(
            MIN_VALID_DELAY_MINUTES, MAX_VALID_DELAY_MINUTES
        )
        merged = merged.loc[valid_mask].copy()
        merged = merged.drop_duplicates(
            subset=["train_name", "direction", "_service_dt", "station"],
            keep="first",
        )
    else:
        if not valid_mask.all():
            bad = merged.index[~valid_mask].tolist()
            raise ValueError(
                f"Invalid train/direction/station or scheduled off-day at row(s): {bad}"
            )

    if merged.empty:
        raise ValueError("No valid rows remain after cleaning and timetable validation.")

    # Real clock arrival datetime at the station (handles midnight wrap for Padma/Dhumketu)
    dep_parts = merged["origin_dep_str"].str.split(":", expand=True).astype(int)
    origin_offset_min = dep_parts[0] * 60 + dep_parts[1]
    sched_arr_dt = (
        merged["_service_dt"]
        + pd.to_timedelta(origin_offset_min + merged["scheduled_min_from_origin"], unit="m")
    )
    merged["scheduled_arr_hour"] = sched_arr_dt.dt.hour.astype("int64")
    merged["is_night"] = (
        (merged["scheduled_arr_hour"] >= FOG_NIGHT_START_HOUR)
        | (merged["scheduled_arr_hour"] < FOG_MORNING_END_HOUR)
    ).astype("int64")
    merged["month"] = sched_arr_dt.dt.month.astype("int64")
    merged["day_of_week"] = merged["_service_dt"].dt.day_of_week.astype("int64")
    merged["is_high_demand_day"] = merged["day_of_week"].isin(HIGH_DEMAND_DAYS).astype("int64")

    holiday_dates = set(hol_df["date"].dt.normalize().tolist())
    eid_dates = hol_df.loc[hol_df["is_eid_day"] == 1, "date"].dt.normalize().to_numpy()
    merged["is_holiday"] = merged["_service_dt"].isin(holiday_dates).astype("int64")

    if len(eid_dates) > 0:
        svc_np = merged["_service_dt"].to_numpy()[:, None]
        diff_days = np.abs((svc_np - eid_dates[None, :]).astype("timedelta64[D]").astype(int))
        merged["days_to_nearest_eid"] = diff_days.min(axis=1).astype("int64")
    else:
        merged["days_to_nearest_eid"] = 365

    merged["crossing_pressure"] = [
        pressure_lookup[(str(r["train_name"]), str(r["direction"]), str(r["station"]), int(r["day_of_week"]))]
        for _, r in merged.iterrows()
    ]
    merged["crossing_pressure"] = merged["crossing_pressure"].astype("int64")

    # Weather attachment: exact cached Open-Meteo hour first, else seasonal (hub, month, hour) climatology
    merged["weather_hour_dt"] = sched_arr_dt.dt.floor("h")
    exact_w, clim_hub_mh, clim_mh = _build_weather_tables(w_df)
    weather_cols = [
        "weather_fog_proxy",
        "weather_temp_c",
        "weather_humidity",
        "weather_wind_kmh",
        "weather_precip_mm",
    ]

    if not exact_w.empty:
        merged = merged.merge(exact_w, on=["weather_hub", "weather_hour_dt"], how="left")
        missing_w = merged["weather_fog_proxy"].isna()
        if missing_w.any():
            clim_fill = merged.loc[missing_w, ["weather_hub", "month"]].copy()
            clim_fill["hour"] = merged.loc[missing_w, "scheduled_arr_hour"].to_numpy()
            clim_fill = clim_fill.merge(clim_hub_mh, on=["weather_hub", "month", "hour"], how="left")
            for col in weather_cols:
                vals = merged.loc[missing_w, col].to_numpy(dtype=float)
                fill_vals = clim_fill[col].to_numpy(dtype=float)
                merged.loc[missing_w, col] = np.where(np.isnan(vals), fill_vals, vals)

        still_missing = merged["weather_fog_proxy"].isna()
        if still_missing.any():
            clim2 = pd.DataFrame(
                {
                    "month": merged.loc[still_missing, "month"].to_numpy(),
                    "hour": merged.loc[still_missing, "scheduled_arr_hour"].to_numpy(),
                }
            ).merge(clim_mh, on=["month", "hour"], how="left")
            for col in weather_cols:
                merged.loc[still_missing, col] = clim2[col].to_numpy(dtype=float)
    else:
        # Fallback if weather_hourly.csv is missing
        fog_month_default = merged["month"].map({11: 0.08, 12: 0.25, 1: 0.25, 2: 0.10}).fillna(0.0)
        night_mult = np.where(merged["is_night"] == 1, 1.0, 0.05)
        merged["weather_fog_proxy"] = fog_month_default * night_mult
        merged["weather_temp_c"] = 25.0
        merged["weather_humidity"] = 75.0
        merged["weather_wind_kmh"] = 6.0
        merged["weather_precip_mm"] = 0.0

    if fog_override is not None and fog_override.lower() in FOG_OVERRIDE_MAP:
        merged["weather_fog_proxy"] = FOG_OVERRIDE_MAP[fog_override.lower()]

    # Enforce numeric dtypes
    for int_col in (
        "stop_order",
        "scheduled_min_from_origin",
        "scheduled_halt_min",
        "cumulative_signals",
        "scheduled_arr_hour",
        "is_night",
        "month",
        "day_of_week",
        "is_high_demand_day",
        "is_holiday",
        "days_to_nearest_eid",
        "is_fog_region",
        "crossing_pressure",
    ):
        merged[int_col] = merged[int_col].astype("int64")

    for float_col in (
        "km_from_origin",
        "km_in_recovery_zone_so_far",
        "weather_fog_proxy",
        "weather_temp_c",
        "weather_humidity",
        "weather_wind_kmh",
        "weather_precip_mm",
    ):
        merged[float_col] = merged[float_col].astype("float64")

    if categories is None:
        if not is_training:
            raise ValueError(
                "Saved 'categories' must be passed when is_training=False to prevent feature mismatch."
            )
        fitted_categories: dict[str, list[str]] = {
            col: sorted(merged[col].dropna().astype(str).unique().tolist())
            for col in CATEGORICAL_COLUMNS
        }
    else:
        fitted_categories = {col: list(categories[col]) for col in CATEGORICAL_COLUMNS}

    for col in CATEGORICAL_COLUMNS:
        known_cats = fitted_categories[col]
        cat_dtype = pd.CategoricalDtype(categories=known_cats, ordered=False)
        s_str = merged[col].astype("string")
        s_known = s_str.where(s_str.isin(known_cats), pd.NA)
        merged[col] = s_known.astype(cat_dtype)

    X = merged.loc[:, list(FEATURE_COLUMNS)].reset_index(drop=True)
    y = merged[target_col].astype("float64").reset_index(drop=True) if is_training else None
    return X, y, fitted_categories
