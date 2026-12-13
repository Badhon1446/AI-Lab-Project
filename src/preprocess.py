"""Shared data cleaning, route computation, and feature engineering pipeline.

Provides `route_features` and `preprocess_data` so training and prediction
compute the exact same features with identical column ordering and dtypes.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATIONS_PATH = PROJECT_ROOT / "data" / "stations.csv"

CATEGORICAL_COLUMNS: tuple[str, ...] = ("train_name", "direction")

FEATURE_COLUMNS: tuple[str, ...] = (
    "train_name",
    "direction",
    "distance_km",
    "stations_crossed",
    "signals_count",
    "km_in_recovery_zone",
    "stations_in_recovery_zone",
    "crosses_recovery_zone",
    "km_before_recovery",
    "km_in_fog_region",
    "month",
    "day_of_week",
    "hour",
    "is_weekend",
    "is_high_demand_day",
    "fog_season_weight",
    "is_night",
    "is_peak_hour",
)

DIRECTION_FORWARD = "Dhaka-Rajshahi"
DIRECTION_REVERSE = "Rajshahi-Dhaka"

RECOVERY_ZONE_MIN_ORDER = 8
RECOVERY_ZONE_MAX_ORDER = 11
FOG_WEST_JAMUNA_MIN_ORDER = 5
HIGH_DEMAND_DAYS = (3, 4, 5)
FOG_MONTH_WEIGHTS: dict[int, float] = {11: 0.5, 12: 1.0, 1: 1.0}

MIN_VALID_DELAY_MINUTES = 0.0
MAX_VALID_DELAY_MINUTES = 600.0

_INVALID_TEXT_TOKENS = {"", "nan", "none", "null", "na", "n/a", "unknown", "-"}


def load_stations_df(stations_path: Path | str | None = None) -> pd.DataFrame:
    """Load the ordered Dhaka-Rajshahi stations reference CSV."""
    path = Path(stations_path) if stations_path is not None else DEFAULT_STATIONS_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Stations file not found: '{path}'")

    df = pd.read_csv(path)
    required = {"station", "order", "km_from_dhaka", "signals_to_next", "avg_halt_min"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"stations.csv is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["station"] = df["station"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    df = df.sort_values("order").reset_index(drop=True)
    return df


def _normalize_station_name(name: object) -> str:
    """Normalize a single station string for clean matching."""
    if name is None or pd.isna(name):
        return ""
    text = " ".join(str(name).strip().split())
    return "" if text.lower() in _INVALID_TEXT_TOKENS else text


def route_features(
    from_station: str,
    to_station: str,
    stations_df: pd.DataFrame,
) -> dict[str, object]:
    """Compute route metrics between `from_station` and `to_station` using `stations_df`.

    Returns:
        Dictionary with keys: `direction`, `distance_km`, `stations_crossed`,
        `signals_count`, `km_in_recovery_zone`, `stations_in_recovery_zone`,
        `crosses_recovery_zone`, `km_before_recovery`, and `km_in_fog_region`.
    """
    if stations_df is None or stations_df.empty:
        raise ValueError("stations_df must be a non-empty DataFrame.")

    from_norm = _normalize_station_name(from_station)
    to_norm = _normalize_station_name(to_station)
    if not from_norm or not to_norm:
        raise ValueError("Both 'from_station' and 'to_station' must be non-empty.")

    lookup = {
        str(row["station"]).strip().lower(): row
        for _, row in stations_df.iterrows()
    }

    from_key = from_norm.lower()
    to_key = to_norm.lower()
    if from_key not in lookup:
        raise ValueError(f"Unknown from_station: '{from_station}'")
    if to_key not in lookup:
        raise ValueError(f"Unknown to_station: '{to_station}'")
    if from_key == to_key:
        raise ValueError("'from_station' and 'to_station' cannot be the same station.")

    from_row = lookup[from_key]
    to_row = lookup[to_key]

    from_order = int(from_row["order"])
    to_order = int(to_row["order"])
    from_km = float(from_row["km_from_dhaka"])
    to_km = float(to_row["km_from_dhaka"])

    direction = DIRECTION_FORWARD if from_order < to_order else DIRECTION_REVERSE
    distance_km = round(abs(to_km - from_km), 2)
    stations_crossed = abs(to_order - from_order) - 1

    low_order = min(from_order, to_order)
    high_order = max(from_order, to_order)
    low_km = min(from_km, to_km)
    high_km = max(from_km, to_km)

    segment_mask = (stations_df["order"] >= low_order) & (stations_df["order"] < high_order)
    signals_count = int(stations_df.loc[segment_mask, "signals_to_next"].sum())

    rec_min_rows = stations_df.loc[stations_df["order"] == RECOVERY_ZONE_MIN_ORDER, "km_from_dhaka"]
    rec_max_rows = stations_df.loc[stations_df["order"] == RECOVERY_ZONE_MAX_ORDER, "km_from_dhaka"]
    fog_min_rows = stations_df.loc[stations_df["order"] == FOG_WEST_JAMUNA_MIN_ORDER, "km_from_dhaka"]

    if not rec_min_rows.empty and not rec_max_rows.empty:
        rec_min_km = float(rec_min_rows.iloc[0])
        rec_max_km = float(rec_max_rows.iloc[0])
        km_in_recovery_zone = round(
            max(0.0, min(high_km, rec_max_km) - max(low_km, rec_min_km)),
            2,
        )
        rec_seg_mask = (
            segment_mask
            & (stations_df["order"] >= RECOVERY_ZONE_MIN_ORDER)
            & (stations_df["order"] < RECOVERY_ZONE_MAX_ORDER)
        )
        stations_in_recovery_zone = int(rec_seg_mask.sum())
        crosses_recovery_zone = int(km_in_recovery_zone > 0)
        if km_in_recovery_zone > 0:
            if from_order < to_order:
                km_before_recovery = round(max(0.0, rec_min_km - from_km), 2)
            else:
                km_before_recovery = round(max(0.0, from_km - rec_max_km), 2)
        else:
            km_before_recovery = 0.0
    else:
        km_in_recovery_zone = 0.0
        stations_in_recovery_zone = 0
        crosses_recovery_zone = 0
        km_before_recovery = 0.0

    if not fog_min_rows.empty:
        fog_min_km = float(fog_min_rows.iloc[0])
        km_in_fog_region = round(max(0.0, high_km - max(low_km, fog_min_km)), 2)
    else:
        km_in_fog_region = 0.0

    return {
        "direction": direction,
        "distance_km": distance_km,
        "stations_crossed": stations_crossed,
        "signals_count": signals_count,
        "km_in_recovery_zone": km_in_recovery_zone,
        "stations_in_recovery_zone": stations_in_recovery_zone,
        "crosses_recovery_zone": crosses_recovery_zone,
        "km_before_recovery": km_before_recovery,
        "km_in_fog_region": km_in_fog_region,
    }


def _clean_text_series(series: pd.Series) -> pd.Series:
    """Trim whitespace, normalize title case, and convert placeholder tokens to NA."""
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.str.replace(r"\s+", " ", regex=True)
    is_invalid = cleaned.isna() | cleaned.str.lower().isin(_INVALID_TEXT_TOKENS)
    cleaned = cleaned.mask(is_invalid, pd.NA)
    return cleaned.str.title()


def _parse_scheduled_hour_minute(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse time strings, datetime.time, or timestamps into (hour, minute) float series."""
    def _extract_hm(val: object) -> tuple[float, float]:
        if pd.isna(val):
            return (np.nan, np.nan)
        if isinstance(val, (dt.time, dt.datetime, pd.Timestamp)):
            return (float(val.hour), float(val.minute))
        text = str(val).strip()
        if not text or text.lower() in _INVALID_TEXT_TOKENS:
            return (np.nan, np.nan)
        for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M:%S %p"):
            try:
                parsed = dt.datetime.strptime(text, fmt)
                return (float(parsed.hour), float(parsed.minute))
            except ValueError:
                continue
        parsed_ts = pd.to_datetime(text, errors="coerce")
        if pd.isna(parsed_ts):
            return (np.nan, np.nan)
        return (float(parsed_ts.hour), float(parsed_ts.minute))

    extracted = series.map(_extract_hm)
    hours = pd.Series([item[0] for item in extracted], index=series.index, dtype="float64")
    minutes = pd.Series([item[1] for item in extracted], index=series.index, dtype="float64")
    return hours, minutes


def _attach_route_features(
    df: pd.DataFrame,
    stations_df: pd.DataFrame,
    is_training: bool,
) -> pd.DataFrame:
    """Compute or validate route features from `from_station` and `to_station`."""
    out = df.copy()
    base_route_cols = ("direction", "distance_km", "stations_crossed", "signals_count")
    extended_route_cols = (
        "km_in_recovery_zone",
        "stations_in_recovery_zone",
        "crosses_recovery_zone",
        "km_before_recovery",
        "km_in_fog_region",
    )
    all_route_cols = base_route_cols + extended_route_cols

    has_endpoints = {"from_station", "to_station"}.issubset(out.columns)
    has_all_base_cols = all(col in out.columns for col in base_route_cols)
    has_all_extended_cols = all(col in out.columns for col in extended_route_cols)

    if not has_endpoints and not (has_all_base_cols and has_all_extended_cols):
        raise ValueError(
            "Input must contain 'from_station' and 'to_station' (or precomputed route columns)."
        )

    if has_endpoints:
        out["from_station"] = _clean_text_series(out["from_station"])
        out["to_station"] = _clean_text_series(out["to_station"])

        if not (has_all_base_cols and has_all_extended_cols):
            computed_rows: list[dict[str, object]] = []
            for idx, row in out.iterrows():
                try:
                    rf = route_features(
                        from_station=str(row["from_station"]) if pd.notna(row["from_station"]) else "",
                        to_station=str(row["to_station"]) if pd.notna(row["to_station"]) else "",
                        stations_df=stations_df,
                    )
                except ValueError as exc:
                    if not is_training:
                        raise ValueError(f"Invalid route at row {idx}: {exc}") from exc
                    rf = {
                        "direction": pd.NA,
                        "distance_km": np.nan,
                        "stations_crossed": np.nan,
                        "signals_count": np.nan,
                        "km_in_recovery_zone": np.nan,
                        "stations_in_recovery_zone": np.nan,
                        "crosses_recovery_zone": np.nan,
                        "km_before_recovery": np.nan,
                        "km_in_fog_region": np.nan,
                    }
                computed_rows.append(rf)

            rf_df = pd.DataFrame(computed_rows, index=out.index)
            cols_to_fill = all_route_cols if not has_all_base_cols else extended_route_cols
            for col in cols_to_fill:
                out[col] = rf_df[col]

        if has_all_base_cols:
            # Ensure endpoints aren't identical when precomputed route columns are supplied.
            same_mask = out["from_station"].notna() & (
                out["from_station"].str.lower() == out["to_station"].str.lower()
            )
            if same_mask.any():
                if not is_training:
                    raise ValueError("'from_station' and 'to_station' cannot be the same station.")
                out.loc[same_mask, "distance_km"] = np.nan

    out["direction"] = _clean_text_series(out["direction"])
    for num_col in (
        "distance_km",
        "stations_crossed",
        "signals_count",
        "km_in_recovery_zone",
        "stations_in_recovery_zone",
        "crosses_recovery_zone",
        "km_before_recovery",
        "km_in_fog_region",
    ):
        out[num_col] = pd.to_numeric(out[num_col], errors="coerce")
    return out


def _clean_and_validate(
    df: pd.DataFrame,
    stations_df: pd.DataFrame,
    is_training: bool,
    target_col: str,
    min_delay: float,
    max_delay: float,
) -> pd.DataFrame:
    """Clean raw columns, remove duplicates, and filter/validate invalid values."""
    cleaned = df.copy()

    if "train_name" not in cleaned.columns:
        raise ValueError("Missing required column: 'train_name'")
    cleaned["train_name"] = _clean_text_series(cleaned["train_name"])
    numeric_train = cleaned["train_name"].notna() & cleaned["train_name"].str.fullmatch(r"\d+(\.\d+)?")
    cleaned["train_name"] = cleaned["train_name"].mask(numeric_train, pd.NA)

    cleaned = _attach_route_features(cleaned, stations_df=stations_df, is_training=is_training)

    if "date" in cleaned.columns:
        parsed_dates = pd.to_datetime(cleaned["date"], format="mixed", errors="coerce")
        cleaned["_parsed_date"] = parsed_dates
        cleaned["day_of_week"] = parsed_dates.dt.day_of_week.astype("float64")
        cleaned["month"] = parsed_dates.dt.month.astype("float64")
    elif {"day_of_week", "month"}.issubset(cleaned.columns):
        cleaned["day_of_week"] = pd.to_numeric(cleaned["day_of_week"], errors="coerce")
        cleaned["month"] = pd.to_numeric(cleaned["month"], errors="coerce")
    else:
        raise ValueError("Input must contain 'date' or both 'day_of_week' and 'month'.")

    if "scheduled_time" in cleaned.columns:
        hours, minutes = _parse_scheduled_hour_minute(cleaned["scheduled_time"])
        cleaned["hour"] = hours
        cleaned["_minute"] = minutes
    elif "hour" in cleaned.columns:
        cleaned["hour"] = pd.to_numeric(cleaned["hour"], errors="coerce")
        cleaned["_minute"] = 0.0
    else:
        raise ValueError("Input must contain 'scheduled_time' or 'hour'.")

    valid_directions = {DIRECTION_FORWARD, DIRECTION_REVERSE}
    valid_mask = (
        cleaned["train_name"].notna()
        & cleaned["direction"].isin(valid_directions)
        & (cleaned["distance_km"] > 0)
        & (cleaned["stations_crossed"] >= 0)
        & (cleaned["signals_count"] >= 0)
        & (cleaned["km_in_recovery_zone"] >= 0)
        & (cleaned["stations_in_recovery_zone"] >= 0)
        & (cleaned["crosses_recovery_zone"].isin([0, 1]))
        & (cleaned["km_before_recovery"] >= 0)
        & (cleaned["km_in_fog_region"] >= 0)
        & cleaned["day_of_week"].between(0, 6)
        & cleaned["month"].between(1, 12)
        & cleaned["hour"].between(0, 23)
    )

    if "_parsed_date" in cleaned.columns:
        valid_mask = valid_mask & cleaned["_parsed_date"].notna()

    if is_training:
        if target_col not in cleaned.columns:
            raise ValueError(f"Missing target column '{target_col}' during training.")
        cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="coerce")
        valid_mask = valid_mask & cleaned[target_col].between(min_delay, max_delay)

        cleaned = cleaned.loc[valid_mask].copy()
        cleaned = cleaned.drop_duplicates()

        dedup_subset = [
            col
            for col in ("_parsed_date", "train_name", "from_station", "to_station", "hour", "_minute")
            if col in cleaned.columns
        ]
        if dedup_subset:
            cleaned = cleaned.drop_duplicates(subset=dedup_subset, keep="first")
    else:
        if not valid_mask.all():
            invalid_rows = cleaned.index[~valid_mask].tolist()
            raise ValueError(f"Invalid or missing input values at row(s): {invalid_rows}")

    return cleaned


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Finalize feature dtypes, route recovery/fog features, and calendar/time flags."""
    featured = df.copy()

    featured["distance_km"] = featured["distance_km"].astype("float64")
    featured["stations_crossed"] = featured["stations_crossed"].astype("int64")
    featured["signals_count"] = featured["signals_count"].astype("int64")
    featured["km_in_recovery_zone"] = featured["km_in_recovery_zone"].astype("float64")
    featured["stations_in_recovery_zone"] = featured["stations_in_recovery_zone"].astype("int64")
    featured["crosses_recovery_zone"] = featured["crosses_recovery_zone"].astype("int64")
    featured["km_before_recovery"] = featured["km_before_recovery"].astype("float64")
    featured["km_in_fog_region"] = featured["km_in_fog_region"].astype("float64")
    featured["month"] = featured["month"].astype("int64")
    featured["day_of_week"] = featured["day_of_week"].astype("int64")
    featured["hour"] = featured["hour"].astype("int64")

    # In Bangladesh, the standard weekend is Friday (4) and Saturday (5).
    featured["is_weekend"] = featured["day_of_week"].isin([4, 5]).astype("int64")
    # High passenger pressure days: Thursday (3), Friday (4), Saturday (5).
    featured["is_high_demand_day"] = featured["day_of_week"].isin(HIGH_DEMAND_DAYS).astype("int64")
    # Winter fog season weight: Nov=0.5, Dec/Jan=1.0, others=0.0.
    featured["fog_season_weight"] = (
        featured["month"].map(FOG_MONTH_WEIGHTS).fillna(0.0).astype("float64")
    )
    # Fog is strongest during night/early morning (21:00-08:59).
    featured["is_night"] = ((featured["hour"] >= 21) | (featured["hour"] < 9)).astype("int64")
    # Morning (7-10) and evening (16-21) rush hours.
    featured["is_peak_hour"] = (
        featured["hour"].between(7, 10) | featured["hour"].between(16, 21)
    ).astype("int64")
    return featured


def preprocess_data(
    df: pd.DataFrame,
    categories: dict[str, list[str]] | None = None,
    is_training: bool = True,
    stations_df: pd.DataFrame | None = None,
    target_col: str = "delay_minutes",
    min_delay: float = MIN_VALID_DELAY_MINUTES,
    max_delay: float = MAX_VALID_DELAY_MINUTES,
) -> tuple[pd.DataFrame, pd.Series | None, dict[str, list[str]]]:
    """Preprocess raw train delay data identically for training and prediction.

    Args:
        df: Raw input DataFrame containing `train_name`, `from_station` and
            `to_station` (or precomputed route columns), `date`, `scheduled_time`
            (or `hour`), and `target_col` when `is_training=True`.
        categories: Optional saved mapping `{"train_name": [...], "direction": [...]}`
            fitted during training. Must be provided during prediction.
        is_training: When True, drops invalid rows/duplicates and returns `y`.
            When False, validates inputs strictly and returns `y=None`.
        stations_df: Optional stations reference DataFrame (loaded from
            `data/stations.csv` if omitted).
        target_col: Target column name for delay in minutes.
        min_delay: Minimum allowed delay (inclusive) during training.
        max_delay: Maximum allowed delay (inclusive) during training.

    Returns:
        Tuple `(X, y, fitted_categories)` with exact columns `FEATURE_COLUMNS`.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    resolved_stations = stations_df if stations_df is not None else load_stations_df()

    cleaned = _clean_and_validate(
        df=df,
        stations_df=resolved_stations,
        is_training=is_training,
        target_col=target_col,
        min_delay=min_delay,
        max_delay=max_delay,
    )

    if cleaned.empty:
        raise ValueError("No valid rows remain after cleaning and validation.")

    featured = _engineer_features(cleaned)

    if categories is None:
        if not is_training:
            raise ValueError(
                "Saved 'categories' must be passed when is_training=False "
                "to avoid category/feature mismatch."
            )
        fitted_categories: dict[str, list[str]] = {
            col: sorted(featured[col].dropna().astype(str).unique().tolist())
            for col in CATEGORICAL_COLUMNS
        }
    else:
        fitted_categories = {
            col: list(categories[col]) for col in CATEGORICAL_COLUMNS
        }

    for col in CATEGORICAL_COLUMNS:
        known_cats = fitted_categories[col]
        cat_dtype = pd.CategoricalDtype(categories=known_cats, ordered=False)
        series_str = featured[col].astype("string")
        series_known = series_str.where(series_str.isin(known_cats), pd.NA)
        featured[col] = series_known.astype(cat_dtype)

    X = featured.loc[:, list(FEATURE_COLUMNS)].reset_index(drop=True)

    y: pd.Series | None = None
    if is_training:
        y = cleaned[target_col].astype("float64").reset_index(drop=True)

    return X, y, fitted_categories
