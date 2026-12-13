"""Fetch and cache Open-Meteo historical hourly weather for Dhaka-Rajshahi weather hubs.

Downloads hourly temperature, relative humidity, dew point, precipitation, and
wind speed from Open-Meteo Historical Weather API for 2025-04-01 to 2026-11-30
and derives a meteorological `fog_proxy` in [0.0, 1.0].
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "weather_hourly.csv"

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

WEATHER_HUBS: dict[str, tuple[float, float]] = {
    "Dhaka": (23.7305, 90.4263),
    "Tangail": (24.2739, 89.9376),
    "Sirajganj": (24.3973, 89.6901),
    "Ishwardi": (24.1568, 89.0559),
    "Rajshahi": (24.3747, 88.6048),
}


def compute_fog_proxy(df: pd.DataFrame) -> pd.Series:
    """Compute a meteorological radiation-fog proxy in [0.0, 1.0] from hourly weather.

    Combines dew-point depression (T - Td), relative humidity, cool-air gate
    (to separate cool-season radiation fog from warm monsoon nights), low wind
    speed, and absence of heavy rainfall.
    """
    temp = pd.to_numeric(df["temperature_2m"], errors="coerce")
    rh = pd.to_numeric(df["relative_humidity_2m"], errors="coerce")
    dew = pd.to_numeric(df["dew_point_2m"], errors="coerce")
    precip = pd.to_numeric(df["precipitation"], errors="coerce").fillna(0.0)
    wind = pd.to_numeric(df["wind_speed_10m"], errors="coerce")

    dew_spread = (temp - dew).clip(lower=0.0)

    # Saturation proximity: 1.0 when dew_spread <= 1.0C, tapering to 0 at 4.5C
    spread_score = ((4.5 - dew_spread) / 3.5).clip(0.0, 1.0)
    rh_score = ((rh - 82.0) / 16.0).clip(0.0, 1.0)
    # Cool-season radiation fog gate: strongest below 17C, zero above 23C
    cool_score = ((23.0 - temp) / 6.0).clip(0.0, 1.0)
    # Calm-to-light wind favors fog; strong wind disperses it
    wind_score = ((12.0 - wind) / 8.0).clip(0.15, 1.0)
    # Rain washes out fog
    rain_gate = np.where(precip >= 1.0, 0.1, np.where(precip >= 0.3, 0.5, 1.0))

    proxy = spread_score * rh_score * cool_score * wind_score * rain_gate
    return pd.Series(np.round(proxy, 4), index=df.index, dtype="float64")


def fetch_weather_for_hub(
    hub_name: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch hourly archive weather for one hub from Open-Meteo."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m,dew_point_2m,precipitation,wind_speed_10m,visibility",
        "timezone": "Asia/Dhaka",
    }
    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=45)
    response.raise_for_status()
    payload = response.json()
    hourly = payload["hourly"]

    df = pd.DataFrame(
        {
            "hub": hub_name,
            "lat": lat,
            "lon": lon,
            "time": hourly["time"],
            "temperature_2m": hourly["temperature_2m"],
            "relative_humidity_2m": hourly["relative_humidity_2m"],
            "dew_point_2m": hourly["dew_point_2m"],
            "precipitation": hourly["precipitation"],
            "wind_speed_10m": hourly["wind_speed_10m"],
            "visibility": hourly.get("visibility", [None] * len(hourly["time"])),
        }
    )
    df["fog_proxy"] = compute_fog_proxy(df)
    return df


def fetch_and_save_all(
    start_date: str = "2025-04-01",
    end_date: str = "2026-11-30",
    output_path: Path | None = None,
) -> Path:
    """Download hourly weather for all 5 hubs and cache as CSV."""
    frames: list[pd.DataFrame] = []
    for idx, (hub_name, (lat, lon)) in enumerate(WEATHER_HUBS.items()):
        if idx > 0:
            time.sleep(0.5)
        hub_df = fetch_weather_for_hub(hub_name, lat, lon, start_date, end_date)
        frames.append(hub_df)
        print(f"Fetched {hub_name}: {len(hub_df)} hours")

    combined = pd.concat(frames, ignore_index=True)
    out = output_path if output_path is not None else DEFAULT_OUTPUT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False)
    print(f"Saved cached weather to: {out} ({len(combined)} rows)")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and cache Open-Meteo historical weather.")
    parser.add_argument("--start-date", default="2025-04-01")
    parser.add_argument("--end-date", default="2026-11-30")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output) if args.output else None
    if out is not None and not out.is_absolute():
        out = PROJECT_ROOT / out
    fetch_and_save_all(start_date=args.start_date, end_date=args.end_date, output_path=out)


if __name__ == "__main__":
    main()
