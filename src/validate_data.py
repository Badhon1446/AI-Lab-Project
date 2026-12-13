"""Validation and diagnostic plotting script for the synthetic train delay dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    HIGH_DEMAND_DAYS,
    MAX_VALID_DELAY_MINUTES,
    MIN_VALID_DELAY_MINUTES,
    load_stations_df,
    preprocess_data,
)


def _route_controlled_demand_comparison(df: pd.DataFrame) -> tuple[float, float, float, int]:
    """Compare Thu/Fri/Sat vs Sun-Wed mean delay controlling for (from_station, to_station)."""
    work = df.copy()
    work["is_high"] = work["day_of_week"].isin(HIGH_DEMAND_DAYS)

    grouped = (
        work.groupby(["from_station", "to_station", "is_high"])["delay_minutes"]
        .agg(["mean", "count"])
        .unstack("is_high")
    )

    valid_routes = grouped.dropna(subset=[("mean", True), ("mean", False)])
    if valid_routes.empty:
        return 0.0, 0.0, 0.0, 0

    total_n = valid_routes[("count", True)] + valid_routes[("count", False)]
    weights = total_n / total_n.sum()

    high_mean = float((valid_routes[("mean", True)] * weights).sum())
    low_mean = float((valid_routes[("mean", False)] * weights).sum())
    diff = high_mean - low_mean
    return high_mean, low_mean, diff, len(valid_routes)


def save_validation_plots(
    df: pd.DataFrame,
    stations_df: pd.DataFrame,
    reports_dir: Path,
) -> list[Path]:
    """Save station-profile, monthly, and day-of-week diagnostic plots under `reports/`."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved_paths: list[Path] = []

    # 1. Delay profile by station for Dhaka-origin trips
    dhaka_trips = df[df["from_station"] == "Dhaka"].copy()
    order_map = stations_df.set_index("station")["order"].to_dict()
    dhaka_trips["to_order"] = dhaka_trips["to_station"].map(order_map)
    profile = (
        dhaka_trips.groupby(["to_order", "to_station"])["delay_minutes"]
        .agg(["mean", "median", "count"])
        .reset_index()
        .sort_values("to_order")
    )

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.axvspan(8, 11, color="#d4f4dd", alpha=0.65, label="Recovery Zone (Ullapara -> Ishwardi Bypass)")
    ax.plot(profile["to_order"], profile["mean"], marker="o", linewidth=2.2, label="Mean Delay (min)")
    ax.plot(
        profile["to_order"],
        profile["median"],
        marker="s",
        linestyle="--",
        linewidth=1.8,
        label="Median Delay (min)",
    )
    ax.set_xticks(profile["to_order"])
    ax.set_xticklabels(profile["to_station"], rotation=35, ha="right")
    ax.set_title("Dhaka-Origin Delay Profile by Destination Station")
    ax.set_xlabel("Destination Station (Dhaka -> Rajshahi)")
    ax.set_ylabel("Delay (minutes)")
    ax.legend()
    fig.tight_layout()
    p1 = reports_dir / "delay_profile_dhaka_rajshahi.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Monthly mean delay
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    monthly = df.groupby("month")["delay_minutes"].mean().reindex(range(1, 13)).reset_index()
    monthly["month_label"] = monthly["month"].map(month_names)
    monthly["season"] = monthly["month"].map(
        lambda m: "Peak Fog (Dec-Jan)" if m in (12, 1) else ("Mild Fog (Nov)" if m == 11 else "Normal (Feb-Oct)")
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=monthly,
        x="month_label",
        y="delay_minutes",
        hue="season",
        palette={"Peak Fog (Dec-Jan)": "#d95f02", "Mild Fog (Nov)": "#e6ab02", "Normal (Feb-Oct)": "#386cb0"},
        dodge=False,
        ax=ax,
    )
    ax.set_title("Monthly Mean Delay (Winter Fog Effect)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean Delay (minutes)")
    fig.tight_layout()
    p2 = reports_dir / "monthly_mean_delay.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Day-of-week mean delay
    day_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    dow = df.groupby("day_of_week")["delay_minutes"].mean().reindex(range(7)).reset_index()
    dow["day_label"] = dow["day_of_week"].map(day_names)
    dow["load_group"] = dow["day_of_week"].map(
        lambda d: "High Demand (Thu-Sat)" if d in HIGH_DEMAND_DAYS else "Lower Demand (Sun-Wed)"
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=dow,
        x="day_label",
        y="delay_minutes",
        hue="load_group",
        palette={"High Demand (Thu-Sat)": "#1b9e77", "Lower Demand (Sun-Wed)": "#7570b3"},
        dodge=False,
        ax=ax,
    )
    ax.set_title("Day-of-Week Mean Delay (Passenger Load Effect)")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Mean Delay (minutes)")
    fig.tight_layout()
    p3 = reports_dir / "day_of_week_mean_delay.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    return saved_paths


def validate_dataset(
    data_path: Path,
    stations_path: Path | None = None,
    reports_dir: Path | None = None,
) -> bool:
    """Run all domain-rule checks on the generated dataset and generate reports."""
    raw_df = pd.read_csv(data_path)
    stations_df = load_stations_df(stations_path)

    X, y, _ = preprocess_data(raw_df, is_training=True, stations_df=stations_df)
    work = raw_df.loc[raw_df.index[: len(X)]].copy()
    # Recompute exact date/time and route features on raw_df directly for integrity checks
    dates = pd.to_datetime(raw_df["date"], errors="coerce")
    hours = pd.to_numeric(raw_df["scheduled_time"].astype(str).str.split(":").str[0], errors="coerce")
    work = raw_df.copy()
    work["month"] = dates.dt.month
    work["day_of_week"] = dates.dt.day_of_week
    work["hour"] = hours
    work["is_night"] = (work["hour"] >= 21) | (work["hour"] < 9)

    # Check 5: integrity (no NaN, no negative, no > 600)
    nan_count = int(raw_df.isna().sum().sum())
    neg_count = int((raw_df["delay_minutes"] < MIN_VALID_DELAY_MINUTES).sum())
    over_max_count = int((raw_df["delay_minutes"] > MAX_VALID_DELAY_MINUTES).sum())
    integrity_ok = (nan_count == 0) and (neg_count == 0) and (over_max_count == 0)

    # Check 1: Dhaka-origin recovery + post-Ishwardi growth
    dhaka_ullapara = raw_df[(raw_df["from_station"] == "Dhaka") & (raw_df["to_station"] == "Ullapara")]["delay_minutes"]
    dhaka_ishwardi = raw_df[(raw_df["from_station"] == "Dhaka") & (raw_df["to_station"] == "Ishwardi Bypass")]["delay_minutes"]
    dhaka_rajshahi = raw_df[(raw_df["from_station"] == "Dhaka") & (raw_df["to_station"] == "Rajshahi")]["delay_minutes"]
    m_ull = float(dhaka_ullapara.mean())
    m_ish = float(dhaka_ishwardi.mean())
    m_raj = float(dhaka_rajshahi.mean())
    recovery_ok = (m_ish < m_ull) and (m_raj > m_ish)

    # Check 2: Ullapara -> Ishwardi Bypass vs equal-distance normal sections
    # Attach km_in_recovery_zone using preprocessed X alignment check on clean subset
    work_clean = work.dropna(subset=["month", "day_of_week", "hour"]).copy()
    rec_km_series = pd.Series(0.0, index=work_clean.index)
    # Build quick lookup from preprocess route_features
    from src.preprocess import route_features
    rec_km_vals = [
        float(route_features(r["from_station"], r["to_station"], stations_df)["km_in_recovery_zone"])
        for _, r in work_clean.iterrows()
    ]
    work_clean["km_in_recovery_zone"] = rec_km_vals

    ull_ish = work_clean[
        (work_clean["from_station"] == "Ullapara") & (work_clean["to_station"] == "Ishwardi Bypass")
    ]["delay_minutes"]
    normal_equal_dist = work_clean[
        (work_clean["km_in_recovery_zone"] == 0.0)
        & (work_clean["distance_km"].between(40.0, 65.0))
    ]["delay_minutes"]
    m_ull_ish = float(ull_ish.mean())
    m_norm_eq = float(normal_equal_dist.mean())
    zone_vs_normal_ok = m_ull_ish < (0.5 * m_norm_eq)

    # Check 3: Winter fog (Nov-Jan > Feb-Oct, Dec/Jan > Nov, night > day in Nov-Jan)
    nov_jan = work_clean[work_clean["month"].isin([11, 12, 1])]
    feb_oct = work_clean[~work_clean["month"].isin([11, 12, 1])]
    dec_jan = work_clean[work_clean["month"].isin([12, 1])]
    nov_only = work_clean[work_clean["month"] == 11]
    nov_jan_night = nov_jan[nov_jan["is_night"]]
    nov_jan_day = nov_jan[~nov_jan["is_night"]]

    m_nov_jan = float(nov_jan["delay_minutes"].mean())
    m_feb_oct = float(feb_oct["delay_minutes"].mean())
    m_dec_jan = float(dec_jan["delay_minutes"].mean())
    m_nov = float(nov_only["delay_minutes"].mean())
    m_winter_night = float(nov_jan_night["delay_minutes"].mean())
    m_winter_day = float(nov_jan_day["delay_minutes"].mean())
    fog_ok = (m_nov_jan > m_feb_oct) and (m_dec_jan > m_nov) and (m_winter_night > m_winter_day)

    # Check 4: Thu/Fri/Sat slightly lower than Sun-Wed, controlling for route
    high_mean, low_mean, demand_diff, n_matched_routes = _route_controlled_demand_comparison(work_clean)
    demand_ok = (n_matched_routes > 0) and (demand_diff < 0.0)

    checks = [
        (
            "1a. Dhaka->Ishwardi < Dhaka->Ullapara",
            m_ish < m_ull,
            f"Ishwardi={m_ish:.2f}m (n={len(dhaka_ishwardi)}) vs Ullapara={m_ull:.2f}m (n={len(dhaka_ullapara)})",
        ),
        (
            "1b. Dhaka->Rajshahi > Dhaka->Ishwardi",
            m_raj > m_ish,
            f"Rajshahi={m_raj:.2f}m (n={len(dhaka_rajshahi)}) vs Ishwardi={m_ish:.2f}m",
        ),
        (
            "2. Ullapara->Ishwardi << Normal 40-65km",
            zone_vs_normal_ok,
            f"Zone={m_ull_ish:.2f}m (n={len(ull_ish)}) vs Normal={m_norm_eq:.2f}m (n={len(normal_equal_dist)})",
        ),
        (
            "3a. Nov-Jan > Feb-Oct mean delay",
            m_nov_jan > m_feb_oct,
            f"Nov-Jan={m_nov_jan:.2f}m vs Feb-Oct={m_feb_oct:.2f}m",
        ),
        (
            "3b. Dec/Jan > Nov mean delay",
            m_dec_jan > m_nov,
            f"Dec/Jan={m_dec_jan:.2f}m vs Nov={m_nov:.2f}m",
        ),
        (
            "3c. Winter Night > Winter Day (Nov-Jan)",
            m_winter_night > m_winter_day,
            f"Night(21-08)={m_winter_night:.2f}m vs Day(09-20)={m_winter_day:.2f}m",
        ),
        (
            "4. Thu/Fri/Sat < Sun-Wed (route-controlled)",
            demand_ok,
            f"Thu-Sat={high_mean:.2f}m vs Sun-Wed={low_mean:.2f}m (diff={demand_diff:+.2f}m, routes={n_matched_routes})",
        ),
        (
            "5. Integrity (0 NaN, [0, 600])",
            integrity_ok,
            f"NaN={nan_count}, <0={neg_count}, >600={over_max_count}, rows={len(raw_df)}",
        ),
    ]

    summary_df = pd.DataFrame(
        [
            {"Check": name, "Status": "PASS" if ok else "FAIL", "Observed": details}
            for name, ok, details in checks
        ]
    )
    print("\n=== Synthetic Dataset Domain Validation ===")
    print(summary_df.to_string(index=False))

    out_reports = reports_dir if reports_dir is not None else PROJECT_ROOT / "reports"
    plots = save_validation_plots(work_clean, stations_df, out_reports)
    print("\nSaved diagnostic plots:")
    for p in plots:
        print(f" - {p}")

    return all(ok for _, ok, _ in checks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate generated Dhaka-Rajshahi delay dataset.")
    parser.add_argument(
        "--data",
        type=str,
        default="data/train_delay.csv",
        help="Path to dataset CSV (defaults to data/train_delay.csv).",
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default="reports",
        help="Output directory for validation plots (defaults to reports/).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = PROJECT_ROOT / reports_dir

    passed = validate_dataset(data_path=data_path, reports_dir=reports_dir)
    if not passed:
        print("\nValidation FAILED.")
        sys.exit(1)
    print("\nAll validation checks PASSED.")


if __name__ == "__main__":
    main()
