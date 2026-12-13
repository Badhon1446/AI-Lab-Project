"""Comprehensive validation and diagnostic plotting for timetable-based train delay dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    FOG_MORNING_END_HOUR,
    FOG_NIGHT_START_HOUR,
    HIGH_DEMAND_DAYS,
    MAX_VALID_DELAY_MINUTES,
    MIN_VALID_DELAY_MINUTES,
    VALID_TRAINS,
    load_stations_df,
    load_timetable_df,
)

EXPECTED_DURATIONS_MIN: dict[tuple[str, str], int] = {
    ("Banalata Express", "Dhaka-Rajshahi"): 255,  # 4:15
    ("Banalata Express", "Rajshahi-Dhaka"): 275,  # 4:35
    ("Silkcity Express", "Dhaka-Rajshahi"): 350,  # 5:50
    ("Silkcity Express", "Rajshahi-Dhaka"): 330,  # 5:30
    ("Dhumketu Express", "Dhaka-Rajshahi"): 340,  # 5:40
    ("Dhumketu Express", "Rajshahi-Dhaka"): 320,  # 5:20
    ("Padma Express", "Dhaka-Rajshahi"): 315,     # 5:15
    ("Padma Express", "Rajshahi-Dhaka"): 315,     # 5:15
}


def save_validation_plots(
    df: pd.DataFrame,
    stations_df: pd.DataFrame,
    reports_dir: Path,
) -> list[Path]:
    """Generate station-profile (per train, both directions), monthly, and day-of-week plots."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    order_map = stations_df.set_index("station")["order"].to_dict()
    work = df.copy()
    work["corridor_order"] = work["station"].map(order_map)

    # 1. Station-wise mean delay profile (per train, both directions)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, direction in zip(axes, ("Dhaka-Rajshahi", "Rajshahi-Dhaka")):
        sub = work[work["direction"] == direction]
        prof = (
            sub.groupby(["train_name", "corridor_order", "station"])["arrival_delay_min"]
            .mean()
            .reset_index()
            .sort_values("corridor_order")
        )
        ax.axvspan(9, 12, color="#d4f4dd", alpha=0.55, label="Recovery Zone (Ullapara-Ishwardi)")
        for train_name in VALID_TRAINS:
            t_df = prof[prof["train_name"] == train_name]
            if direction == "Rajshahi-Dhaka":
                t_df = t_df.sort_values("corridor_order", ascending=False)
            ax.plot(t_df["corridor_order"], t_df["arrival_delay_min"], marker="o", linewidth=2, label=train_name)

        ticks_df = stations_df.sort_values("order", ascending=(direction == "Dhaka-Rajshahi"))
        ax.set_xticks(ticks_df["order"])
        ax.set_xticklabels(ticks_df["station"], rotation=45, ha="right", fontsize=8)
        if direction == "Rajshahi-Dhaka":
            ax.invert_xaxis()
        ax.set_title(f"Mean Arrival Delay by Station ({direction})")
        ax.set_xlabel("Station (Origin -> Terminal)")
        ax.set_ylabel("Mean Arrival Delay (min)")
        ax.legend(fontsize=8)

    fig.tight_layout()
    p1 = reports_dir / "station_delay_profile_by_train.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Monthly mean delay
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    work["cdt"] = pd.to_datetime(work["actual_clock_arr_dt"])
    work["month"] = work["cdt"].dt.month
    monthly = work.groupby("month")["arrival_delay_min"].mean().reindex(range(1, 13)).reset_index()
    monthly["month_label"] = monthly["month"].map(month_names)
    monthly["season"] = monthly["month"].map(
        lambda m: "Peak Fog (Dec-Jan)" if m in (12, 1) else ("Mild Fog (Nov)" if m == 11 else "Normal (Feb-Oct)")
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=monthly,
        x="month_label",
        y="arrival_delay_min",
        hue="season",
        palette={"Peak Fog (Dec-Jan)": "#d95f02", "Mild Fog (Nov)": "#e6ab02", "Normal (Feb-Oct)": "#386cb0"},
        dodge=False,
        ax=ax,
    )
    ax.set_title("Monthly Mean Arrival Delay (Winter Fog Effect)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean Arrival Delay (min)")
    fig.tight_layout()
    p2 = reports_dir / "monthly_mean_delay.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Day-of-week mean delay
    work["sdt"] = pd.to_datetime(work["service_date"])
    work["dow"] = work["sdt"].dt.day_of_week
    day_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    dow_df = work.groupby("dow")["arrival_delay_min"].mean().reindex(range(7)).reset_index()
    dow_df["day_label"] = dow_df["dow"].map(day_names)
    dow_df["group"] = dow_df["dow"].map(
        lambda d: "High Demand (Thu-Sat)" if d in HIGH_DEMAND_DAYS else "Lower Demand (Sun-Wed)"
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=dow_df,
        x="day_label",
        y="arrival_delay_min",
        hue="group",
        palette={"High Demand (Thu-Sat)": "#1b9e77", "Lower Demand (Sun-Wed)": "#7570b3"},
        dodge=False,
        ax=ax,
    )
    ax.set_title("Day-of-Week Mean Arrival Delay (Service Date)")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Mean Arrival Delay (min)")
    fig.tight_layout()
    p3 = reports_dir / "day_of_week_mean_delay.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved


def validate_dataset(
    data_path: Path,
    stations_path: Path | None = None,
    timetable_path: Path | None = None,
    reports_dir: Path | None = None,
) -> bool:
    """Validate timetable consistency, structural constraints, calibration, and domain rules."""
    raw_df = pd.read_csv(data_path)
    stations_df = load_stations_df(stations_path)
    timetable_df = load_timetable_df(timetable_path)

    checks: list[tuple[str, bool, str]] = []

    # 1. Timetable monotonic order & exact scheduled durations
    tt_mono_ok = True
    tt_dur_ok = True
    dur_mismatches: list[str] = []
    for (train_name, direction), grp in timetable_df.groupby(["train_name", "direction"]):
        g = grp.sort_values("stop_order")
        mins = g["min_from_origin"].to_numpy()
        if not np.all(np.diff(mins) > 0):
            tt_mono_ok = False
        exp = EXPECTED_DURATIONS_MIN.get((str(train_name), str(direction)))
        actual_max = int(mins[-1])
        if exp is None or actual_max != exp:
            tt_dur_ok = False
            dur_mismatches.append(f"{train_name} {direction}: {actual_max} != {exp}")

    checks.append(("1a. Timetable times strictly increasing", tt_mono_ok, f"pairs={len(EXPECTED_DURATIONS_MIN)}"))
    checks.append(
        ("1b. Timetable durations exact match", tt_dur_ok, "OK" if not dur_mismatches else "; ".join(dur_mismatches))
    )

    # 2. Structural integrity: no off-day rows, no non-stop rows, no origin rows, no Madhumati
    raw_df["sdt"] = pd.to_datetime(raw_df["service_date"])
    raw_df["svc_day"] = raw_df["sdt"].dt.day_name()
    tt_valid_stops = timetable_df[timetable_df["stop_order"] > 1][
        ["train_name", "direction", "station", "off_day", "stop_order"]
    ].copy()
    merged_check = raw_df.merge(
        tt_valid_stops, on=["train_name", "direction", "station"], how="left", suffixes=("", "_tt")
    )
    non_stop_count = int(merged_check["off_day"].isna().sum())
    off_day_rows = int((merged_check["svc_day"] == merged_check["off_day"]).sum())
    madhumati_count = int(
        raw_df["train_name"].astype(str).str.contains("madhumati", case=False, na=False).sum()
    )
    checks.append(
        (
            "2. No off-day, non-stop, origin, or Madhumati rows",
            (non_stop_count == 0) and (off_day_rows == 0) and (madhumati_count == 0),
            f"non_stop={non_stop_count}, off_day={off_day_rows}, madhumati={madhumati_count}",
        )
    )

    # 3. Value integrity: no NaN, [0, 600]
    nan_count = int(raw_df.isna().sum().sum())
    neg_count = int((raw_df["arrival_delay_min"] < MIN_VALID_DELAY_MINUTES).sum())
    over_count = int((raw_df["arrival_delay_min"] > MAX_VALID_DELAY_MINUTES).sum())
    checks.append(
        (
            "3. Integrity (0 NaN, [0, 600])",
            (nan_count == 0) and (neg_count == 0) and (over_count == 0),
            f"NaN={nan_count}, <0={neg_count}, >600={over_count}, rows={len(raw_df)}, runs={raw_df['run_id'].nunique()}",
        )
    )

    # 4. Calibration targets at terminal stops
    max_so = timetable_df.groupby(["train_name", "direction"])["stop_order"].max().reset_index().rename(
        columns={"stop_order": "max_stop_order"}
    )
    df_t = raw_df.merge(max_so, on=["train_name", "direction"])
    df_t["cdt"] = pd.to_datetime(df_t["actual_clock_arr_dt"])
    df_t["month"] = df_t["cdt"].dt.month
    df_t["hour"] = df_t["cdt"].dt.hour
    df_t["is_night"] = (df_t["hour"] >= FOG_NIGHT_START_HOUR) | (df_t["hour"] < FOG_MORNING_END_HOUR)
    df_t["dow"] = df_t["sdt"].dt.day_of_week

    term = df_t[df_t["stop_order"] == df_t["max_stop_order"]]
    ban_nf = term[
        (term["train_name"] == "Banalata Express")
        & (~term["month"].isin([11, 12, 1]))
        & (term["incident_minutes"] == 0)
    ]["arrival_delay_min"]
    oth = term[term["train_name"] != "Banalata Express"]
    apr_oct = oth[oth["month"].between(4, 10)]
    fs = apr_oct[apr_oct["dow"].isin([4, 5])]["arrival_delay_min"]
    sw = apr_oct[apr_oct["dow"].isin([6, 0, 1, 2])]["arrival_delay_min"]
    dj_n = oth[oth["month"].isin([12, 1]) & oth["is_night"]]["arrival_delay_min"]

    ban_med, ban_p95 = float(ban_nf.median()), float(ban_nf.quantile(0.95))
    fs_med, fs_p95 = float(fs.median()), float(fs.quantile(0.95))
    sw_med, sw_p95 = float(sw.median()), float(sw.quantile(0.95))
    dj_med, dj_p95 = float(dj_n.median()), float(dj_n.quantile(0.95))

    checks.append(
        (
            "4a. Calibration: Banalata (med 5-10, p95 ~20)",
            (5.0 <= ban_med <= 10.0) and (ban_p95 <= 23.0),
            f"med={ban_med:.2f}, p95={ban_p95:.2f}",
        )
    )
    checks.append(
        (
            "4b. Calibration: Apr-Oct Fri/Sat (med 8-10, p95 ~20)",
            (7.5 <= fs_med <= 10.5) and (15.0 <= fs_p95 <= 25.0),
            f"med={fs_med:.2f}, p95={fs_p95:.2f}",
        )
    )
    checks.append(
        (
            "4c. Calibration: Apr-Oct Sun-Wed (med 11-15, p95 ~20-32)",
            (10.5 <= sw_med <= 15.5) and (18.0 <= sw_p95 <= 35.0) and (sw_med > fs_med),
            f"med={sw_med:.2f}, p95={sw_p95:.2f}",
        )
    )
    checks.append(
        (
            "4d. Calibration: Dec/Jan Night (med 30-40, p95 ~90)",
            (28.0 <= dj_med <= 42.0) and (75.0 <= dj_p95 <= 105.0),
            f"med={dj_med:.2f}, p95={dj_p95:.2f} (n={len(dj_n)})",
        )
    )

    # 5. Bidirectional Recovery [30, 50] bin
    piv = raw_df[raw_df["station"].isin(["Ullapara", "Ishwardi Bypass"])].pivot(
        index=["run_id", "direction"], columns="station", values="arrival_delay_min"
    ).dropna()
    fwd = piv.xs("Dhaka-Rajshahi", level="direction")
    fwd_bin = fwd[(fwd["Ullapara"] >= 30.0) & (fwd["Ullapara"] <= 50.0)]
    fwd_drop = float((fwd_bin["Ullapara"] - fwd_bin["Ishwardi Bypass"]).mean())

    rev = piv.xs("Rajshahi-Dhaka", level="direction")
    rev_bin = rev[(rev["Ishwardi Bypass"] >= 30.0) & (rev["Ishwardi Bypass"] <= 50.0)]
    rev_drop = float((rev_bin["Ishwardi Bypass"] - rev_bin["Ullapara"]).mean())

    checks.append(
        (
            "5a. Recovery Dhaka->Rajshahi [30-50] ~20-25m",
            18.0 <= fwd_drop <= 26.0,
            f"net_drop={fwd_drop:.2f}m (n={len(fwd_bin)})",
        )
    )
    checks.append(
        (
            "5b. Recovery Rajshahi->Dhaka [30-50] ~20-25m",
            18.0 <= rev_drop <= 26.0,
            f"net_drop={rev_drop:.2f}m (n={len(rev_bin)})",
        )
    )

    # 6. Seasonal, night, weekday, and Banalata ordering
    m_nov_jan = float(df_t[df_t["month"].isin([11, 12, 1])]["arrival_delay_min"].mean())
    m_feb_oct = float(df_t[~df_t["month"].isin([11, 12, 1])]["arrival_delay_min"].mean())
    m_dec_jan = float(df_t[df_t["month"].isin([12, 1])]["arrival_delay_min"].mean())
    m_nov = float(df_t[df_t["month"] == 11]["arrival_delay_min"].mean())
    winter = df_t[df_t["month"].isin([11, 12, 1])]
    m_w_night = float(winter[winter["is_night"]]["arrival_delay_min"].mean())
    m_w_day = float(winter[~winter["is_night"]]["arrival_delay_min"].mean())

    m_high_dow = float(df_t[df_t["dow"].isin(HIGH_DEMAND_DAYS)]["arrival_delay_min"].mean())
    m_low_dow = float(df_t[~df_t["dow"].isin(HIGH_DEMAND_DAYS)]["arrival_delay_min"].mean())

    m_ban = float(raw_df[raw_df["train_name"] == "Banalata Express"]["arrival_delay_min"].mean())
    m_other = float(raw_df[raw_df["train_name"] != "Banalata Express"]["arrival_delay_min"].mean())

    checks.append(("6a. Nov-Jan > Feb-Oct mean", m_nov_jan > m_feb_oct, f"{m_nov_jan:.2f}m vs {m_feb_oct:.2f}m"))
    checks.append(("6b. Dec/Jan > Nov mean", m_dec_jan > m_nov, f"{m_dec_jan:.2f}m vs {m_nov:.2f}m"))
    checks.append(("6c. Winter Night > Winter Day", m_w_night > m_w_day, f"{m_w_night:.2f}m vs {m_w_day:.2f}m"))
    checks.append(("6d. Thu/Fri/Sat < Sun-Wed mean", m_high_dow < m_low_dow, f"{m_high_dow:.2f}m vs {m_low_dow:.2f}m"))
    checks.append(("6e. Banalata < Other trains mean", m_ban < m_other, f"{m_ban:.2f}m vs {m_other:.2f}m"))

    summary = pd.DataFrame(
        [{"Check": c, "Status": "PASS" if ok else "FAIL", "Observed": msg} for c, ok, msg in checks]
    )
    print("\n=== Timetable-Based Dataset Domain & Calibration Validation ===")
    print(summary.to_string(index=False))

    out_reports = reports_dir if reports_dir is not None else PROJECT_ROOT / "reports"
    plots = save_validation_plots(raw_df, stations_df, out_reports)
    print("\nSaved diagnostic plots:")
    for p in plots:
        print(f" - {p}")

    return all(ok for _, ok, _ in checks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate timetable-based train delay dataset.")
    parser.add_argument("--data", type=str, default="data/train_delay.csv")
    parser.add_argument("--reports-dir", type=str, default="reports")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = PROJECT_ROOT / reports_dir

    ok = validate_dataset(data_path=data_path, reports_dir=reports_dir)
    if not ok:
        print("\nValidation FAILED.")
        sys.exit(1)
    print("\nAll validation checks PASSED.")


if __name__ == "__main__":
    main()
