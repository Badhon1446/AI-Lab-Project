"""Streamlit web application for Dhaka-Rajshahi route-based train delay prediction."""

from __future__ import annotations

import datetime as dt
import importlib
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.preprocess
import src.predict

importlib.reload(src.preprocess)
importlib.reload(src.predict)
from src.predict import get_available_options, predict_delay


st.set_page_config(
    page_title="ট্রেন ডিলে প্রেডিকশন (ঢাকা–রাজশাহী)",
    page_icon="🚆",
    layout="centered",
)

st.title("🚆 ঢাকা–রাজশাহী ট্রেন ডিলে প্রেডিকশন")
st.caption(
    "ট্রেন, শুরুর স্টেশন, গন্তব্য স্টেশন, তারিখ ও নির্ধারিত সময় নির্বাচন করে "
    "রুটের তথ্যসহ সম্ভাব্য দেরির পূর্বাভাস দেখুন।"
)
st.caption(
    "সতর্কতা: এই মডেল ও ডেটাসেট সম্পূর্ণ কৃত্রিম/সিমুলেটেড (SYNTHETIC) — "
    "এটি বাংলাদেশ রেলওয়ের প্রকৃত ঐতিহাসিক অপারেশনাল রেকর্ড নয়।"
)

train_options, station_options, is_model_ready = get_available_options()

if not is_model_ready:
    st.warning(
        "এখনো ট্রেইন করা মডেল (`models/delay_model.pkl` ও `models/categories.pkl`) পাওয়া যায়নি। "
        "পূর্বাভাস পেতে আগে `src/train.py` চালিয়ে মডেল সেভ করুন।"
    )

default_to_index = max(0, len(station_options) - 1)

with st.form("delay_prediction_form"):
    selected_train = st.selectbox("ট্রেনের নাম", options=train_options)

    col1, col2 = st.columns(2)
    with col1:
        from_station = st.selectbox(
            "যাত্রা শুরুর স্টেশন (From)",
            options=station_options,
            index=0,
        )
        selected_date = st.date_input("যাত্রার তারিখ", value=dt.date.today())
    with col2:
        to_station = st.selectbox(
            "গন্তব্য স্টেশন (To)",
            options=station_options,
            index=default_to_index,
        )
        selected_time = st.time_input("নির্ধারিত সময়", value=dt.time(7, 30))

    submitted = st.form_submit_button(
        "পূর্বাভাস দেখুন",
        type="primary",
        width="stretch",
    )


def format_duration_bn(minutes: float) -> str:
    """Format delay minutes into a clear Bengali duration string."""
    rounded = round(minutes, 1)
    if rounded < 60:
        return f"{rounded:.1f} মিনিট"
    hours = int(rounded // 60)
    rem_minutes = rounded - (hours * 60)
    return f"{rounded:.1f} মিনিট (প্রায় {hours} ঘণ্টা {rem_minutes:.0f} মিনিট)"


def format_direction_bn(direction: str) -> str:
    """Format route direction label in Bengali."""
    if direction == "Dhaka-Rajshahi":
        return "ঢাকা → রাজশাহী দিক"
    return "রাজশাহী → ঢাকা দিক"


if submitted:
    if from_station == to_station:
        st.warning(
            "যাত্রা শুরুর স্টেশন এবং গন্তব্য স্টেশন একই হতে পারে না। "
            "অনুগ্রহ করে ভিন্ন দুটি স্টেশন নির্বাচন করুন।"
        )
    elif not is_model_ready:
        st.error("মডেল ফাইল না থাকায় পূর্বাভাস দেওয়া সম্ভব হচ্ছে না। অনুগ্রহ করে আগে `src/train.py` চালান।")
    else:
        date_str = selected_date.strftime("%Y-%m-%d")
        time_str = selected_time.strftime("%H:%M")
        try:
            result = predict_delay(
                train_name=selected_train,
                from_station=from_station,
                to_station=to_station,
                date_str=date_str,
                time_str=time_str,
            )

            predicted_minutes = float(result["predicted_delay_min"])
            distance_km = float(result["distance_km"])
            stations_crossed = int(result["stations_crossed"])
            signals_count = int(result["signals_count"])
            direction_bn = format_direction_bn(str(result["direction"]))
            duration_text = format_duration_bn(predicted_minutes)

            st.subheader("📊 রুটের তথ্য ও পূর্বাভাসের ফলাফল")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("দূরত্ব", f"{distance_km:g} কিমি")
            m2.metric("মাঝের স্টেশন", f"{stations_crossed} টি")
            m3.metric("সিগন্যাল সংখ্যা", f"{signals_count} টি")
            m4.metric("আনুমানিক দেরি", f"{predicted_minutes:.1f} মি.")

            if predicted_minutes < 10:
                st.success(f"চূড়ান্ত আনুমানিক দেরি: **{duration_text}** — তুলনামূলক কম বিলম্বের সম্ভাবনা।")
            elif predicted_minutes < 30:
                st.info(f"চূড়ান্ত আনুমানিক দেরি: **{duration_text}** — মাঝারি বিলম্ব হতে পারে।")
            else:
                st.warning(f"চূড়ান্ত আনুমানিক দেরি: **{duration_text}** — উল্লেখযোগ্য বিলম্বের সম্ভাবনা রয়েছে।")

            st.markdown(
                f"- **ট্রেন:** {result['train_name']}\n"
                f"- **রুট:** {result['from_station']} → {result['to_station']} ({direction_bn})\n"
                f"- **দূরত্ব:** {distance_km:g} কিমি\n"
                f"- **মাঝের স্টেশন:** {stations_crossed} টি\n"
                f"- **সিগন্যাল সংখ্যা:** {signals_count} টি\n"
                f"- **তারিখ ও সময়:** {date_str}, {time_str}"
            )
        except Exception as exc:
            st.error(f"পূর্বাভাস তৈরিতে সমস্যা হয়েছে: {exc}")

feature_plot_path = PROJECT_ROOT / "models" / "feature_importance.png"
if feature_plot_path.exists():
    with st.expander("মডেলের Feature Importance গ্রাফ দেখুন"):
        st.image(str(feature_plot_path), width="stretch")
