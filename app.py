"""Streamlit web app (Bangla): arrival delay prediction at a station of a Dhaka-Rajshahi train.

Flow: train -> direction -> date -> station (only stops of that train) -> optional fog level.
Timetable is real (TrainJatri); delay is simulated.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (  # noqa: E402
    BR_LATE_THRESHOLD_MINUTES,
    get_available_options,
    get_stops_for_train_direction,
    is_train_off_day,
    predict_arrival_delay,
)

TRAIN_DATA_START = dt.date(2025, 4, 1)
TRAIN_DATA_END = dt.date(2026, 11, 30)

DAY_BN = {
    "Saturday": "শনিবার",
    "Sunday": "রবিবার",
    "Monday": "সোমবার",
    "Tuesday": "মঙ্গলবার",
    "Wednesday": "বুধবার",
    "Thursday": "বৃহস্পতিবার",
    "Friday": "শুক্রবার",
}
DIRECTION_BN = {
    "Dhaka-Rajshahi": "ঢাকা → রাজশাহী",
    "Rajshahi-Dhaka": "রাজশাহী → ঢাকা",
}
FOG_CHOICES = {
    "স্বয়ংক্রিয় (তারিখ অনুযায়ী আবহাওয়া / মৌসুমি ডিফল্ট)": None,
    "কুয়াশা নেই": "none",
    "হালকা কুয়াশা": "light",
    "ঘন কুয়াশা": "dense",
}
WEATHER_SOURCE_BN = {
    "historical_open_meteo": "আসল ঐতিহাসিক আবহাওয়া (Open-Meteo)",
    "seasonal_climatology": "মৌসুমি ডিফল্ট (ওই তারিখের আবহাওয়া অজানা)",
    "manual_override": "ব্যবহারকারীর বেছে নেওয়া কুয়াশা স্তর",
}


@st.cache_data(show_spinner=False)
def cached_stops(train: str, direction: str) -> tuple[list[str], str]:
    return get_stops_for_train_direction(train, direction)


def format_delay_bn(minutes: float) -> str:
    if minutes < 60:
        return f"{minutes:.1f} মিনিট"
    h, m = divmod(int(round(minutes)), 60)
    return f"{minutes:.1f} মিনিট (প্রায় {h} ঘণ্টা {m} মিনিট)"


st.set_page_config(page_title="ট্রেন ডিলে প্রেডিকশন (ঢাকা–রাজশাহী)", page_icon="🚆", layout="centered")
st.title("🚆 ঢাকা–রাজশাহী ট্রেন ডিলে প্রেডিকশন")
st.caption(
    "ট্রেন, দিক, তারিখ ও station বেছে নিন। ওই station-এ ট্রেনটি কত মিনিট দেরিতে "
    "পৌঁছাতে পারে তার পূর্বাভাস দেখুন।"
)

trains, directions, model_ready = get_available_options()
if not model_ready:
    st.warning("ট্রেইন করা মডেল পাওয়া যায়নি। আগে `python src/train.py` চালান।")

# Widgets are outside a form on purpose so the station list updates with train/direction.
c1, c2 = st.columns(2)
with c1:
    train = st.selectbox("ট্রেনের নাম", options=trains)
with c2:
    direction = st.selectbox(
        "দিক", options=directions, format_func=lambda d: DIRECTION_BN.get(d, d)
    )

c3, c4 = st.columns(2)
with c3:
    # service_date = the date the train leaves its ORIGIN station.
    service_date = st.date_input(
        "যাত্রার তারিখ (origin station থেকে ছাড়ার তারিখ)", value=dt.date.today()
    )

stops, off_day_en = cached_stops(train, direction)
with c4:
    station = st.selectbox("Station (যেখানে পৌঁছানোর সময় দেখতে চান)", options=stops)

fog_label = st.radio(
    "কুয়াশার স্তর (ঐচ্ছিক)",
    options=list(FOG_CHOICES.keys()),
    horizontal=False,
    help="ভবিষ্যৎ তারিখের আবহাওয়া জানা নেই, তাই চাইলে নিজে কুয়াশার স্তর বেছে নিতে পারেন।",
)
fog_override = FOG_CHOICES[fog_label]

is_off, off_day_name = is_train_off_day(train, direction, service_date)
if is_off:
    st.warning(
        f"⚠️ {train} এই দিকে প্রতি **{DAY_BN.get(off_day_name, off_day_name)}** বন্ধ থাকে। "
        "নির্বাচিত তারিখে ট্রেনটি চলে না, তাই পূর্বাভাস দেওয়া হবে না।"
    )

if service_date < TRAIN_DATA_START or service_date > TRAIN_DATA_END:
    st.info(
        f"মডেল {TRAIN_DATA_START} থেকে {TRAIN_DATA_END} সময়ের ডেটায় শেখানো হয়েছে। "
        "এর বাইরের তারিখে ফলাফল অনুমান-নির্ভর (extrapolation)।"
    )

if st.button("পূর্বাভাস দেখুন", type="primary", disabled=(is_off or not model_ready), width="stretch"):
    try:
        res = predict_arrival_delay(
            train_name=train,
            direction=direction,
            service_date=service_date,
            station=station,
            fog_override=fog_override,
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"পূর্বাভাস তৈরিতে সমস্যা হয়েছে: {exc}")
    else:
        delay = float(res["predicted_delay_min"])
        st.subheader(f"📍 {res['station']} — {DIRECTION_BN.get(direction, direction)}")

        m1, m2, m3 = st.columns(3)
        m1.metric("নির্ধারিত arrival", res["scheduled_arr_time"])
        m2.metric("সম্ভাব্য delay", f"{delay:.1f} মি.")
        m3.metric("সম্ভাব্য পৌঁছানো", res["estimated_arr_time"])

        text = f"সম্ভাব্য delay: **{format_delay_bn(delay)}**"
        if res["is_br_late"]:
            st.error(
                f"{text} — বাংলাদেশ রেলওয়ের ({BR_LATE_THRESHOLD_MINUTES:.0f} মিনিটের) নিয়মে "
                "**late** ধরা হবে।"
            )
        elif delay >= 10:
            st.warning(f"{text} — late নয়, তবে মাঝারি বিলম্বের সম্ভাবনা আছে।")
        else:
            st.success(f"{text} — তুলনামূলক কম বিলম্বের সম্ভাবনা।")

        if res["scheduled_arr_dt"][:10] != res["service_date"]:
            st.caption(
                f"এই station-এ ট্রেন মধ্যরাতের পর পৌঁছায় (তারিখ: {res['scheduled_arr_dt'][:10]})।"
            )

        with st.expander("বিস্তারিত তথ্য"):
            st.markdown(
                f"- **ট্রেন:** {res['train_name']}\n"
                f"- **Origin থেকে দূরত্ব:** {res['km_from_origin']:g} কিমি (আনুমানিক)\n"
                f"- **Origin থেকে এ পর্যন্ত signal:** {res['cumulative_signals']} টি (অনুমান)\n"
                f"- **Crossing pressure:** {res['crossing_pressure']}\n"
                f"- **Recovery zone-এ এ পর্যন্ত কিমি:** {res['km_in_recovery_zone_so_far']:g}\n"
                f"- **Fog proxy:** {res['weather_fog_proxy']}\n"
                f"- **আবহাওয়ার উৎস:** {WEATHER_SOURCE_BN.get(res['weather_source'], res['weather_source'])}"
            )

st.caption("Timetable আসল (TrainJatri, third-party), delay simulated — বাংলাদেশ রেলওয়ের আসল delay data নয়।")

plot = PROJECT_ROOT / "models" / "feature_importance.png"
if plot.exists():
    with st.expander("মডেলের Feature Importance গ্রাফ"):
        st.image(str(plot), width="stretch")
