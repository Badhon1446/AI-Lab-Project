# Data Dictionary

প্রতিটা column আসল (real) তথ্য, derived, নাকি simulated — সেটা `উৎস` কলামে লেখা।

- **Real** = বাইরের source থেকে নেওয়া (TrainJatri, Open-Meteo, holiday তালিকা)।
- **Assumption** = নির্ভরযোগ্য source পাওয়া যায়নি, আনুমানিক মান ধরা হয়েছে।
- **Simulated** = `src/generate_data.py` দিয়ে তৈরি কৃত্রিম মান।

## 1. `data/timetable.csv` (ট্রেনের সময়সূচি)

| Column | অর্থ | উৎস |
|---|---|---|
| train_name | ট্রেনের নাম (Banalata / Silkcity / Dhumketu / Padma Express) | Real |
| train_no | ট্রেনের নম্বর (দিক অনুযায়ী আলাদা) | Real |
| direction | `Dhaka-Rajshahi` বা `Rajshahi-Dhaka` | Real |
| stop_order | Origin = 1, তারপর ক্রমানুসারে | Derived |
| station | Station-এর নাম | Real |
| scheduled_arr | নির্ধারিত arrival (HH:MM); origin-এ ফাঁকা | Real |
| scheduled_dep | নির্ধারিত departure (HH:MM); শেষ station-এ ফাঁকা | Real |
| scheduled_halt_min | নির্ধারিত halt (মিনিট) | Derived |
| min_from_origin | Origin ছাড়ার পর কত মিনিটে arrival (মধ্যরাত পেরোলেও ক্রমবর্ধমান) | Derived |
| off_day | সাপ্তাহিক বন্ধের দিন | Real |
| source_url | যে TrainJatri page থেকে নেওয়া | Real |
| retrieved_on | কবে নামানো হয়েছে | Real |
| source_quality | `verified` / `assumed_mirror` (এই ডেটায় সব `verified`) | — |

## 2. `data/stations.csv` (station তথ্য)

| Column | অর্থ | উৎস |
|---|---|---|
| station | Station-এর নাম | Real |
| order | Dhaka থেকে ক্রম (১–১৬) | Derived |
| km_from_dhaka | Dhaka থেকে দূরত্ব (কিমি) | Dhaka = `exact`, বাকি সব `approx` |
| km_quality | `exact` / `approx` | — |
| signals_to_next | পরের station পর্যন্ত signal সংখ্যা | **Assumption** |
| is_single_line_section | Single-line অংশ কিনা (0/1) | **Assumption** |
| is_recovery_zone | Recovery zone (Ullapara–Ishwardi Bypass) কিনা | **Assumption** |
| is_fog_region | Fog-প্রবণ অংশ (SH M Monsur Ali থেকে Rajshahi) | **Assumption** |
| lat, lon | স্থানাঙ্ক (আবহাওয়ার hub বাছাইয়ের জন্য) | আনুমানিক |
| weather_hub | কোন hub-এর আবহাওয়া ব্যবহার হবে | Derived |

## 3. `data/holidays.csv`

| Column | অর্থ |
|---|---|
| date | তারিখ |
| holiday_name | ছুটির নাম |
| holiday_type | `eid` বা `public` |
| is_eid_day | মূল Eid দিন হলে 1 |
| source_url | যে source থেকে নেওয়া (সব source-এর মান সমান নয়, `assumptions_and_sources.md` দেখুন) |

## 4. `data/weather_hourly.csv` (Open-Meteo ঐতিহাসিক আবহাওয়া, cache করা)

| Column | অর্থ | উৎস |
|---|---|---|
| hub | Dhaka / Tangail / Sirajganj / Ishwardi / Rajshahi | Real |
| lat, lon | hub-এর স্থানাঙ্ক | Real |
| time | ঘণ্টা (স্থানীয় সময়) | Real |
| temperature_2m, relative_humidity_2m, dew_point_2m, precipitation, wind_speed_10m | আবহাওয়ার মান | Real |
| visibility | Visibility (বেশিরভাগ ফাঁকা) | Real (অনুপস্থিত থাকলে ফাঁকা) |
| fog_proxy | 0–1 স্কেলের কুয়াশার অনুমান (dew-point spread, humidity, ঠান্ডা, কম বাতাস, বৃষ্টি নেই) | **Derived / Assumption** |

## 5. `data/train_delay.csv` (simulated dataset)

প্রতি সারি = একটা run-এর একটা stop-এর arrival। Origin-এ কোনো সারি নেই; off day-তে কোনো run নেই।

| Column | অর্থ | Model input? |
|---|---|---|
| run_id | একটা run-এর পরিচয় | না |
| train_name, train_no, direction | ট্রেন ও দিক | train_name, direction হ্যাঁ |
| service_date | Origin থেকে ছাড়ার তারিখ | month, day_of_week ইত্যাদির উৎস |
| stop_order, station | Stop-এর ক্রম ও নাম | হ্যাঁ |
| scheduled_arr | নির্ধারিত arrival (Real) | ঘণ্টার উৎস |
| actual_clock_arr_dt | সম্ভাব্য আসল ঘড়ির সময় (Simulated) | না |
| **arrival_delay_min** | **Target: arrival delay (মিনিট), ০ বা বেশি (Simulated)** | Target |
| delay_from_departure | দেরিতে ছাড়ার অংশ | না (শুধু বিশ্লেষণ) |
| delay_from_signals | Signal অপেক্ষার অংশ | না |
| delay_from_crossing | Crossing অপেক্ষার অংশ | না |
| delay_from_halt | Halt বেড়ে যাওয়ার অংশ | না |
| delay_from_fog | কুয়াশার অংশ | না |
| recovery_minutes | Recovery zone-এ কমা সময় | না |
| incident_minutes | বিরল incident-এর অংশ | না |

শেষ ৭টা column prediction-এর সময় জানা থাকে না, তাই model-এর input নয়।

## 6. Model-এর input feature (`src/preprocess.py` → `FEATURE_COLUMNS`)

| Feature | অর্থ |
|---|---|
| train_name, direction, station | ক্যাটাগরি |
| stop_order | কত নম্বর stop |
| km_from_origin | Origin থেকে দূরত্ব (km আনুমানিক) |
| scheduled_min_from_origin | নির্ধারিত যাত্রাসময় (মিনিট) |
| scheduled_halt_min | নির্ধারিত halt |
| cumulative_signals | Origin থেকে এ পর্যন্ত signal সংখ্যা (assumption) |
| scheduled_arr_hour | Arrival-এর আসল ঘড়ির ঘণ্টা |
| is_night | রাত/ভোর কিনা (আসল ঘড়ির সময় দিয়ে) |
| month, day_of_week | `service_date` থেকে |
| is_high_demand_day | বৃহস্পতি/শুক্র/শনি |
| is_holiday, days_to_nearest_eid | `holidays.csv` থেকে |
| is_fog_region | Fog অঞ্চলে কিনা |
| km_in_recovery_zone_so_far | Recovery zone-এ এ পর্যন্ত কত কিমি |
| crossing_pressure | ±৬০ মিনিটে উল্টো দিকের আরও কয়টা নির্ধারিত ট্রেন আসছে |
| weather_fog_proxy, weather_temp_c, weather_humidity, weather_wind_kmh, weather_precip_mm | আবহাওয়া (ঐতিহাসিক, না থাকলে মৌসুমি ডিফল্ট বা ব্যবহারকারীর fog স্তর) |
