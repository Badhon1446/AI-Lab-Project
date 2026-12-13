# ঢাকা–রাজশাহী ট্রেন Arrival Delay Prediction

University AI Course Lab Project। ব্যবহারকারী **ট্রেন, দিক, তারিখ ও station** দিলে মডেল ওই station-এ ট্রেনের **arrival delay (মিনিট)** predict করে, সাথে নির্ধারিত ও সম্ভাব্য arrival সময় দেখায়।

> **Timetable আসল (TrainJatri, third-party), কিন্তু delay সম্পূর্ণ simulated।** এটা Bangladesh Railway-র আসল delay data নয়।

## নতুন problem design

- পুরনো "from station → to station" ধারণা বাদ। ট্রেনের delay origin থেকে জমে, যাত্রী কোথায় উঠল তাতে বদলায় না।
- ৪টা ট্রেন (Banalata, Silkcity, Dhumketu, Padma), দুই দিক, `service_date` ২০২৫-০৪-০১ থেকে ২০২৬-১১-৩০।
- `service_date` = ট্রেন origin থেকে যেদিন ছাড়ে। Off day, day-of-week, ছুটি/Eid এ দিয়ে; রাত/fog/ঘণ্টা প্রতিটা station-এর **আসল ঘড়ির সময়** দিয়ে (মধ্যরাত পেরোলে পরের দিন)।
- Off day-তে কোনো run নেই; origin-এ কোনো row নেই; target `arrival_delay_min ≥ 0`।
- Input: আসল timetable + আসল ছুটি + আসল ঐতিহাসিক আবহাওয়া (Open-Meteo)। Target: simulated delay।
- ভবিষ্যৎ তারিখের আবহাওয়া অজানা, তাই মৌসুমি ডিফল্ট ব্যবহার হয়; app-এ ব্যবহারকারী fog স্তর (নেই/হালকা/ঘন) নিজে বাছতে পারেন।

## Folder structure

```text
AI-Lab-Project/
├── data/
│   ├── timetable.csv        # আসল timetable (TrainJatri)
│   ├── stations.csv         # ১৬টা station: km, signal (assumption), recovery/fog flag
│   ├── holidays.csv         # ২০২৫–২০২৬ ছুটি ও Eid
│   ├── weather_hourly.csv   # Open-Meteo আবহাওয়া (cache)
│   └── train_delay.csv      # Simulated dataset (৩৮,১০৬ row, ৪,১৭৬ run)
├── docs/
│   ├── data_dictionary.md           # প্রতিটা column: real না simulated
│   └── assumptions_and_sources.md   # সব source ও assumption
├── models/                  # delay_model.pkl, categories.pkl, feature_importance.png
├── reports/                 # validation ও residual graph
├── src/
│   ├── fetch_weather.py     # Open-Meteo থেকে আবহাওয়া নামানো ও fog proxy
│   ├── generate_data.py     # Timetable-ভিত্তিক delay simulation (CONFIG block)
│   ├── validate_data.py     # ডেটা validation + calibration check + graph
│   ├── preprocess.py        # শেয়ার্ড feature engineering (train ও predict একই)
│   ├── train.py             # GroupKFold CV + holdout + মডেল তুলনা
│   └── predict.py           # predict_arrival_delay(...)
├── app.py                   # বাংলা Streamlit UI
├── check_model.py
└── requirements.txt
```

## চালানোর ধাপ

```bash
pip install -r requirements.txt
python src/generate_data.py     # (ঐচ্ছিক) dataset আবার তৈরি, seed=42
python src/validate_data.py     # calibration ও domain check; ব্যর্থ হলে non-zero exit
python src/train.py             # মডেল train ও মূল্যায়ন
streamlit run app.py            # ওয়েব অ্যাপ
```

Python থেকে প্রেডিকশন:

```python
from src.predict import predict_arrival_delay
predict_arrival_delay("Silkcity Express", "Dhaka-Rajshahi", "2026-01-15", "Rajshahi", fog_override="dense")
```

`fog_override`: `None` (স্বয়ংক্রিয়), `"none"`, `"light"`, `"dense"`।

> **সতর্কতা:** `models/delay_model.pkl` নির্দিষ্ট scikit-learn version-এ তৈরি। অন্য মেশিনে load না হলে `python src/train.py` আবার চালান।

## মূল্যায়ন পদ্ধতি

- Dev set: `service_date < 2026-10-01`; **5-fold GroupKFold** (ISO সপ্তাহ অনুযায়ী group, তাই একই সপ্তাহ train ও test-এ ভাগ হয় না)।
- আলাদা **holdout**: ২০২৬-১০-০১ থেকে ২০২৬-১১-৩০, tuning-এ ব্যবহার হয়নি।
- Baseline: (ক) সবসময় ০ মিনিট, (খ) train+station-ভিত্তিক গড়। মডেল: LinearRegression, RandomForest, XGBoost।
- Metric: MAE, RMSE, R²; সাথে BR-এর ৩০ মিনিটের "late" সংজ্ঞায় precision/recall।

### ফলাফল (RMSE ও R², `python src/train.py`)

| Model | CV RMSE | CV R² | Holdout RMSE | Holdout R² |
|---|---|---|---|---|
| Baseline (Always 0) | 13.997 | -0.875 | 13.029 | -0.843 |
| Baseline (Train+Station Mean) | 9.493 | 0.138 | 9.208 | 0.080 |
| LinearRegression | 8.144 | 0.365 | 8.720 | 0.175 |
| **RandomForest (নির্বাচিত)** | **7.220** | **0.501** | **8.564** | **0.204** |
| XGBoost | 7.230 | 0.500 | 8.985 | 0.124 |

MAE (CV): Baseline-0 ৯.৫৬ → Train+Station Mean ৫.৩৭ → RandomForest ৩.৮৬। Holdout MAE: ৮.৮১ → ৪.৯১ → ৪.২১।

**ব্যাখ্যা:**
- মডেল baseline-এর চেয়ে ভালো, কিন্তু holdout-এ R² (০.২০) CV-এর (০.৫০) চেয়ে অনেক কম। Holdout (অক্টোবর–নভেম্বর) মূলত স্বাভাবিক মাস, কুয়াশা কম, তাই delay-র বৈচিত্র্য কম এবং ৩০ মিনিটের বেশি late-এর সংখ্যাও কম; এ কারণে holdout-এ late-recall মাত্র ~০.১০।
- RandomForest ও XGBoost CV-তে প্রায় সমান; RandomForest সামান্য এগিয়ে।
- কুয়াশার মৌসুমে (Nov–Jan) R² ০.৬৬, স্বাভাবিক মাসে ০.২৩ — কুয়াশার নিয়মটা মডেল ভালো ধরেছে।
- Feature importance-এর শীর্ষে `weather_fog_proxy`, `weather_temp_c`, `scheduled_arr_hour`, `km_from_origin`, `days_to_nearest_eid`। Recovery zone-এর feature শীর্ষ ১৫-এ নেই — অর্থাৎ মডেল এই নিয়মটা তুলনামূলক দুর্বলভাবে ধরছে।

## Limitations (সীমাবদ্ধতা)

- **Timetable আসল (third-party source), কিন্তু delay সম্পূর্ণ simulated।** এটা বাংলাদেশ রেলওয়ের আসল delay data নয়।
- **Model আসলে simulation-এর নিয়ম শিখছে।** তাই R² আসল delay-র প্রমাণ নয়; আসল ট্রেনের delay predict করার সক্ষমতা এখানে যাচাই হয়নি।
- Timetable ২০২৫-০৪ থেকে ২০২৬-১১ অপরিবর্তিত ধরা হয়েছে; TrainJatri অফিসিয়াল নয়, BR e-ticket-এর সাথে মিলিয়ে দেখা উচিত।
- Station-এর km প্রায় সবই `approx`; signal সংখ্যা, single-line ও recovery zone অনুমান।
- `crossing_pressure` শুধু এই ৪টা ট্রেন থেকে হিসাব; লোকাল, মালবাহী ও অন্য intercity ট্রেন নেই।
- ২০২৬-১১-৩০-এর পরের তারিখে ছুটি/Eid-এর তথ্য নেই এবং আবহাওয়া মৌসুমি ডিফল্ট; ফলাফল extrapolation।
- দিনের প্রভাব (×০.৯২ / ×১.০৭) field observation-ভিত্তিক অনুমান।
- একাডেমিক demo; প্রকৃত যাত্রার সিদ্ধান্তের জন্য ব্যবহারযোগ্য নয়।

বিস্তারিত: [`docs/data_dictionary.md`](docs/data_dictionary.md), [`docs/assumptions_and_sources.md`](docs/assumptions_and_sources.md)।
