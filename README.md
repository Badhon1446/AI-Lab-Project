# ঢাকা–রাজশাহী ট্রেন ডিলে প্রেডিকশন (Train Delay Prediction)

ঢাকা–রাজশাহী রেল রুটের ট্রেনগুলোর সম্ভাব্য বিলম্ব (মিনিটে) পূর্বানুমান করার জন্য তৈরি একটি মেশিন লার্নিং প্রজেক্ট (University AI Course Lab Project)।

## প্রজেক্টের বর্ণনা

এই প্রজেক্টে সময়সূচি, স্টেশনের ক্রম এবং দিন-মাসভিত্তিক ফিচার ব্যবহার করে কোনো নির্দিষ্ট ট্রেন ও স্টেশনে কত মিনিট ডিলে হতে পারে তা প্রেডিক্ট করা হয়।

### ফোল্ডার ও ফাইল স্ট্রাকচার

```text
train_delay/
├── data/
│   └── train_delay.csv          # ট্রেনিং ডেটাসেট (synthetic)
├── models/
│   ├── delay_model.pkl          # সেরা ট্রেইন করা ML মডেল
│   ├── categories.pkl           # ট্রেন ও স্টেশনের সংরক্ষিত ক্যাটাগরি তালিকা
│   └── feature_importance.png   # সেরা মডেলের Feature Importance গ্রাফ
├── notebooks/                   # এক্সপ্লোরেটরি নোটবুকের জন্য ফোল্ডার
├── src/
│   ├── preprocess.py            # ডেটা ক্লিনিং, ভ্যালিডেশন, ডুপ্লিকেট অপসারণ ও ফিচার তৈরি
│   ├── train.py                 # ৮০/২০ স্প্লিট, Baseline ও ৩টি ML মডেল ট্রেনিং ও মূল্যায়ন
│   └── predict.py               # সেভ করা মডেল দিয়ে প্রেডিকশন (`predict_delay`)
├── app.py                       # বাংলায় Streamlit ওয়েব UI
├── requirements.txt             # প্রয়োজনীয় Python প্যাকেজ তালিকা
└── README.md
```

### পাইপলাইন ও মডেলসমূহ
- **শেয়ার্ড প্রিপ্রসেসিং (`src/preprocess.py`):** `preprocess_data()` ফাংশনটি ট্রেনিং ও প্রেডিকশন উভয় ক্ষেত্রেই একইভাবে ব্যবহৃত হয় যাতে ফিচারের নাম, অর্ডার ও `category` টাইপ (`train_name`, `station`) হুবহু এক থাকে।
- **তুলনা করা মডেল (`src/train.py`):**
  1. `Baseline (Train Mean)` — ট্রেনভিত্তিক গড় ডিলে
  2. `LinearRegression`
  3. `RandomForest` (`RandomForestRegressor`)
  4. `XGBoost` (`XGBRegressor`, `enable_categorical=True`)
- **মূল্যায়ন মেট্রিক্স:** `MAE`, `RMSE` এবং `R²`।

---

## কীভাবে চালাতে হয়

### ১. প্রজেক্ট ফোল্ডারে প্রবেশ ও Virtual Environment সক্রিয় করা

```powershell
cd train_delay
.\venv\Scripts\Activate.ps1
```

*(নতুন পরিবেশে প্যাকেজ ইনস্টল করতে চাইলে `.\venv\Scripts\python.exe -m pip install -r requirements.txt` চালান।)*

### ২. মডেল ট্রেনিং ও মূল্যায়ন

```powershell
.\venv\Scripts\python.exe src\train.py
```

এটি `data/train_delay.csv` লোড করে ৮০/২০ train-test split-এ সব মডেল মূল্যায়ন করবে, কনসোলে মেট্রিক্স টেবিল প্রিন্ট করবে এবং `models/` ফোল্ডারে `delay_model.pkl`, `categories.pkl` ও `feature_importance.png` সেভ করবে।

*(ভিন্ন CSV ব্যবহার করতে চাইলে `--data path\to\file.csv` পাস করুন।)*

### ৩. Python থেকে প্রেডিকশন টেস্ট

```powershell
.\venv\Scripts\python.exe -c "from src.predict import predict_delay; print(predict_delay('Banalata Express', 'Rajshahi', '18:30', '2026-06-15'))"
```

### ৪. Streamlit ওয়েব অ্যাপ চালানো

```powershell
.\venv\Scripts\streamlit.exe run app.py
```

ব্রাউজারে অ্যাপ খুলে গেলে ট্রেন, স্টেশন, তারিখ ও নির্ধারিত সময় নির্বাচন করে **"পূর্বাভাস দেখুন"** বাটনে ক্লিক করলে বাংলায় সম্ভাব্য ডিলের পূর্বাভাস দেখা যাবে।

---

## Limitations (সীমাবদ্ধতা)

- **Synthetic ডেটা:** এই প্রজেক্টের ডেটাসেট (`data/train_delay.csv`) **সম্পূর্ণ synthetic (কৃত্রিমভাবে তৈরি)** — বাংলাদেশ রেলওয়ের প্রকৃত ঐতিহাসিক বা রিয়েল-টাইম অপারেশনাল ডেটা নয়। ফলে মডেলের প্রেডিকশন কেবল তৈরি করা প্যাটার্নের ওপর ভিত্তি করে কাজ করে।
- **বাহ্যিক ও তাৎক্ষণিক ফ্যাক্টরের অনুপস্থিতি:** আবহাওয়া (ভারী বৃষ্টি, ঘন কুয়াশা), সিগন্যালিং বা ইঞ্জিন ত্রুটি, ক্রসিং বিলম্ব, রেললাইন রক্ষণাবেক্ষণ বা বিশেষ ছুটির দিনের অতিরিক্ত যাত্রীর চাপের মতো বাস্তব কারণগুলো ডেটা ও মডেলে অন্তর্ভুক্ত নেই।
- **একাডেমিক ব্যবহারের জন্য সীমাবদ্ধ:** এটি মূলত University AI Course Lab Project হিসেবে শেখা ও ডেমোনস্ট্রেশনের উদ্দেশ্যে নির্মিত; প্রকৃত যাত্রার সময়সূচি বা সিদ্ধান্ত গ্রহণের জন্য ব্যবহারযোগ্য নয়।
