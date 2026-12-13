# Assumptions ও Sources

প্রতিটা সংখ্যা আসলে source-ভিত্তিক নাকি অনুমান — তা এখানে আলাদা করে লেখা। Simulation-এর সব মান `src/generate_data.py`-এর CONFIG block-এ নামসহ আছে এবং পরিবর্তনযোগ্য।

## ১. Source-ভিত্তিক তথ্য

| তথ্য | Source | তারিখ |
|---|---|---|
| ট্রেনের stop ও সময় | TrainJatri (`https://www.trainjatri.com/trains/<ট্রেনের-নাম>`) | retrieved 2026-12-13 |
| ঐতিহাসিক আবহাওয়া | Open-Meteo Historical Weather API (`https://archive-api.open-meteo.com/v1/archive`), ৫টা hub, ২০২৫-০৪-০১ থেকে ২০২৬-১১-৩০ | `src/fetch_weather.py` দিয়ে নামানো, `data/weather_hourly.csv`-এ cache |
| ছুটি ও Eid | `data/holidays.csv`-এর `source_url` column (bb.org.bd, publicholidays.bd, scribd.com) | — |

**সতর্কতা:**
- TrainJatri **third-party**, অফিসিয়াল নয়। চূড়ান্ত ব্যবহারের আগে Bangladesh Railway e-ticket-এর সাথে মিলিয়ে দেখা উচিত।
- Holiday তালিকার কিছু source (যেমন scribd.com) অফিসিয়াল নয়; Eid-এর তারিখ চাঁদ দেখার ওপর নির্ভর করে, তাই এগুলোও যাচাই করা ভালো।
- একটা পুরনো (২০২৩) blog-এ Banalata Rajshahi থেকে ১৭:০০ লেখা আছে, কিন্তু TrainJatri-তে ০৭:০০। এই প্রজেক্টে TrainJatri-র ০৭:০০ ব্যবহার হয়েছে; অমিলটা এখানে নথিবদ্ধ।
- Timetable ২০২৫-০৪-০১ থেকে ২০২৬-১১-৩০ পর্যন্ত **অপরিবর্তিত** ধরা হয়েছে (assumption)।
- নতুন Jamuna rail bridge ২০২৫-এর মার্চে double track হিসেবে চালু হয়েছে ধরা হয়েছে; bridge পার হওয়ার সময় (৩–৫ মিনিট) timetable-এ ধরা আছে, তাই এটা delay-র উৎস নয়।

## ২. Station তথ্য

- `km_from_dhaka`: শুধু Dhaka `exact`; বাকি ১৫টা station `approx` (`km_quality` column)। নির্ভরযোগ্য source দিয়ে এগুলো যাচাই করা বাকি।
- `signals_to_next`, `is_single_line_section`, `is_recovery_zone`, `is_fog_region`: সবই **assumption**, কোনো অফিসিয়াল source নেই।
- Recovery zone: Ullapara → Ishwardi Bypass (প্রায় ৫২ কিমি)। এই অংশে signal ও halt কম, ট্রেন দ্রুত চলে — এটা একটা ডোমেইন-অনুমান।

## ৩. Simulation CONFIG (সব **assumption**)

| উপাদান | মূল কনস্ট্যান্ট (`generate_data.py`) |
|---|---|
| Seed, সময়কাল | `DEFAULT_SEED=42`, `2025-04-01` থেকে `2026-11-30` |
| দেরিতে ছাড়া | Gamma shape 0.95, scale 1.6; ৪.৫% run-এ late rake (২০–৩৮ মিনিট) |
| Banalata | Departure scale 7.5; ১১% run-এ turnaround delay (১৪–২৪ মিনিট); signal ×0.68, crossing ×0.65, halt ×0.35 |
| Signal | প্রতি signal ০.০৮ মিনিট |
| Crossing | Base ০.১২ মিনিট, প্রতি opposite train-এ +০.৬৫ মিনিট |
| Halt overrun | ০.১২ × নির্ধারিত halt |
| Peak hour | ০৭:০০–১০:৫৯ ও ১৬:০০–২১:৫৯, ×১.২২ |
| দিনের প্রভাব | বৃহস্পতি/শুক্র/শনি ×০.৯২; রবি–বুধ ×১.০৭ — **field observation, source-ভিত্তিক নয়** |
| ছুটি/Eid | ছুটিতে ×১.১৮; Eid-এর ±৫ দিনে সর্বোচ্চ +৩২% |
| Fog মৌসুম | Nov ০.৫৫, Dec/Jan ১.০, Feb ০.৩ |
| Fog প্রভাব (প্রতি কিমি) | Jamuna-র পশ্চিমে ০.৯২, bridge-এর কাছে ০.৪৮, Dhaka–Tangail ০.০৮ |
| Recovery | Gross recovery ফ্র্যাকশন ০.৬৩–০.৭৩, cap ২৪–৩৩ মিনিট (গড় ২৯), zone-এর ভেতরে friction ×০.২৮, fog-এ সর্বোচ্চ ২৪% কম |
| Incident | ০.৭% run-এ +৩০–১২০ মিনিট |

> আসল Bangladesh Railway-র কোনো delay statistic ব্যবহার করা হয়নি। এই সংখ্যাগুলো ডোমেইন-ধারণা অনুযায়ী ঠিক করা এবং ক্যালিব্রেশন লক্ষ্য পূরণ হওয়া পর্যন্ত বদলানো হয়েছে।

## ৪. Calibration লক্ষ্য ও ফল (`python src/validate_data.py`)

| লক্ষ্য | ফল |
|---|---|
| Banalata: median ৫–১০, p95 ~২০ | median ৫.৭৫, p95 ১৪.২০ |
| অন্য ৩ ট্রেন, Apr–Oct, শুক্র/শনি: median ৮–১০, p95 ~২০ | median ৯.৭০, p95 ১৯.৪১ |
| অন্য ৩ ট্রেন, Apr–Oct, রবি–বুধ: median ১১–১৫, p95 ~২০–৩২ | median ১১.০০, p95 ২৩.৯৬ |
| Dec/Jan রাত: median ৩০–৪০, p95 ~৯০ | median ৩৩.৬০, p95 ৯০.৫০ |
| Recovery (entry delay ৩০–৫০ মিনিট) ~২০–২৫ মিনিট কমে | Dhaka→Rajshahi ২০.০৮; Rajshahi→Dhaka ২০.৫৩ |

## ৫. Crossing pressure-এর সীমাবদ্ধতা

`crossing_pressure` শুধু এই ৪টা ট্রেনের timetable থেকে হিসাব করা। লোকাল ট্রেন, মালবাহী ট্রেন ও অন্য intercity ট্রেন এতে নেই।
