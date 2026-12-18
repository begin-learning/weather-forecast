# 🌦️ Weather Forecast (weather-forecast)

> 🇨🇳 中文文档见 [README.zh.md](README.zh.md)。

A tiny, self-contained daily weather forecasting project for **Liyang (溧阳, Jiangsu, China)**.
It's a personal "let's see if I can predict the weather" playground — no fancy
infrastructure, just LightGBM models, a bit of feature engineering, and a daily
automated page on GitHub Pages.

It trains four independent models:

- **`tmax` / `tmin`** — daily max / min temperature (regression)
- **`rain`** — rain or no rain (binary)
- **`weather`** — 5-class condition: clear, cloudy, light rain, heavy rain, snow

Features mix **temporal** signals (lags, rolling stats, differences, seasonal sin/cos)
with **spatial-gradient** signals from a few neighbouring cities, which help capture
regional patterns.

## ✨ What's inside

- **Four models**, each with its own hyperparameters (tmax and tmin are fully
  separated, so you can tune them independently).
- **Temporal features**: lags (1/2/3/7 d), rolling mean/max/min/std (3/7 d),
  first-differences, day-of-year seasonal sin/cos.
- **Spatial features**: per-neighbour gradients for pressure, humidity, cloud
  cover and temperature (`<var>_diff_<suffix>`), plus lagged neighbour precipitation.
- **Gap-filling data download** from the free [Open-Meteo](https://open-meteo.com/)
  archive + forecast APIs for the main city and its neighbours.
- **Timestamped JSON reports** in `./reports` (full parameters, metrics, weather
  confusion matrix and classification report). The terminal only shows a short summary.
- **Prediction scripts**: tomorrow's forecast, or back-test any date against reality.
- **Daily automation**: a GitHub Action fetches fresh data, regenerates a clean
  HTML page (today + tomorrow), and publishes it to GitHub Pages.

## 📁 Project structure

```
.
├── config.py              # all tunable parameters (paths, hyperparameters, thresholds)
├── features.py            # feature engineering + weather class definitions
├── train.py               # training entry point (command line)
├── report.py              # report collection + terminal table rendering
├── fetch_historical.py    # download / gap-fill city data, rebuild the main CSV
├── generate_page.py       # build the GitHub Pages HTML (today + tomorrow)
├── predict/
│   ├── tomorrow.py        # predict tomorrow (auto-fills recent data)
│   └── for_date.py        # predict + compare a specific date
├── data/
│   ├── liyang_daily.csv   # main dataset (Liyang + neighbour gradients)
│   └── cities/            # per-city raw CSVs (liyang, nanjing, xuancheng, wuxi)
├── models/                # saved LightGBM models + thresholds
├── reports/               # timestamped JSON training reports
├── docs/                  # GitHub Pages output (index.html)
├── LICENSE                # MIT license
└── .github/workflows/     # daily auto-update + Pages deployment
```

## 🚀 Quick start

Requires Python ≥ 3.12. We use a plain `venv` (no extra tooling needed).

```bash
# 0. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 1. Install dependencies
pip install lightgbm numpy pandas requests scikit-learn

# 2. Fetch historical data (incremental; only missing dates are downloaded)
python fetch_historical.py --start 1960-01-01

# 3. Train all models
python train.py all

# 4. Predict
python predict/tomorrow.py
python predict/for_date.py 2025-11-01
```

## 📥 Fetching data

`fetch_historical.py` pulls daily observations from Open-Meteo and stores one CSV per
city under `data/cities/`. It's **gap-filling**: existing dates are read back from the
CSV and only the missing ranges are requested, so re-runs are cheap.

```bash
# all cities, from 1960 to today
python fetch_historical.py --start 1960-01-01

# a specific range / set of cities
python fetch_historical.py --start 2015-01-01 --end 2025-12-31 \
    --cities nanjing wuxi
```

Neighbouring cities currently configured:

| City | Role | Suffix |
| --- | --- | --- |
| `liyang` | Main target | (main) |
| `nanjing` | Neighbour | `nj` |
| `xuancheng` | Neighbour | `xc` |
| `wuxi` | Neighbour | `wx` |

Add a city by adding an entry to `CITIES` in `fetch_historical.py`; gradient columns
are generated automatically.

## 🎓 Training

```bash
python train.py all        # tmax, tmin, rain, weather
python train.py weather    # only the weather model
python train.py tmax tmin  # only temperature models
```

Models are saved to `models/`:

- `lgbm_tmax.txt`, `lgbm_tmin.txt` — temperature regression
- `lgbm_rain.txt` — rain binary classifier
- `lgbm_weather.txt` — weather multiclass classifier
- `thresholds.json` — optimal rain probability threshold
- `weather_classes.json` — class label order

### Terminal output

Short and coloured (red → yellow → green → blue score badges). The full details go to
the JSON report:

```
更详细的报告已存入：
  ./reports/20261218_192300.json
```

### Report format

Each run writes `reports/YYYYMMDD_HHMMSS.json`:

```json
{
  "time": "2026-12-18 19:23:00",
  "parameter": { "data_path": "...", "temperature": {...}, "rain": {...}, "weather": {...} },
  "result": {
    "tmax": { "best_iteration": 502, "mae_model": 1.9642 },
    "tmin": { "...": "..." },
    "rain": { "threshold": 0.3238, "auc": 0.822 },
    "weather": {
      "accuracy": 0.5474,
      "macro_f1": 0.4688,
      "weighted_f1": 0.5414,
      "confusion_matrix": { "labels": ["晴", "多云", "小雨", "大雨", "雪"], "matrix": [[...]] },
      "classification_report": "..."
    }
  }
}
```

Models that were not trained keep a `null` entry in `result`.

## 🔍 Prediction

### Tomorrow

```bash
python predict/tomorrow.py
```

Fills in recent missing data via the forecast API, then predicts tomorrow's `tmax`,
`tmin`, rain probability and weather class.

### A specific date

```bash
python predict/for_date.py 2025-11-01
```

Predicts the date and prints the prediction next to the actual observed values, with
error / correctness markers. The date must exist in the local data (run
`fetch_historical.py` first for recent dates).

## ⚙️ Configuration

All tunable parameters live in `config.py`:

- **Paths**: `DATA_PATH`, `MODEL_DIR`, `REPORT_DIR`.
- **Data**: `TEST_START`, `EXCLUDE`.
- **Hyperparameters** (fully separated):
  - `TMAX_PARAMS`, `TMAX_NUM_ROUNDS`, `TMAX_EARLY_STOP`
  - `TMIN_PARAMS`, `TMIN_NUM_ROUNDS`, `TMIN_EARLY_STOP`
  - `RAIN_PARAMS`, `RAIN_NUM_ROUNDS`, `RAIN_LABEL_THRESHOLD`
  - `WEATHER_PARAMS`, `WEATHER_NUM_ROUNDS`, `WEATHER_BALANCE_POWER`
- **Scoring thresholds** for the colour badges.

Change a value, re-run `train.py`, done.

## ⚙️ Auto update & GitHub Pages

`.github/workflows/daily.yml` runs every day (UTC cron, manual trigger also available):

1. fetch the latest data,
2. retrain the models,
3. regenerate `docs/index.html` via `generate_page.py`,
4. publish `docs/` to GitHub Pages.

The page is intentionally plain: a small card for **today** and one for **tomorrow**,
showing the predicted condition, temperature and rain chance. To preview locally:

```bash
python generate_page.py     # writes docs/index.html
```

Enable GitHub Pages in the repo settings → *Pages → Build and deployment → Source:
GitHub Actions*.

## 🌐 Results & comparison

These numbers come from a full `python train.py all` run (test set = 2020-01-01 onward).

### Current training results

| Model | Metric | Value |
| --- | --- | --- |
| `tmax` | MAE (°C) | **1.746** |
| `tmin` | MAE (°C) | **1.160** |
| `rain` | AUC | **0.861** |
| `rain` | F1 | **0.778** |
| `weather` | Accuracy | **0.621** |
| `weather` | Macro-F1 | **0.573** |
| `weather` | Weighted-F1 | **0.618** |

### Compared with the standard local baselines

The two baselines below are the classic "do nothing clever" forecasts: **persistence**
(tomorrow = today) and **climatology** (historical same-day average / most-class).
This repo's LightGBM models are compared against them on the same test set.

| Model | tmax MAE | tmin MAE | Rain Accuracy | Weather Accuracy |
| --- | --- | --- | --- | --- |
| **LightGBM (this repo)** | **1.746** | **1.160** | **0.759** | **0.621** |
| Persistence | 2.331 | 1.713 | 0.699 | — |
| Climatology | 3.335 | 2.578 | — | 0.396 |

The trained models beat both baselines on every metric where a baseline exists —
temperature MAE is ~25% better than persistence, and weather accuracy is well above
the most-class share. Rain AUC/F1 and weather Macro/Weighted-F1 have no standard
baseline, so they're reported in the results table above.

> **On public global models:** ECMWF HRES, NOAA GFS, DWD ICON, AROME, GraphCast,
> Pangu-Weather and FengWu are global NWP / AI models. They don't publish city-level
> daily MAE / AUC on this project's Liyang test set, so a direct number-to-number
> comparison isn't meaningful — the table above compares against the local baselines
> that share the exact same test split.

Data-source note: this project uses **Open-Meteo**, which aggregates many national
weather services and model outputs; archive data has ~5–6 days of latency, so recent
days are fetched from the forecast API.

## 📝 Notes

- Data is from the free **Open-Meteo** API.
- The weather class mapping follows WMO weather codes (see `WEATHER_CODE_MAP` in
  `features.py`).
- Terminal colour scoring is a visual aid; the JSON report has the raw metrics.

## 📄 License

Released under the **MIT License**. See [LICENSE](LICENSE).

This is a personal learning project — use it, fork it, hack on it.
