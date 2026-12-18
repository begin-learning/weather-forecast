# Weather Forecast (Weather_py)

A small, self-contained daily weather forecasting project for **Liyang (溧阳, Jiangsu, China)**.
It trains LightGBM models to predict the daily **max temperature (`tmax`)**, **min
temperature (`tmin`)**, **rain/no-rain (`rain`)**, and a **5-class weather condition
(`weather`)** — clear, cloudy, light rain, heavy rain, snow — and produces a pair of
prediction scripts for a specific date or tomorrow.

The feature engineering combines temporal features (lags, rolling statistics,
differences, seasonal terms) with **spatial-gradient features** derived from several
neighbouring cities, which help the models capture regional weather patterns.

## Features

- **Four models** trained independently:
  - `tmax` / `tmin` — temperature regression (separate hyperparameters).
  - `rain` — binary rain/no-rain classification.
  - `weather` — single-level 5-class weather classification with class balancing.
- **Temporal features**: lags (1/2/3/7 d), rolling mean/max/min/std (3/7 d),
  first-differences, day-of-year seasonal sin/cos.
- **Spatial features**: per-neighbour gradient columns for pressure, humidity,
  cloud cover and temperature (`<var>_diff_<suffix>`), plus lagged neighbour
  precipitation (`precip_lag1_<suffix>`).
- **Data fetching**: incremental (gap-filling) download from the
  [Open-Meteo](https://open-meteo.com/) archive + forecast APIs for the main city
  and its neighbours.
- **Reports**: each training run writes a timestamped JSON report to `./reports`
  (full parameters, per-model metrics, and the weather confusion matrix +
  classification report). The terminal shows only a concise summary.
- **Prediction**: `predict/tomorrow.py` (auto-fills recent data) and
  `predict/for_date.py` (back-test a specific date against the actual value).

## Project structure

```
.
├── config.py              # All tunable parameters (paths, model hyperparameters, thresholds)
├── features.py            # Feature engineering + weather class definitions
├── train.py               # Training entry point (command line)
├── report.py              # Report collection, terminal table rendering
├── fetch_historical.py    # Download / gap-fill city data and rebuild the main CSV
├── predict/
│   ├── tomorrow.py        # Predict tomorrow's weather
│   └── for_date.py        # Predict + compare a specific date
├── data/
│   ├── liyang_daily.csv   # Main dataset (Liyang + neighbour gradients)
│   └── cities/            # Per-city raw CSVs (liyang, nanjing, xuancheng, wuxi)
├── models/                # Saved LightGBM models + thresholds
└── reports/               # Timestamped JSON training reports
```

## Requirements

- Python ≥ 3.12
- [`uv`](https://docs.astral.sh/uv/) (or any Python environment manager)
- Dependencies: `lightgbm`, `numpy`, `pandas`, `requests`, `scikit-learn`
  (declared in `pyproject.toml`)

## Quick start

```bash
# 1. Install dependencies
uv sync

# 2. Fetch historical data (incremental; runs for all cities)
uv run python fetch_historical.py --start 1960-01-01

# 3. Train all models
uv run python train.py all

# 4. Predict
uv run python predict/tomorrow.py
uv run python predict/for_date.py 2025-11-01
```

## Fetching data

`fetch_historical.py` downloads daily observations from Open-Meteo and stores one CSV
per city under `data/cities/`. It **gap-fills**: existing dates are read from the CSV and
only missing ranges are requested, so repeated runs are cheap.

```bash
# All cities, from 1960 to today
uv run python fetch_historical.py --start 1960-01-01

# Only specific cities and a range
uv run python fetch_historical.py --start 2015-01-01 --end 2025-12-31 \
    --cities nanjing wuxi
```

Neighbouring cities currently configured:

| City | Role | Suffix |
| --- | --- | --- |
| `liyang` | Main target | (main) |
| `nanjing` | Neighbour | `nj` |
| `xuancheng` | Neighbour | `xc` |
| `wuxi` | Neighbour | `wx` |

After fetching, the main `data/liyang_daily.csv` is rebuilt by merging Liyang with the
neighbour gradients. Add a city by adding an entry to `CITIES` in
`fetch_historical.py`; gradient columns are generated automatically.

## Training

```bash
uv run python train.py all        # train tmax, tmin, rain, weather
uv run python train.py weather    # train only the weather model
uv run python train.py tmax tmin  # train only temperature models
```

Models are saved to `models/`:

- `lgbm_tmax.txt`, `lgbm_tmin.txt` — temperature regression
- `lgbm_rain.txt` — rain binary classifier
- `lgbm_weather.txt` — weather multiclass classifier
- `thresholds.json` — optimal rain probability threshold
- `weather_classes.json` — class label order

### Terminal output

The terminal prints a concise summary with coloured score badges (red → yellow →
green → blue). Full details are written to the JSON report.

```
更详细的报告已存入：
  ./reports/20261218_192300.json
```

### Report format

Each run writes `reports/YYYYMMDD_HHMMSS.json`:

```json
{
  "time": "2026-12-18 19:23:00",
  "parameter": {
    "data_path": "...",
    "model_dir": "...",
    "test_start": "2020-01-01",
    "temperature": { "tmax": { "num_rounds": 1500, "...": "..." }, "tmin": { "...": "..." } },
    "rain": { "num_rounds": 600, "...": "..." },
    "weather": { "num_rounds": 800, "...": "..." },
    "score_thresholds": { "...": "..." }
  },
  "result": {
    "tmax": { "best_iteration": 502, "mae_model": 1.9642, "...": "..." },
    "tmin": { "...": "..." },
    "rain": { "threshold": 0.3238, "auc": 0.822, "...": "..." },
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

## Configuration

All tunable parameters live in `config.py`:

- **Paths**: `DATA_PATH`, `MODEL_DIR`, `REPORT_DIR`.
- **Data**: `TEST_START` (test-set start date), `EXCLUDE` (columns excluded from
  features).
- **Model hyperparameters** (fully separated):
  - `TMAX_PARAMS`, `TMAX_NUM_ROUNDS`, `TMAX_EARLY_STOP`
  - `TMIN_PARAMS`, `TMIN_NUM_ROUNDS`, `TMIN_EARLY_STOP`
  - `RAIN_PARAMS`, `RAIN_NUM_ROUNDS`, `RAIN_LABEL_THRESHOLD`
  - `WEATHER_PARAMS`, `WEATHER_NUM_ROUNDS`, `WEATHER_BALANCE_POWER`
- **Scoring thresholds** used for colour badges.

Change a value and re-run `train.py` to apply it.

## Prediction

### Tomorrow

```bash
uv run python predict/tomorrow.py
```

Automatically fills recent missing data via `fetch_recent_data()` (forecast API),
then predicts tomorrow's `tmax`, `tmin`, rain probability and weather class.

### A specific date

```bash
uv run python predict/for_date.py 2025-11-01
```

Predicts the requested date and prints the prediction alongside the actual observed
values with error/correctness markers. The date must exist in the local data (run
`fetch_historical.py` first for recent dates).

## Notes

- Data is sourced from the free **Open-Meteo** API. Archive data has a ~5–6 day
  latency; recent days are fetched from the forecast API.
- The weather class mapping follows WMO weather codes (see `WEATHER_CODE_MAP` in
  `features.py`).
- Colour scoring in the terminal is a visual aid only; the JSON report contains the
  raw metrics.

## License

Provided as-is for research/learning. Add a license file before public distribution.
