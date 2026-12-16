import argparse
from datetime import date, timedelta
from pathlib import Path
from time import sleep

import pandas as pd
import requests

LAT, LON = 31.43, 119.48          # 溧阳
TZ = "Asia/Shanghai"
CSV_PATH = Path("data/liyang_daily.csv")

ARCHIVE_URL  = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_VARS = [
    "temperature_2m_max", "temperature_2m_min",
    "precipitation_sum", "weather_code",
    "cloud_cover_mean", "relative_humidity_2m_mean",
    "surface_pressure_mean", "wind_speed_10m_max",
]

COLUMN_MAP = {
    "time": "date",
    "temperature_2m_max": "tmax",
    "temperature_2m_min": "tmin",
    "precipitation_sum": "precip",
    "weather_code": "weather_code",
    "cloud_cover_mean": "cloud_cover",
    "relative_humidity_2m_mean": "humidity",
    "surface_pressure_mean": "pressure",
    "wind_speed_10m_max": "wind_max",
}

ARCHIVE_LAG_DAYS = 6     # ERA5 再分析延迟
FORECAST_MAX_PAST = 92   # forecast API past_days 上限


def _parse_daily(daily):
    cols = {COLUMN_MAP[k]: v for k, v in daily.items() if k in COLUMN_MAP}
    df = pd.DataFrame(cols)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _request(url, params, label):
    r = requests.get(url, params=params, timeout=60)
    if r.status_code != 200:
        print(f"  [失败] {label}: HTTP {r.status_code}")
        return None
    data = r.json()
    if "daily" not in data:
        print(f"  [无 daily 字段] {label}: keys={list(data.keys())}")
        return None
    return data["daily"]


def fetch_archive(start, end, frames):
    """Archive API 逐年拉取（避免单次跨度过大）"""
    cur = start
    while cur <= end:
        seg_end = min(date(cur.year, 12, 31), end)
        params = {
            "latitude": LAT, "longitude": LON,
            "start_date": str(cur), "end_date": str(seg_end),
            "daily": DAILY_VARS,
            "timezone": TZ,
        }
        daily = _request(ARCHIVE_URL, params, f"archive {cur}→{seg_end}")
        if daily:
            df = _parse_daily(daily)
            frames.append(df)
            print(f"  archive {cur} → {seg_end}：{len(df)} 行")
        cur = seg_end + timedelta(days=1)
        sleep(0.4)


def fetch_forecast_past(start, end, frames):
    """Forecast API 用 past_days 补全近期（最多 92 天/次）"""
    today = date.today()
    end = min(end, today)
    if start > end:
        return
    cur = start
    while cur <= end:
        seg_end = min(cur + timedelta(days=FORECAST_MAX_PAST - 1), end)
        past_days = (today - cur).days + 1
        past_days = min(past_days, FORECAST_MAX_PAST)
        params = {
            "latitude": LAT, "longitude": LON,
            "past_days": past_days,
            "daily": DAILY_VARS,
            "timezone": TZ,
        }
        daily = _request(FORECAST_URL, params, f"forecast past_days={past_days}")
        if daily:
            df = _parse_daily(daily)
            df = df[(df["date"] >= pd.Timestamp(cur)) &
                    (df["date"] <= pd.Timestamp(seg_end))]
            frames.append(df)
            print(f"  forecast {cur} → {seg_end}（past_days={past_days}）：{len(df)} 行")
        cur = seg_end + timedelta(days=1)
        sleep(0.4)


def merge_and_save(frames):
    if not frames:
        print("没有新数据。")
        return
    new_df = pd.concat(frames, ignore_index=True)
    new_df["date"] = pd.to_datetime(new_df["date"])

    if CSV_PATH.exists():
        old = pd.read_csv(CSV_PATH, parse_dates=["date"])
        df = pd.concat([old, new_df], ignore_index=True)
    else:
        df = new_df

    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)

    print(f"\n已保存 {len(df)} 行")
    print(f"范围：{df['date'].min().date()} → {df['date'].max().date()}")

    null_cols = df.columns[df.isna().any()].tolist()
    if null_cols:
        print(f"含缺失的列：{null_cols}")


def main():
    parser = argparse.ArgumentParser(description="拉取溧阳历史天气数据")
    parser.add_argument("--start", default="1960-01-01", help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end",   default=str(date.today()), help="结束日期 YYYY-MM-DD")
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end   = date.fromisoformat(args.end)
    today = date.today()
    archive_end = today - timedelta(days=ARCHIVE_LAG_DAYS)

    print(f"请求区间：{start} → {end}")
    print(f"Archive 可用到：{archive_end}")

    frames = []

    # 1) Archive 段
    if start <= archive_end:
        arch_end = min(end, archive_end)
        print(f"\n[1/2] Archive API：{start} → {arch_end}")
        fetch_archive(start, arch_end, frames)

    # 2) Forecast 补全段
    if end > archive_end:
        fc_start = max(start, archive_end + timedelta(days=1))
        if fc_start <= end:
            print(f"\n[2/2] Forecast API：{fc_start} → {end}")
            fetch_forecast_past(fc_start, end, frames)

    merge_and_save(frames)


if __name__ == "__main__":
    main()