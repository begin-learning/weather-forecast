import requests
import pandas as pd
from pathlib import Path
from datetime import date, timedelta
from time import sleep

LAT, LON = 31.43, 119.48
START_YEAR = 1950
END = date.today() - timedelta(days=6)

url = "https://archive-api.open-meteo.com/v1/archive"
frames = []

for year in range(START_YEAR, END.year + 1):
    start = date(year, 1, 1)
    end = date(year, 12, 31) if year < END.year else END
    params = {
        "latitude": LAT, "longitude": LON,
        "start_date": str(start), "end_date": str(end),
        "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
        "timezone": "Asia/Shanghai",
    }
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    daily = r.json()["daily"]
    frames.append(pd.DataFrame({
        "date": pd.to_datetime(daily["time"]),
        "tmax": daily["temperature_2m_max"],
        "tmin": daily["temperature_2m_min"],
        "precip": daily["precipitation_sum"],
    }))
    print(f"{year} 完成, 累计 {sum(len(f) for f in frames)} 行")
    sleep(0.2)          # 避免触发频率限制

df = pd.concat(frames, ignore_index=True)
df = df.dropna().sort_values("date").reset_index(drop=True)

Path("data").mkdir(exist_ok=True)
df.to_csv("data/liyang_daily.csv", index=False)
print("总计:", len(df), "行 |", df["date"].min().date(), "→", df["date"].max().date())