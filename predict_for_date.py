"""回测指定日期：用模型预测 + 与实际对比。"""
import json
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from features import build_features

DATA_PATH = "data/liyang_daily.csv"
MODEL_DIR = "models"

EXCLUDE = (
    "date",
    "tmax", "tmin", "precip", "weather_code",
    "cloud_cover", "humidity", "pressure", "wind_max",
)

RAIN_LABEL_THRESHOLD = 0.1

WEATHER_CODE_MAP = {
    0: "晴", 1: "晴", 2: "多云", 3: "阴",
    45: "雾", 48: "雾",
    51: "小雨", 53: "小雨", 55: "小雨", 61: "小雨", 80: "小雨",
    63: "中雨", 81: "中雨",
    65: "大雨", 82: "大雨",
    71: "小雪", 77: "小雪",
    73: "中雪", 75: "大雪",
    66: "冻雨", 67: "冻雨",
    83: "雨夹雪", 84: "雨夹雪",
    95: "雷暴", 96: "雷暴", 99: "雷暴",
}


def predict_for_date(target_str):
    target = pd.Timestamp(target_str)
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if target not in df["date"].values:
        lo, hi = df["date"].min().date(), df["date"].max().date()
        raise ValueError(
            f"{target.date()} 不在本地数据范围内（{lo} → {hi}）。"
            f"若目标为近期，先运行 fetch_historical.py 更新。"
        )

    feat = build_features(df)
    row = feat[feat["date"] == target]
    if row.empty:
        raise ValueError(f"无法为 {target.date()} 构造特征：历史不足")

    feature_cols = [c for c in feat.columns if c not in EXCLUDE]

    # ---------- 温度 ----------
    tmax_m = lgb.Booster(model_file=f"{MODEL_DIR}/lgbm_tmax.txt")
    tmin_m = lgb.Booster(model_file=f"{MODEL_DIR}/lgbm_tmin.txt")
    p_tmax = float(tmax_m.predict(row[feature_cols])[0])
    p_tmin = float(tmin_m.predict(row[feature_cols])[0])

    # ---------- 晴雨 ----------
    rain_m = lgb.Booster(model_file=f"{MODEL_DIR}/lgbm_rain.txt")
    rain_thr = json.load(open(f"{MODEL_DIR}/thresholds.json"))["rain_threshold"]
    p_rain_prob = float(rain_m.predict(row[feature_cols])[0])
    p_rain = p_rain_prob > rain_thr

    # ---------- 天气多分类 ----------
    weather_m_path     = Path(f"{MODEL_DIR}/lgbm_weather.txt")
    weather_class_path = Path(f"{MODEL_DIR}/weather_classes.json")
    has_weather = weather_m_path.exists() and weather_class_path.exists()
    p_weather = None
    if has_weather:
        weather_m = lgb.Booster(model_file=str(weather_m_path))
        classes = json.load(open(weather_class_path, encoding="utf-8"))["classes"]
        proba_w = weather_m.predict(row[feature_cols])[0]
        p_weather = classes[int(np.argmax(proba_w))]

    # ---------- 实际值 ----------
    actual = df[df["date"] == target].iloc[0]
    a_tmax   = float(actual["tmax"])
    a_tmin   = float(actual["tmin"])
    a_precip = float(actual["precip"])
    a_rain   = a_precip > RAIN_LABEL_THRESHOLD
    if pd.notna(actual["weather_code"]):
        a_weather = WEATHER_CODE_MAP.get(int(actual["weather_code"]), "未知")
    else:
        a_weather = "未知"

    # ---------- 输出 ----------
    err_tmax = p_tmax - a_tmax
    err_tmin = p_tmin - a_tmin

    print()
    print(f"═══ {target.date()} 溧阳天气预报 ═══")
    print(f"  最高温： {p_tmax:5.1f}°C   （实际 {a_tmax:5.1f}°C，误差 {err_tmax:+.1f}°C）")
    print(f"  最低温： {p_tmin:5.1f}°C   （实际 {a_tmin:5.1f}°C，误差 {err_tmin:+.1f}°C）")

    if has_weather:
        mark = "✓" if p_weather == a_weather else "✗"
        print(f"  天气：  {p_weather}   （实际 {a_weather} {mark}）")
    else:
        print(f"  天气：  —   （实际 {a_weather}）")

    rain_word   = "有" if p_rain   else "无"
    a_rain_word = "有" if a_rain   else "无"
    rain_mark   = "✓" if p_rain == a_rain else "✗"
    print(f"  降雨：  {rain_word}（概率 {p_rain_prob:.0%}）   "
          f"（实际 {a_rain_word}，{a_precip:.1f} mm {rain_mark}）")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: uv run python predict_for_date.py 2025-11-01")
        sys.exit(1)
    predict_for_date(sys.argv[1])