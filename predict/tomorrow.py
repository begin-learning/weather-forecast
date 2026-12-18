"""预测明天天气（溧阳）——自动补全近期数据 + 单级 5 类天气分类。"""
import json
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import date
from pathlib import Path

# 保证可从项目根目录导入 features / fetch_historical 等模块
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from features import build_features, NEIGHBOR_GRADIENT_COLS
from fetch_historical import CSV_PATH, fetch_recent_data

BASE_DIR  = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

EXCLUDE = (
    "date",
    "tmax", "tmin", "precip", "weather_code",
    "cloud_cover", "humidity", "pressure", "wind_max", "wetbulb",
    *NEIGHBOR_GRADIENT_COLS,
)


# ===================== 近期数据补全 =====================
def ensure_recent_data():
    """若本地 CSV 最新日期 < 昨天，用 forecast API 补全到昨天。"""
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"未找到 {CSV_PATH}，请先运行: uv run python fetch_historical.py"
        )
    df = pd.read_csv(CSV_PATH, parse_dates=["date"])
    last = df["date"].max().date()
    today = date.today()
    if (today - last).days <= 1:
        return
    days_needed = (today - last).days
    # 多拉几天冗余；forecast past_days 上限 92
    days_back = min(days_needed + 3, 90)
    print(f"本地最新到 {last}，补全至 {today}（拉取最近 {days_back} 天）…")
    fetch_recent_data(days=days_back)


# ===================== 天气规则兜底 =====================
def _classify_fallback(tmax, tmin, p_rain_prob, rain_thr, cloud):
    if p_rain_prob < rain_thr:
        if cloud is not None and not pd.isna(cloud):
            if cloud < 30: return "晴"
            if cloud < 70: return "多云"
            return "多云"
        return "晴"
    if tmax <= 2:              return "雪"
    if tmin < 0 and tmax > 2:  return "雪"
    return "小雨"


# ===================== 主流程 =====================
def predict_tomorrow():
    ensure_recent_data()

    df = pd.read_csv(CSV_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    today_ts    = pd.Timestamp(date.today())
    tomorrow_ts = today_ts + pd.Timedelta(days=1)

    # 追加“明天”占位行（所有非 date 列为 NaN）
    if tomorrow_ts not in df["date"].values:
        placeholder = {col: [np.nan] for col in df.columns if col != "date"}
        placeholder["date"] = [tomorrow_ts]
        df = pd.concat([df, pd.DataFrame(placeholder)], ignore_index=True)

    feat = build_features(df)
    feat = feat.ffill()          # 兜底：最近几天若有缺失，用前值填

    row = feat[feat["date"] == tomorrow_ts]
    if row.empty:
        raise RuntimeError(f"无法为 {tomorrow_ts.date()} 构造特征：历史不足")

    feature_cols = [c for c in feat.columns if c not in EXCLUDE]

    # ---------- 温度 ----------
    tmax_m = lgb.Booster(model_file=f"{MODEL_DIR}/lgbm_tmax.txt")
    tmin_m = lgb.Booster(model_file=f"{MODEL_DIR}/lgbm_tmin.txt")
    p_tmax = float(tmax_m.predict(row[feature_cols].to_numpy())[0])
    p_tmin = float(tmin_m.predict(row[feature_cols].to_numpy())[0])

    # ---------- 晴雨概率 ----------
    rain_m_path = Path(f"{MODEL_DIR}/lgbm_rain.txt")
    thr_path    = Path(f"{MODEL_DIR}/thresholds.json")
    p_rain_prob = None
    p_rain = None
    rain_thr = None
    if rain_m_path.exists() and thr_path.exists():
        rain_m = lgb.Booster(model_file=str(rain_m_path))
        rain_thr = json.load(open(thr_path))["rain_threshold"]
        p_rain_prob = float(rain_m.predict(row[feature_cols].to_numpy())[0])
        p_rain = p_rain_prob > rain_thr

    # ---------- 天气类别 ----------
    weather_m_path     = Path(f"{MODEL_DIR}/lgbm_weather.txt")
    weather_class_path = Path(f"{MODEL_DIR}/weather_classes.json")
    condition = None
    if weather_m_path.exists() and weather_class_path.exists():
        weather_m = lgb.Booster(model_file=str(weather_m_path))
        classes = json.load(open(weather_class_path, encoding="utf-8"))["classes"]
        proba = weather_m.predict(row[feature_cols].to_numpy())[0]
        condition = classes[int(np.argmax(proba))]
    elif p_rain is not None:
        cloud = row["cloud_cover"].values[0] if "cloud_cover" in row.columns else np.nan
        condition = _classify_fallback(p_tmax, p_tmin, p_rain_prob, rain_thr, cloud)
    else:
        condition = "—"

    # ---------- 输出 ----------
    print()
    print(f"═══ {tomorrow_ts.date()} 溧阳天气预报 ═══")
    print(f"  最高温： {p_tmax:5.1f}°C")
    print(f"  最低温： {p_tmin:5.1f}°C")
    print(f"  天气：  {condition}")
    if p_rain_prob is not None:
        rain_word = "有" if p_rain else "无"
        print(f"  降雨：  {rain_word}（概率 {p_rain_prob:.0%}）")
    else:
        print(f"  降雨：  —（未训练晴雨模型）")
    print()


if __name__ == "__main__":
    predict_tomorrow()