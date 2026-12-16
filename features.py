"""溧阳天气特征工程。

导出的常量：
- WEATHER_CODE_MAP: WMO 代码 → 5 类中文标签
- CC_CLASSES / RS_CLASSES / ALL_CLASSES: 类别列表（用于 train 与推理对齐）
"""
import pandas as pd
import numpy as np

# ===================== 特征常量 =====================
CONTINUOUS_VARS = [
    "tmax", "tmin", "precip", "wetbulb",
    "cloud_cover", "humidity", "pressure", "wind_max",
]
TARGET_RAW = ("date", "tmax", "tmin", "precip", "weather_code")
LAGS = [1, 2, 3, 7]
ROLL_WINDOWS = [3, 7]

# ===================== 天气类别定义 =====================
WEATHER_CODE_MAP = {
    # 晴
    0: "晴", 1: "晴",
    # 多云（含阴、雾）
    2: "多云", 3: "多云", 45: "多云", 48: "多云",
    # 小雨（毛毛雨 + 小雨 + 小阵雨）
    51: "小雨", 53: "小雨", 55: "小雨",
    61: "小雨", 80: "小雨",
    # 大雨（中雨 + 大雨 + 中大阵雨 + 冻雨 + 雷暴）
    63: "大雨", 65: "大雨", 66: "大雨", 67: "大雨",
    81: "大雨", 82: "大雨",
    95: "大雨", 96: "大雨", 99: "大雨",
    # 雪
    71: "雪", 73: "雪", 75: "雪", 77: "雪",
    83: "雪", 84: "雪",
}

CC_CLASSES  = ["晴", "多云"]            # 无降水日
RS_CLASSES  = ["小雨", "大雨", "雪"]     # 有降水日
ALL_CLASSES = CC_CLASSES + RS_CLASSES    # 全部 5 类，按自然顺序


# ===================== 湿球温度近似 =====================
def _wet_bulb_celsius(t_c, rh_pct):
    """Stull (2011) 湿球温度近似公式。"""
    t  = np.clip(t_c,  -20.0, 50.0)
    rh = np.clip(rh_pct, 5.0, 99.0)
    return (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * np.power(rh, 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )


# ===================== 主特征构造 =====================
def build_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # 湿球温度（派生原始列）
    if all(c in df.columns for c in ("tmax", "tmin", "humidity")):
        tmean = (df["tmax"] + df["tmin"]) / 2.0
        df["wetbulb"] = _wet_bulb_celsius(tmean, df["humidity"])

    # 所有新列先入字典，最后一次性 concat（消除碎片化警告）
    new_cols = {}
    avail_vars = [c for c in CONTINUOUS_VARS if c in df.columns]

    for col in avail_vars:
        for lag in LAGS:
            new_cols[f"{col}_lag{lag}"] = df[col].shift(lag)
        for w in ROLL_WINDOWS:
            s = df[col].shift(1)
            new_cols[f"{col}_roll{w}_mean"] = s.rolling(w).mean()
            new_cols[f"{col}_roll{w}_max"]  = s.rolling(w).max()
            new_cols[f"{col}_roll{w}_min"]  = s.rolling(w).min()
            new_cols[f"{col}_roll{w}_std"]  = s.rolling(w).std()

    if "pressure" in df.columns:
        new_cols["pressure_diff1"] = df["pressure"].shift(1) - df["pressure"].shift(2)
    if "tmax" in df.columns:
        new_cols["tmax_diff1"] = df["tmax"].shift(1) - df["tmax"].shift(2)
    if "tmin" in df.columns:
        new_cols["tmin_diff1"] = df["tmin"].shift(1) - df["tmin"].shift(2)
    if "tmax" in df.columns and "tmin" in df.columns:
        new_cols["dtr_lag1"] = df["tmax"].shift(1) - df["tmin"].shift(1)

    month = df["date"].dt.month
    new_cols["month_sin"] = np.sin(2 * np.pi * month / 12)
    new_cols["month_cos"] = np.cos(2 * np.pi * month / 12)

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return df


def get_feature_cols(df):
    return [c for c in df.columns if c not in TARGET_RAW]


def drop_na_features(df):
    fcols = get_feature_cols(df)
    return df.dropna(subset=fcols).reset_index(drop=True)