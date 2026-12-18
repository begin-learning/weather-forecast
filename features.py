"""溧阳天气特征工程（含邻居城市空间梯度特征）。"""
import pandas as pd
import numpy as np

# ===================== 邻居梯度列（3 城市 × 4 梯度） =====================
NEIGHBOR_GRADIENT_COLS = (
    "pressure_diff_nj", "humidity_diff_nj", "cloud_diff_nj", "tmax_diff_nj",
    "pressure_diff_xc", "humidity_diff_xc", "cloud_diff_xc", "tmax_diff_xc",
    "pressure_diff_wx", "humidity_diff_wx", "cloud_diff_wx", "tmax_diff_wx",
)

# ===================== 特征常量 =====================
CONTINUOUS_VARS = [
    "tmax", "tmin", "precip", "wetbulb",
    "cloud_cover", "humidity", "pressure", "wind_max",
    *NEIGHBOR_GRADIENT_COLS,          # 邻居空间梯度（做 lag/roll）
]
TARGET_RAW = (
    "date", "tmax", "tmin", "precip", "weather_code",
    *NEIGHBOR_GRADIENT_COLS,          # 原始梯度列不进特征（用 lag/roll 版本）
)
LAGS = [1, 2, 3, 7]
ROLL_WINDOWS = [3, 7]

# ===================== 天气类别定义 =====================
WEATHER_CODE_MAP = {
    0: "晴", 1: "晴",
    2: "多云", 3: "多云", 45: "多云", 48: "多云",
    51: "小雨", 53: "小雨", 55: "小雨",
    61: "小雨", 80: "小雨",
    63: "大雨", 65: "大雨", 66: "大雨", 67: "大雨",
    81: "大雨", 82: "大雨",
    95: "大雨", 96: "大雨", 99: "大雨",
    71: "雪", 73: "雪", 75: "雪", 77: "雪",
    83: "雪", 84: "雪",
}

CC_CLASSES  = ["晴", "多云"]
RS_CLASSES  = ["小雨", "大雨", "雪"]
ALL_CLASSES = CC_CLASSES + RS_CLASSES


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

    if all(c in df.columns for c in ("tmax", "tmin", "humidity")):
        tmean = (df["tmax"] + df["tmin"]) / 2.0
        df["wetbulb"] = _wet_bulb_celsius(tmean, df["humidity"])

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