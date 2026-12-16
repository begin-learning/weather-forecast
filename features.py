import pandas as pd
import numpy as np

CONTINUOUS_VARS = [
    "tmax", "tmin", "precip",
    "cloud_cover", "humidity", "pressure", "wind_max",
]

# 不作为特征的目标列
TARGET_RAW = ("date", "tmax", "tmin", "precip", "weather_code")

LAGS = [1, 2, 3, 7]
ROLL_WINDOWS = [3, 7]


def build_features(df):
    """
    构造全部特征。不 dropna——目标列缺失的行会保留，
    方便为“明天”构造占位行。
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    avail_vars = [c for c in CONTINUOUS_VARS if c in df.columns]

    for col in avail_vars:
        for lag in LAGS:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        for w in ROLL_WINDOWS:
            s = df[col].shift(1)     # 先 shift，防目标泄漏
            df[f"{col}_roll{w}_mean"] = s.rolling(w).mean()
            df[f"{col}_roll{w}_max"]  = s.rolling(w).max()
            df[f"{col}_roll{w}_min"]  = s.rolling(w).min()
            df[f"{col}_roll{w}_std"]  = s.rolling(w).std()

    # 差分（趋势信号）
    if "pressure" in df.columns:
        df["pressure_diff1"] = df["pressure"].shift(1) - df["pressure"].shift(2)
    if "tmax" in df.columns:
        df["tmax_diff1"] = df["tmax"].shift(1) - df["tmax"].shift(2)
    if "tmin" in df.columns:
        df["tmin_diff1"] = df["tmin"].shift(1) - df["tmin"].shift(2)

    # 日较差（昨天）
    if "tmax" in df.columns and "tmin" in df.columns:
        df["dtr_lag1"] = df["tmax"].shift(1) - df["tmin"].shift(1)

    # 月份周期编码
    month = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    return df


def get_feature_cols(df):
    return [c for c in df.columns if c not in TARGET_RAW]


def drop_na_features(df):
    """训练用：删除特征列有缺失的行"""
    fcols = get_feature_cols(df)
    return df.dropna(subset=fcols).reset_index(drop=True)