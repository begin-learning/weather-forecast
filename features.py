import pandas as pd
import numpy as np

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    for col in ["tmax", "tmin", "precip"]:
        for lag in [1, 2, 3, 4, 7, 14]:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        for w in [3, 7]:
            s = df[col].shift(1)          # 先 shift，防止目标泄漏
            df[f"{col}_roll{w}_mean"] = s.rolling(w).mean()
            df[f"{col}_roll{w}_max"]  = s.rolling(w).max()
            df[f"{col}_roll{w}_min"]  = s.rolling(w).min()
            df[f"{col}_roll{w}_std"]  = s.rolling(w).std()

    month = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    return df.dropna().reset_index(drop=True)

EXCLUDE = ("date", "tmax", "tmin", "precip")

def get_feature_cols(df: pd.DataFrame):
    return [c for c in df.columns if c not in EXCLUDE]