import sys
import pandas as pd
import json
from features import build_features, get_feature_cols
import lightgbm as lgb

LAT, LON = 31.43, 119.48


def load_local_data():
    df = pd.read_csv("data/liyang_daily.csv", parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def predict_for_date(target):
    target = pd.Timestamp(target)
    df = load_local_data()

    if target not in df["date"].values:
        lo, hi = df["date"].min().date(), df["date"].max().date()
        raise ValueError(
            f"{target.date()} 不在本地数据范围内（{lo} → {hi}）。"
            f"如果是最近几天，先重新运行 fetch_historical.py；"
            f"如果早于 {lo}，说明超出数据覆盖。"
        )

    feat = build_features(df)
    row = feat[feat["date"] == target]
    if row.empty:
        raise ValueError(f"无法为 {target.date()} 构造特征：之前 7 天历史不足")

    feature_cols = get_feature_cols(feat)

    tmax_m = lgb.Booster(model_file="models/lgbm_tmax.txt")
    tmin_m = lgb.Booster(model_file="models/lgbm_tmin.txt")
    rain_m = lgb.Booster(model_file="models/lgbm_rain.txt")
    rain_thr = json.load(open("models/thresholds.json"))["rain_threshold"]

    p_tmax = float(tmax_m.predict(row[feature_cols])[0])
    p_tmin = float(tmin_m.predict(row[feature_cols])[0])
    p_rain_prob = float(rain_m.predict(row[feature_cols])[0])
    p_rain = p_rain_prob > rain_thr

    actual = df[df["date"] == target].iloc[0]
    a_tmax = float(actual["tmax"])
    a_tmin = float(actual["tmin"])
    a_precip = float(actual["precip"])
    a_rain = a_precip > 0.1

    print(f"日期:   {target.date()}")
    print(f"最高温: 预测 {p_tmax:5.1f}°C  实际 {a_tmax:5.1f}°C  误差 {abs(p_tmax - a_tmax):.1f}°C")
    print(f"最低温: 预测 {p_tmin:5.1f}°C  实际 {a_tmin:5.1f}°C  误差 {abs(p_tmin - a_tmin):.1f}°C")
    print(f"晴雨:   预测 {'雨' if p_rain else '晴'}（概率 {p_rain_prob:.2f}）"
          f"  实际 {'雨' if a_rain else '晴'}（降水 {a_precip:.1f} mm）")
    print(f"判断:   {'✓ 正确' if p_rain == a_rain else '✗ 错误'}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: uv run python predict_for_date.py 2025-06-15")
        sys.exit(1)
    predict_for_date(sys.argv[1])