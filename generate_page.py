"""生成 GitHub Pages 的天气页面：展示今日与明日的预测。

运行：
    uv run python generate_page.py

输出 `docs/index.html`，供 GitHub Actions 发布到 GitHub Pages。
数据来自 fetch_historical.CSV_PATH，模型来自 models/。
"""
import html
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import lightgbm as lgb

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from features import build_features, NEIGHBOR_GRADIENT_COLS
from fetch_historical import CSV_PATH

MODEL_DIR   = BASE_DIR / "models"
OUT_DIR     = BASE_DIR / "docs"
TZ          = ZoneInfo("Asia/Shanghai")
EXCLUDE = (
    "date",
    "tmax", "tmin", "precip", "weather_code",
    "cloud_cover", "humidity", "pressure", "wind_max", "wetbulb",
    *NEIGHBOR_GRADIENT_COLS,
)

CONDITION_EMOJI = {
    "晴": "☀️", "多云": "⛅", "小雨": "🌦️",
    "大雨": "🌧️", "雪": "❄️",
}

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",system-ui,sans-serif;
     background:#f6f7f9;color:#1f2329;padding:28px 16px}
.wrap{max-width:560px;margin:0 auto}
header{margin-bottom:22px}
h1{font-size:20px;font-weight:600}
.sub{color:#8a9099;font-size:13px;margin-top:6px}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{background:#fff;border:1px solid #e6e8eb;border-radius:12px;padding:18px}
.card .day{font-size:13px;color:#8a9099;margin-bottom:10px}
.cond{display:flex;align-items:center;gap:8px;font-size:18px;font-weight:600}
.cond .em{font-size:26px}
.temp{font-size:22px;font-weight:600;margin-top:14px}
.temp small{font-size:13px;color:#8a9099;font-weight:400}
.rain{margin-top:10px;font-size:13px;color:#5a6270}
.bar{height:6px;border-radius:3px;background:#eef0f3;margin-top:8px;overflow:hidden}
.bar i{display:block;height:100%;background:#4a8fd4}
.empty{color:#8a9099;font-size:15px}
footer{margin-top:20px;color:#a7acb3;font-size:12px;text-align:center}
@media (max-width:480px){.cards{grid-template-columns:1fr}}
"""


def load_data():
    df = pd.read_csv(CSV_PATH, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def add_placeholder(df, target_ts):
    if target_ts in df["date"].values:
        return df
    placeholder = {col: [np.nan] for col in df.columns if col != "date"}
    placeholder["date"] = [target_ts]
    return pd.concat([df, pd.DataFrame(placeholder)], ignore_index=True)


def load_models():
    models = {}
    tmax_p = MODEL_DIR / "lgbm_tmax.txt"
    tmin_p = MODEL_DIR / "lgbm_tmin.txt"
    rain_p = MODEL_DIR / "lgbm_rain.txt"
    weather_p = MODEL_DIR / "lgbm_weather.txt"
    thr_p = MODEL_DIR / "thresholds.json"
    cls_p = MODEL_DIR / "weather_classes.json"

    if tmax_p.exists():
        models["tmax"] = lgb.Booster(model_file=str(tmax_p))
    if tmin_p.exists():
        models["tmin"] = lgb.Booster(model_file=str(tmin_p))
    if rain_p.exists():
        models["rain"] = lgb.Booster(model_file=str(rain_p))
    if weather_p.exists() and cls_p.exists():
        models["weather"] = lgb.Booster(model_file=str(weather_p))
        models["classes"] = json.load(open(cls_p, encoding="utf-8"))["classes"]
    if thr_p.exists():
        models["rain_thr"] = json.load(open(thr_p))["rain_threshold"]
    return models


def classify_fallback(tmax, tmin, rain_prob, rain_thr, cloud):
    if rain_prob is None or rain_thr is None:
        return "—"
    if rain_prob < rain_thr:
        if cloud is not None and not pd.isna(cloud):
            return "多云" if cloud >= 30 else "晴"
        return "晴"
    if tmax <= 2 or (tmin < 0 and tmax > 2):
        return "雪"
    return "小雨"


def predict_row(row, feature_cols, models):
    vec = row[feature_cols].to_numpy().reshape(1, -1)
    p_tmax = float(models["tmax"].predict(vec)[0]) if "tmax" in models else None
    p_tmin = float(models["tmin"].predict(vec)[0]) if "tmin" in models else None
    p_rain_prob = None
    if "rain" in models:
        p_rain_prob = float(models["rain"].predict(vec)[0])
    p_rain = None
    if p_rain_prob is not None and "rain_thr" in models:
        p_rain = p_rain_prob > models["rain_thr"]

    condition = None
    if "weather" in models:
        proba = models["weather"].predict(vec)[0]
        condition = models["classes"][int(np.argmax(proba))]
    else:
        cloud = row["cloud_cover"].values[0] if "cloud_cover" in row.columns else np.nan
        condition = classify_fallback(p_tmax, p_tmin, p_rain_prob,
                                      models.get("rain_thr"), cloud)
    return {
        "tmax": p_tmax,
        "tmin": p_tmin,
        "rain_prob": p_rain_prob,
        "rain": p_rain,
        "condition": condition,
    }


def render_card(label, date_str, pred):
    if pred is None:
        return f'<div class="card"><div class="day">{label}</div><div class="empty">{date_str}</div></div>'
    cond = pred["condition"] or "—"
    em = CONDITION_EMOJI.get(cond, "")
    if pred["tmax"] is not None and pred["tmin"] is not None:
        temp = f"{pred['tmax']:.0f}° / {pred['tmin']:.0f}°"
    else:
        temp = "—"
    if pred["rain_prob"] is not None:
        pct = pred["rain_prob"] * 100
        rain_txt = f"降雨概率 {pct:.0f}%"
        rain_html = (
            f'<div class="rain">{rain_txt}</div>'
            f'<div class="bar"><i style="width:{pct:.0f}%"></i></div>'
        )
    else:
        rain_html = ""
    return (
        '<div class="card">'
        f'<div class="day">{label} · {date_str}</div>'
        f'<div class="cond"><span class="em">{em}</span><span>{html.escape(cond)}</span></div>'
        f'<div class="temp">{temp} <small>°C</small></div>'
        f'{rain_html}'
        '</div>'
    )


def main():
    now = datetime.now(TZ)
    today_ts = pd.Timestamp(now.date())
    tomorrow_ts = today_ts + pd.Timedelta(days=1)

    df = load_data()
    df = add_placeholder(df, today_ts)
    df = add_placeholder(df, tomorrow_ts)
    df = df.sort_values("date").reset_index(drop=True)

    feat = build_features(df)
    feat = feat.ffill()
    feature_cols = [c for c in feat.columns if c not in EXCLUDE]

    models = load_models()
    targets = [("今天", today_ts), ("明天", tomorrow_ts)]
    cards = []
    for label, ts in targets:
        row = feat[feat["date"] == ts]
        pred = None
        if not row.empty:
            pred = predict_row(row.iloc[0], feature_cols, models)
        cards.append(render_card(label, ts.strftime("%m-%d %a"), pred))

    page = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">'
        "<title>溧阳天气</title><style>" + CSS + "</style></head><body><div class=\"wrap\">"
        "<header><h1>溧阳天气</h1>"
        f'<div class="sub">更新于 {now.strftime("%Y-%m-%d %H:%M")}（Asia/Shanghai）</div>'
        "</header>"
        '<div class="cards">' + "".join(cards) + "</div>"
        '<footer>由 Weather_py 本地模型生成</footer>'
        "</div></body></html>"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "index.html"
    out_path.write_text(page, encoding="utf-8")
    print(f"页面已生成：{out_path}")


if __name__ == "__main__":
    main()
