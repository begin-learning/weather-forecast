import argparse
from datetime import date, timedelta
from pathlib import Path
from time import sleep

import pandas as pd
import requests

# ===================== 路径 / 通用配置 =====================
BASE_DIR      = Path(__file__).resolve().parent
CITY_DIR      = BASE_DIR / "data" / "cities"       # 每城市独立 CSV
CSV_PATH      = BASE_DIR / "data" / "liyang_daily.csv"  # 主 CSV（合并 + 梯度）
CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

TZ = "Asia/Shanghai"
ARCHIVE_URL  = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

ARCHIVE_LAG_DAYS  = 6     # ERA5 再分析延迟
FORECAST_MAX_PAST = 92    # forecast API past_days 上限

# ===================== 溧阳（主城市）字段 =====================
LIYANG_VARS = [
    "temperature_2m_max", "temperature_2m_min",
    "precipitation_sum", "weather_code",
    "cloud_cover_mean", "relative_humidity_2m_mean",
    "surface_pressure_mean", "wind_speed_10m_max",
]
LIYANG_COL_MAP = {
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
LIYANG_RAW_COLS = [
    "date", "tmax", "tmin", "precip", "weather_code",
    "cloud_cover", "humidity", "pressure", "wind_max",
]

# ===================== 邻居（用于空间梯度）字段 =====================
NEIGHBOR_VARS = [
    "temperature_2m_max", "precipitation_sum",
    "cloud_cover_mean", "relative_humidity_2m_mean",
    "surface_pressure_mean",
]
NEIGHBOR_COL_MAP = {
    "time": "date",
    "temperature_2m_max": "tmax",
    "precipitation_sum": "precip",
    "cloud_cover_mean": "cloud_cover",
    "relative_humidity_2m_mean": "humidity",
    "surface_pressure_mean": "pressure",
}

# ===================== 城市表 =====================
# suffix 用于梯度列命名（pressure_diff_<sfx> 等）
CITIES = {
    "liyang": {
        "lat": 31.43, "lon": 119.48,
        "vars": LIYANG_VARS, "col_map": LIYANG_COL_MAP,
        "is_main": True,
    },
    "nanjing": {
        "lat": 32.06, "lon": 118.79, "suffix": "nj",
        "vars": NEIGHBOR_VARS, "col_map": NEIGHBOR_COL_MAP,
    },
    "xuancheng": {
        "lat": 30.95, "lon": 118.76, "suffix": "xc",   # 西南上游 80km
        "vars": NEIGHBOR_VARS, "col_map": NEIGHBOR_COL_MAP,
    },
    "wuxi": {
        "lat": 31.57, "lon": 120.30, "suffix": "wx",   # 东侧 80km
        "vars": NEIGHBOR_VARS, "col_map": NEIGHBOR_COL_MAP,
    },
}


# ===================== 通用请求 =====================
def _parse(daily, col_map):
    cols = {col_map[k]: v for k, v in daily.items() if k in col_map}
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


# ===================== 单城市、单区间拉取 =====================
def _fetch_city_archive(lat, lon, start, end, vars_list, col_map, label):
    """拉取一个城市的 archive 数据（逐年循环，避免单次跨度过大）"""
    frames = []
    cur = start
    while cur <= end:
        seg_end = min(date(cur.year, 12, 31), end)
        params = {
            "latitude": lat, "longitude": lon,
            "start_date": str(cur), "end_date": str(seg_end),
            "daily": vars_list,
            "timezone": TZ,
        }
        daily = _request(ARCHIVE_URL, params, f"archive {label} {cur}→{seg_end}")
        if daily:
            df = _parse(daily, col_map)
            frames.append(df)
            print(f"    archive {label} {cur} → {seg_end}：{len(df)} 行")
        cur = seg_end + timedelta(days=1)
        sleep(0.4)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fetch_city_forecast(lat, lon, start, end, vars_list, col_map, label):
    """拉取一个城市的 forecast past 数据（用于补全近期）"""
    today = date.today()
    end = min(end, today)
    if start > end:
        return pd.DataFrame()
    frames = []
    cur = start
    while cur <= end:
        seg_end = min(cur + timedelta(days=FORECAST_MAX_PAST - 1), end)
        past_days = (today - cur).days + 1
        past_days = min(past_days, FORECAST_MAX_PAST)
        params = {
            "latitude": lat, "longitude": lon,
            "past_days": past_days,
            "daily": vars_list,
            "timezone": TZ,
        }
        daily = _request(FORECAST_URL, params, f"forecast {label} past_days={past_days}")
        if daily:
            df = _parse(daily, col_map)
            df = df[(df["date"] >= pd.Timestamp(cur)) &
                    (df["date"] <= pd.Timestamp(seg_end))]
            frames.append(df)
            print(f"    forecast {label} {cur} → {seg_end}（past_days={past_days}）：{len(df)} 行")
        cur = seg_end + timedelta(days=1)
        sleep(0.4)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_range_for_city(city_name, r_start, r_end):
    """拉取一个城市的一个区间的数据（自动按 archive / forecast 切分）。"""
    info = CITIES[city_name]
    today = date.today()
    archive_end = today - timedelta(days=ARCHIVE_LAG_DAYS)
    frames = []

    if r_start <= archive_end:
        arch_end = min(r_end, archive_end)
        df = _fetch_city_archive(info["lat"], info["lon"], r_start, arch_end,
                                 info["vars"], info["col_map"], city_name)
        if not df.empty:
            frames.append(df)

    if r_end > archive_end:
        fc_start = max(r_start, archive_end + timedelta(days=1))
        if fc_start <= r_end:
            df = _fetch_city_forecast(info["lat"], info["lon"], fc_start, r_end,
                                      info["vars"], info["col_map"], city_name)
            if not df.empty:
                frames.append(df)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ===================== 挖空逻辑 =====================
def find_missing_ranges(existing_dates, start, end):
    """返回 [start, end] 中不在 existing_dates 里的连续日期区间列表。

    返回 [(r_start, r_end), ...]，元素是 date 对象。
    如果 existing_dates 为空，返回 [(start, end)]。
    """
    all_dates = pd.date_range(start, end, freq="D")
    existing_set = set(pd.to_datetime(list(existing_dates)))
    missing = [d for d in all_dates if d not in existing_set]
    if not missing:
        return []

    ranges = []
    cur_start = missing[0]
    cur_end   = missing[0]
    for d in missing[1:]:
        if (d - cur_end).days == 1:
            cur_end = d
        else:
            ranges.append((cur_start.date(), cur_end.date()))
            cur_start = d
            cur_end = d
    ranges.append((cur_start.date(), cur_end.date()))
    return ranges


def fetch_city_incremental(city_name, start, end):
    """对一个城市执行挖空拉取：读 CSV → 找缺失 → 拉取 → 合并保存。"""
    csv_path = CITY_DIR / f"{city_name}.csv"
    info = CITIES[city_name]

    if csv_path.exists():
        df_old = pd.read_csv(csv_path, parse_dates=["date"])
        existing_dates = df_old["date"].tolist()
        print(f"  [{city_name}] 已有 {len(df_old)} 行"
              f"（{df_old['date'].min().date()} → {df_old['date'].max().date()}）")
    else:
        df_old = None
        existing_dates = []
        print(f"  [{city_name}] 尚无 CSV，将全量拉取")

    ranges = find_missing_ranges(existing_dates, start, end)
    if not ranges:
        print(f"  [{city_name}] 无缺失日期，跳过")
        return True

    total_days = sum((e - s).days + 1 for s, e in ranges)
    print(f"  [{city_name}] 需拉取 {len(ranges)} 个区间，共 {total_days} 天")

    all_new = []
    for r_start, r_end in ranges:
        print(f"    → {r_start} ~ {r_end}（{(r_end - r_start).days + 1} 天）")
        df_new = fetch_range_for_city(city_name, r_start, r_end)
        if not df_new.empty:
            all_new.append(df_new)

    if not all_new:
        print(f"  [{city_name}] 所有区间拉取失败")
        return False

    df_new_all = pd.concat(all_new, ignore_index=True)
    df_new_all["date"] = pd.to_datetime(df_new_all["date"])

    if df_old is not None:
        df = pd.concat([df_old, df_new_all], ignore_index=True)
    else:
        df = df_new_all

    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)

    CITY_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"  [{city_name}] 已保存 {len(df)} 行"
          f"（{df['date'].min().date()} → {df['date'].max().date()}）")
    return True


# ===================== 首次迁移溧阳数据 =====================
def migrate_liyang_if_needed():
    """如果 cities/liyang.csv 不存在但主 CSV 存在，从主 CSV 提取溧阳原始列。

    避免首次运行新脚本时重新拉溧阳 60 年数据（只拉邻居）。
    """
    liyang_city_csv = CITY_DIR / "liyang.csv"
    if liyang_city_csv.exists():
        return
    if not CSV_PATH.exists():
        return

    print(f"\n[迁移] 从主 CSV 提取溧阳原始列到 {liyang_city_csv}")
    df = pd.read_csv(CSV_PATH, parse_dates=["date"])
    existing = [c for c in LIYANG_RAW_COLS if c in df.columns]
    df_liyang = df[existing].copy()

    CITY_DIR.mkdir(parents=True, exist_ok=True)
    df_liyang.to_csv(liyang_city_csv, index=False)
    print(f"  已提取 {len(df_liyang)} 行"
          f"（{df_liyang['date'].min().date()} → {df_liyang['date'].max().date()}）")


# ===================== 主 CSV 重生成 =====================
def add_neighbor_features(df_liyang, neighbor_dfs):
    """把每个邻居的空间梯度 + 滞后降水列合并到溧阳主表。

    neighbor_dfs: {suffix: DataFrame}，suffix 来自 CITIES[city]["suffix"]
    每个邻居产出 5 个新列：
      pressure_diff_<sfx> / humidity_diff_<sfx> / cloud_diff_<sfx> /
      tmax_diff_<sfx> / precip_lag1_<sfx>
    """
    if not neighbor_dfs:
        return df_liyang

    out = df_liyang.copy()
    for suffix, nb_df in neighbor_dfs.items():
        if nb_df.empty:
            continue
        keep = ["date"] + [c for c in ("tmax", "precip", "cloud_cover",
                                        "humidity", "pressure")
                           if c in nb_df.columns]
        nb_slim = nb_df[keep].copy()
        nb_slim.columns = ["date"] + [f"nb_{c}_{suffix}" for c in keep[1:]]

        out = out.merge(nb_slim, on="date", how="left")

        for col in ("pressure", "humidity", "cloud_cover", "tmax"):
            nb_col = f"nb_{col}_{suffix}"
            if col in out.columns and nb_col in out.columns:
                out[f"{col}_diff_{suffix}"] = out[col] - out[nb_col]

        nb_precip = f"nb_precip_{suffix}"
        if nb_precip in out.columns:
            out[f"precip_lag1_{suffix}"] = out[nb_precip].shift(1)

        out = out.drop(columns=[c for c in out.columns if c.startswith("nb_")])

    return out


def rebuild_main_csv():
    """读所有城市 CSV → 合并溧阳 + 邻居梯度 → 保存主 CSV。"""
    liyang_path = CITY_DIR / "liyang.csv"
    if not liyang_path.exists():
        print("\n[主 CSV] 溧阳数据不存在，跳过")
        return False

    print(f"\n[主 CSV] 从各城市重建")
    df_liyang = pd.read_csv(liyang_path, parse_dates=["date"])
    print(f"  溧阳：{len(df_liyang)} 行")

    neighbor_dfs = {}
    for city_name, info in CITIES.items():
        if info.get("is_main"):
            continue
        suffix = info["suffix"]
        csv_path = CITY_DIR / f"{city_name}.csv"
        if not csv_path.exists():
            print(f"  {city_name}：CSV 不存在，跳过")
            continue
        df_nb = pd.read_csv(csv_path, parse_dates=["date"])
        neighbor_dfs[suffix] = df_nb
        print(f"  {city_name}（suffix={suffix}）：{len(df_nb)} 行")

    new_df = add_neighbor_features(df_liyang, neighbor_dfs)
    new_df["date"] = pd.to_datetime(new_df["date"])
    new_df = new_df.sort_values("date").reset_index(drop=True)

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_df.to_csv(CSV_PATH, index=False)

    print(f"\n主 CSV 已重建：{len(new_df)} 行")
    print(f"范围：{new_df['date'].min().date()} → {new_df['date'].max().date()}")
    null_cols = new_df.columns[new_df.isna().any()].tolist()
    if null_cols:
        print(f"含缺失的列：{null_cols}")
    return True


# ===================== 高层入口（给 predict_tomorrow 用） =====================
def fetch_recent_data(days=10):
    """拉取所有城市最近 days 天的 forecast past + 重建主 CSV。

    用于 predict_tomorrow.py 的自动补全。past_days 上限 92，一般 days ≤ 10。
    """
    today = date.today()
    start = today - timedelta(days=days)
    end = today

    print(f"\n补全区间：{start} → {end}")

    for city_name in CITIES:
        print(f"\n=== {city_name} ===")
        fetch_city_incremental(city_name, start, end)

    rebuild_main_csv()


# ===================== 完整拉取入口 =====================
def main():
    parser = argparse.ArgumentParser(description="拉取溧阳 + 邻居城市天气数据（挖空拉取）")
    parser.add_argument("--start", default="1960-01-01", help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end",   default=str(date.today()), help="结束日期 YYYY-MM-DD")
    parser.add_argument("--cities", nargs="+",
                        help=f"只拉取指定城市（可选：{', '.join(CITIES)}）")
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end   = date.fromisoformat(args.end)

    targets = args.cities if args.cities else list(CITIES.keys())
    invalid = [c for c in targets if c not in CITIES]
    if invalid:
        print(f"未知城市：{invalid}")
        print(f"可选：{list(CITIES.keys())}")
        return

    print(f"请求区间：{start} → {end}")
    print(f"城市：{targets}")

    # 首次运行：迁移溧阳数据（避免重复拉 60 年）
    migrate_liyang_if_needed()

    # 每城市挖空拉取
    for city_name in targets:
        print(f"\n=== {city_name} ===")
        fetch_city_incremental(city_name, start, end)

    # 重建主 CSV（无论拉了哪些城市都要重建，保证梯度列一致）
    rebuild_main_csv()


if __name__ == "__main__":
    main()