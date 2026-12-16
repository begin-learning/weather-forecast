import json
import re
import sys
import unicodedata
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error, roc_auc_score, precision_recall_curve,
    f1_score, classification_report, confusion_matrix,
)
from features import (
    build_features, WEATHER_CODE_MAP, ALL_CLASSES,
)

# ===================== 全局配置 =====================
DATA_PATH  = "data/liyang_daily.csv"
MODEL_DIR  = "models"
TEST_START = "2020-01-01"

EXCLUDE = (
    "date",
    "tmax", "tmin", "precip", "weather_code",
    "cloud_cover", "humidity", "pressure", "wind_max", "wetbulb",
)

# ---------- 温度回归 ----------
TEMP_PARAMS = dict(
    objective="regression", max_depth=6, num_leaves=31,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=80, reg_lambda=1.0, random_state=42, verbose=-1,
)
TEMP_NUM_ROUNDS = 1500
TEMP_EARLY_STOP = 80

# ---------- 晴雨二分类 ----------
RAIN_PARAMS = dict(
    objective="binary", max_depth=3, num_leaves=31,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=80, reg_lambda=1.0, random_state=42, verbose=-1,
)
RAIN_NUM_ROUNDS = 600
RAIN_LABEL_THRESHOLD = 0.1

# ---------- 天气多分类（单级 5 类） ----------
WEATHER_CLASSES   = list(ALL_CLASSES)                    # 晴/多云/小雨/大雨/雪
WEATHER_CLASS_IDX = {c: i for i, c in enumerate(WEATHER_CLASSES)}
WEATHER_BALANCE_POWER = 0.5     # 加权强度：0=不加权，1=完全加权，0.5=平方根（推荐）
WEATHER_PARAMS = dict(
    objective="multiclass",
    num_class=len(WEATHER_CLASSES),
    max_depth=6, num_leaves=31,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=50, reg_lambda=1.0,
    random_state=42, verbose=-1,
)
WEATHER_NUM_ROUNDS = 800

# ---------- 进度条 ----------
PROGRESS_BAR_WIDTH     = 10
PROGRESS_REFRESH_EVERY = 50

# ---------- 评分阈值 ----------
MAE_EXCELLENT, MAE_GOOD, MAE_FAIR = 1.5, 2.2, 3.0
AUC_EXCELLENT, AUC_GOOD, AUC_FAIR = 0.85, 0.75, 0.65
F1_EXCELLENT,  F1_GOOD,  F1_FAIR  = 0.75, 0.65, 0.55
ACC_DELTA_EXCELLENT, ACC_DELTA_FAIR = 0.02, -0.05
WEATHER_DELTA_EXCELLENT, WEATHER_DELTA_GOOD, WEATHER_DELTA_FAIR = 0.25, 0.15, 0.05
WEATHER_MACRO_F1_EXCELLENT, WEATHER_MACRO_F1_GOOD, WEATHER_MACRO_F1_FAIR = 0.55, 0.40, 0.25

VALID_TARGETS = ("tmax", "tmin", "rain", "weather")

# ===================== 命令行解析 =====================
args = sys.argv[1:]
if not args or "all" in args:
    TARGETS = list(VALID_TARGETS)
else:
    invalid = [a for a in args if a not in VALID_TARGETS]
    if invalid:
        print(f"未知参数: {', '.join(invalid)}")
        print(f"用法: uv run python train.py [all|{'|'.join(VALID_TARGETS)}]...")
        sys.exit(1)
    TARGETS = [t for t in VALID_TARGETS if t in args]

# ===================== 表格 / 颜色 =====================
BLUE_BG_WHITE = "\033[44;97m"
BLACK_BG_BLUE = "\033[40;94m"
RESET         = "\033[0m"
CLEAR_LINE    = "\r\033[2K"

SCORE_COLORS = {
    "糟糕": "\033[91m", "一般": "\033[93m",
    "好": "\033[92m", "极好": "\033[94m",
}
ANSI_RE = re.compile(r"\033\[[0-9;]*m")

def strip_ansi(s): return ANSI_RE.sub("", s)
def dw(s):         return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)

def place(s, width, align="left"):
    vis = dw(strip_ansi(s)); gap = max(0, width - vis)
    if align == "right":  return " " * gap + s
    if align == "center":
        l = gap // 2
        return " " * l + s + " " * (gap - l)
    return s + " " * gap

def cell(s, width, color="", align="left"):
    body = place(s, width, align)
    return color + body + (RESET if color else "")

def colored(s, level):
    c = SCORE_COLORS.get(level)
    return f"{c}{s}{RESET}" if c else s

def render_table(title, headers, rows, col_widths, left_width, note_width=28):
    lines = []
    first = cell(title, left_width, BLUE_BG_WHITE)
    for h, w in zip(headers, col_widths):
        first += cell(h, w, BLACK_BG_BLUE, "center")
    first += cell("说明", note_width, BLACK_BG_BLUE, "left")
    lines.append(first)
    for lh, vals, note in rows:
        line = cell(lh, left_width, BLACK_BG_BLUE)
        for v, w in zip(vals, col_widths):
            line += place(v, w, "right")
        line += place(note, note_width, "left")
        lines.append(line)
    return "\n".join(lines)

# ===================== 评分 =====================
def score_mae(m):
    if m <= MAE_EXCELLENT: return "极好"
    if m <= MAE_GOOD:      return "好"
    if m <= MAE_FAIR:      return "一般"
    return "糟糕"

def score_auc(a):
    if a >= AUC_EXCELLENT: return "极好"
    if a >= AUC_GOOD:      return "好"
    if a >= AUC_FAIR:      return "一般"
    return "糟糕"

def score_f1(f):
    if f >= F1_EXCELLENT: return "极好"
    if f >= F1_GOOD:      return "好"
    if f >= F1_FAIR:      return "一般"
    return "糟糕"

def score_acc_delta(acc, persist):
    d = acc - persist
    if d >= ACC_DELTA_EXCELLENT: return "极好"
    if d >= 0:                   return "好"
    if d >= ACC_DELTA_FAIR:      return "一般"
    return "糟糕"

def score_weather_delta(delta):
    if delta >= WEATHER_DELTA_EXCELLENT: return "极好"
    if delta >= WEATHER_DELTA_GOOD:      return "好"
    if delta >= WEATHER_DELTA_FAIR:      return "一般"
    return "糟糕"

def score_weather_macro_f1(mf1):
    if mf1 >= WEATHER_MACRO_F1_EXCELLENT: return "极好"
    if mf1 >= WEATHER_MACRO_F1_GOOD:      return "好"
    if mf1 >= WEATHER_MACRO_F1_FAIR:      return "一般"
    return "糟糕"

# ===================== 混淆矩阵 =====================
def _print_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    max_v = int(cm.max())
    cell_w = max(4, len(str(max_v)) + 1)
    row_label_w = max(dw(c) for c in classes) + 2

    print("混淆矩阵（行=实际，列=预测；对角线=正确分类；· = 0）：")
    header = " " * (row_label_w + 2)
    for c in classes:
        header += place(c, cell_w, "center")
    print(header)

    for i, c in enumerate(classes):
        line = " " + c + " " * (row_label_w - dw(c)) + "  "
        for j in range(len(classes)):
            v = int(cm[i][j])
            if v == 0:
                line += place("·", cell_w, "center")
            elif i == j:
                line += colored(place(str(v), cell_w, "center"), "极好")
            else:
                line += place(str(v), cell_w, "center")
        print(line)

# ===================== 进度条训练 =====================
def train_with_progress(params, dtrain, num_round, valid_sets, callbacks, label):
    def _progress(env):
        i = env.iteration + 1
        if i % PROGRESS_REFRESH_EVERY != 0 and i != num_round:
            return
        filled = int(i / num_round * PROGRESS_BAR_WIDTH)
        bar = "█" * filled + "░" * (PROGRESS_BAR_WIDTH - filled)
        pct = i / num_round * 100
        print(f"{CLEAR_LINE}  {label}  [{bar}] {i:>4}/{num_round} ({pct:3.0f}%)",
              end="", flush=True)
    cb = list(callbacks or []) + [_progress]
    try:
        booster = lgb.train(
            params, dtrain,
            num_boost_round=num_round,
            valid_sets=valid_sets if valid_sets else [],
            callbacks=cb,
        )
    finally:
        print(CLEAR_LINE, end="", flush=True)
    return booster

# ===================== 数据准备 =====================
df = pd.read_csv(DATA_PATH)
feat = build_features(df)
feature_cols = [c for c in feat.columns if c not in EXCLUDE]
feat = feat.dropna(subset=feature_cols).reset_index(drop=True)

train = feat[feat["date"] <  TEST_START].copy()
test  = feat[feat["date"] >= TEST_START].copy()

Path(MODEL_DIR).mkdir(exist_ok=True)

print(render_table(
    "准备", ["值"],
    [
        ("训练集/天", [f"{len(train)}"], "历史数据（约60+年）"),
        ("测试集/天", [f"{len(test)}"],  "最近5年，模拟真实预测"),
        ("特征数/个", [f"{len(feature_cols)}"], "滞后+滚动+差分+季节"),
    ],
    col_widths=[8], left_width=12, note_width=26,
))
print()

# ===================== 温度回归 =====================
temp_targets = [t for t in ("tmax", "tmin") if t in TARGETS]
if temp_targets:
    models, best_iter = {}, {}
    for target in temp_targets:
        label = "最高温" if target == "tmax" else "最低温"
        dtrain = lgb.Dataset(train[feature_cols], label=train[target])
        dval   = lgb.Dataset(test[feature_cols],  label=test[target], reference=dtrain)
        booster = train_with_progress(
            TEMP_PARAMS, dtrain, TEMP_NUM_ROUNDS, [dval],
            [lgb.early_stopping(TEMP_EARLY_STOP, verbose=False)],
            label,
        )
        booster.save_model(f"{MODEL_DIR}/lgbm_{target}.txt")
        models[target] = booster
        best_iter[target] = booster.best_iteration

    train["doy"] = train["date"].dt.day_of_year
    test["doy"]  = test["date"].dt.day_of_year
    clim = train.groupby("doy")[temp_targets].mean().reset_index()
    test = test.merge(clim, on="doy", how="left", suffixes=("", "_clim"))
    for t in temp_targets:
        col = f"{t}_clim"
        if col in test.columns:
            test[col] = test[col].fillna(train[t].mean())

    metrics = {}
    for target in temp_targets:
        pred = models[target].predict(test[feature_cols].to_numpy())
        metrics[target] = {
            "mae_model":   mean_absolute_error(test[target], pred),
            "mae_persist": mean_absolute_error(test[target], test[f"{target}_lag1"]),
            "mae_clim":    mean_absolute_error(test[target], test[f"{target}_clim"]),
        }

    headers = ["最高温" if t == "tmax" else "最低温" for t in temp_targets]
    col_widths = [9] * len(temp_targets)
    rows = [
        ("早停", [f"{best_iter[t]}" for t in temp_targets], "最优树数（防过拟合）"),
        ("模型 MAE",
         [colored(f"{metrics[t]['mae_model']:.3f}", score_mae(metrics[t]['mae_model']))
          for t in temp_targets],
         "平均误差°C（颜色=评分）"),
        ("持续性基线 MAE",
         [f"{metrics[t]['mae_persist']:.3f}" for t in temp_targets],
         "明天=今天，参照"),
        ("气候平均 MAE",
         [f"{metrics[t]['mae_clim']:.3f}" for t in temp_targets],
         "历史同期均值，参照"),
    ]
    print(render_table(
        "温度回归模型", headers, rows,
        col_widths=col_widths, left_width=16, note_width=24,
    ))
    print()

# ===================== 晴雨二分类 =====================
if "rain" in TARGETS:
    rain_train = (train["precip"] > RAIN_LABEL_THRESHOLD).astype(int)
    rain_test  = (test["precip"]  > RAIN_LABEL_THRESHOLD).astype(int)

    dtrain_c = lgb.Dataset(train[feature_cols], label=rain_train)
    clf = train_with_progress(
        RAIN_PARAMS, dtrain_c, RAIN_NUM_ROUNDS, None, [], "晴雨分类"
    )
    clf.save_model(f"{MODEL_DIR}/lgbm_rain.txt")

    proba = clf.predict(test[feature_cols].to_numpy())
    auc = roc_auc_score(rain_test, proba)
    prec, rec, thr = precision_recall_curve(rain_test, proba)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    best_idx = f1s.argmax()
    best_thr = float(thr[best_idx])
    acc_model   = ((proba > best_thr).astype(int) == rain_test).mean()
    acc_persist = ((test["precip_lag1"] > RAIN_LABEL_THRESHOLD).astype(int) == rain_test).mean()

    json.dump({"rain_threshold": best_thr},
              open(f"{MODEL_DIR}/thresholds.json", "w"))

    print(render_table(
        "晴雨二分类模型", ["值"],
        [
            ("最优阈值",         [f"{best_thr:.3f}"], "概率>此值判雨"),
            ("AUC",              [colored(f"{auc:.3f}", score_auc(auc))], "排序能力（0.5=瞎猜）"),
            ("F1",               [colored(f"{f1s[best_idx]:.3f}", score_f1(f1s[best_idx]))], "雨天识别综合分"),
            ("模型准确率",       [colored(f"{acc_model:.3f}", score_acc_delta(acc_model, acc_persist))], "整体正确率"),
            ("持续性基线准确率", [f"{acc_persist:.3f}"], "抄昨天，参照"),
        ],
        col_widths=[8], left_width=20, note_width=24,
    ))
    print()

# ===================== 天气多分类（单级 5 类） =====================
if "weather" in TARGETS:
    y_all = feat["weather_code"].map(WEATHER_CODE_MAP)

    train_w = train.reset_index(drop=True)
    test_w  = test.reset_index(drop=True)

    y_train_w = y_all.loc[train.index]
    y_test_w  = y_all.loc[test.index]

    valid_tr = y_train_w.notna()
    valid_te = y_test_w.notna()

    train_w = train_w[valid_tr.values].reset_index(drop=True)
    test_w  = test_w[valid_te.values].reset_index(drop=True)

    y_train_enc   = y_train_w[valid_tr].map(WEATHER_CLASS_IDX).astype(int).values
    y_test_labels = y_test_w[valid_te].values

    # ---------- 类别加权（power 控制强度） ----------
    if WEATHER_BALANCE_POWER > 0:
        counts = np.bincount(y_train_enc, minlength=len(WEATHER_CLASSES))
        balanced_w = len(y_train_enc) / (len(WEATHER_CLASSES) * np.maximum(counts, 1))
        w_per_class = balanced_w ** WEATHER_BALANCE_POWER
        sample_weights = w_per_class[y_train_enc].astype(np.float64)
        dtrain_w = lgb.Dataset(
            train_w[feature_cols], label=y_train_enc, weight=sample_weights,
        )
    else:
        dtrain_w = lgb.Dataset(train_w[feature_cols], label=y_train_enc)

    clf_w = train_with_progress(
        WEATHER_PARAMS, dtrain_w, WEATHER_NUM_ROUNDS, None, [], "天气分类"
    )
    clf_w.save_model(f"{MODEL_DIR}/lgbm_weather.txt")
    json.dump({"classes": WEATHER_CLASSES},
              open(f"{MODEL_DIR}/weather_classes.json", "w", encoding="utf-8"),
              ensure_ascii=False)

    proba_w = clf_w.predict(test_w[feature_cols].to_numpy())
    pred_idx = proba_w.argmax(axis=1)
    pred_labels = np.array([WEATHER_CLASSES[i] for i in pred_idx])

    acc_w       = (pred_labels == y_test_labels).mean()
    macro_f1    = f1_score(y_test_labels, pred_labels,
                           average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test_labels, pred_labels,
                           average="weighted", zero_division=0)

    vc = pd.Series(y_test_labels).value_counts()
    naive_acc = vc.iloc[0] / len(y_test_labels) if len(vc) > 0 else 0
    delta = acc_w - naive_acc

    print(render_table(
        "天气多分类模型", ["值"],
        [
            ("类别数",     [f"{len(WEATHER_CLASSES)}"], "晴/多云/小雨/大雨/雪"),
            ("加权强度",   [f"{WEATHER_BALANCE_POWER:.2f}"], "0=无, 1=完全"),
            ("模型准确率", [colored(f"{acc_w:.3f}", score_weather_delta(delta))], "整体正确率"),
            ("Macro F1",   [colored(f"{macro_f1:.3f}", score_weather_macro_f1(macro_f1))], "各类等权 F1"),
            ("Weighted F1", [f"{weighted_f1:.3f}"], "按样本数加权 F1"),
            ("基线准确率", [f"{naive_acc:.3f}"], "最多类占比，参照"),
            ("样本数",     [f"{len(y_test_labels)}"], "测试集有效样本"),
        ],
        col_widths=[8], left_width=16, note_width=24,
    ))

    print()
    _print_confusion_matrix(y_test_labels, pred_labels, WEATHER_CLASSES)
    print()
    print("分类报告（每类 precision / recall / F1）：")
    print(classification_report(
        y_test_labels, pred_labels,
        labels=WEATHER_CLASSES, zero_division=0, digits=3,
    ))