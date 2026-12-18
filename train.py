import json
import sys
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
from config import (
    DATA_PATH, MODEL_DIR, REPORT_DIR, TEST_START, EXCLUDE,
    VALID_TARGETS,
    TMAX_PARAMS, TMAX_NUM_ROUNDS, TMAX_EARLY_STOP,
    TMIN_PARAMS, TMIN_NUM_ROUNDS, TMIN_EARLY_STOP,
    RAIN_PARAMS, RAIN_NUM_ROUNDS, RAIN_LABEL_THRESHOLD,
    WEATHER_BALANCE_POWER, WEATHER_PARAMS, WEATHER_NUM_ROUNDS,
    PROGRESS_BAR_WIDTH, PROGRESS_REFRESH_EVERY,
    MAE_EXCELLENT, MAE_GOOD, MAE_FAIR,
    AUC_EXCELLENT, AUC_GOOD, AUC_FAIR,
    F1_EXCELLENT, F1_GOOD, F1_FAIR,
    ACC_DELTA_EXCELLENT, ACC_DELTA_FAIR,
    WEATHER_DELTA_EXCELLENT, WEATHER_DELTA_GOOD, WEATHER_DELTA_FAIR,
    WEATHER_MACRO_F1_EXCELLENT, WEATHER_MACRO_F1_GOOD, WEATHER_MACRO_F1_FAIR,
)
from report import (
    Report, render_table, colored,
    section,
    build_parameters,
    CLEAR_LINE, RESET,
)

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

# ===================== 报告收集 =====================
report = Report(REPORT_DIR, build_parameters())
report.parameters["targets"] = list(TARGETS)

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

# 数据集信息仅写入 JSON 报告，不在终端展示
report.parameters["dataset"] = {
    "train_samples": int(len(train)),
    "test_samples":  int(len(test)),
    "num_features":  int(len(feature_cols)),
}
report.add("")

# ===================== 温度回归 =====================
temp_targets = [t for t in ("tmax", "tmin") if t in TARGETS]
if temp_targets:
    report.add(section("Temperature regression"))
    models, best_iter = {}, {}
    for target in temp_targets:
        label = target
        # tmax / tmin 参数完全分离
        if target == "tmax":
            params, rounds, early = TMAX_PARAMS, TMAX_NUM_ROUNDS, TMAX_EARLY_STOP
        else:
            params, rounds, early = TMIN_PARAMS, TMIN_NUM_ROUNDS, TMIN_EARLY_STOP
        dtrain = lgb.Dataset(train[feature_cols], label=train[target])
        dval   = lgb.Dataset(test[feature_cols],  label=test[target], reference=dtrain)
        booster = train_with_progress(
            params, dtrain, rounds, [dval],
            [lgb.early_stopping(early, verbose=False)],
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

    headers = ["tmax" if t == "tmax" else "tmin" for t in temp_targets]
    col_widths = [9] * len(temp_targets)
    rows = [
        ("Best iteration", [f"{best_iter[t]}" for t in temp_targets], ""),
        ("Model MAE",
         [colored(f"{metrics[t]['mae_model']:.3f}", score_mae(metrics[t]['mae_model']))
          for t in temp_targets],
         ""),
        ("Persistent MAE",
         [f"{metrics[t]['mae_persist']:.3f}" for t in temp_targets],
         ""),
        ("Climate MAE",
         [f"{metrics[t]['mae_clim']:.3f}" for t in temp_targets],
         ""),
    ]
    report.add(render_table(
        "Temperature regression", headers, rows,
        col_widths=col_widths, left_width=16, with_note=False,
    ))
    report.add("")
    for t in temp_targets:
        report.set_result(
            t,
            {
                "best_iteration": int(best_iter[t]),
                "mae_model":     round(float(metrics[t]["mae_model"]), 4),
                "mae_persist":   round(float(metrics[t]["mae_persist"]), 4),
                "mae_clim":      round(float(metrics[t]["mae_clim"]), 4),
            },
        )

# ===================== 晴雨二分类 =====================
if "rain" in TARGETS:
    report.add(section("Rain binary classification"))
    rain_train = (train["precip"] > RAIN_LABEL_THRESHOLD).astype(int)
    rain_test  = (test["precip"]  > RAIN_LABEL_THRESHOLD).astype(int)

    dtrain_c = lgb.Dataset(train[feature_cols], label=rain_train)
    clf = train_with_progress(
        RAIN_PARAMS, dtrain_c, RAIN_NUM_ROUNDS, None, [], "rain"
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

    report.add(render_table(
        "Rain binary classification", ["rain"],
        [
            ("Threshold",         [f"{best_thr:.3f}"], ""),
            ("AUC",               [colored(f"{auc:.3f}", score_auc(auc))], ""),
            ("F1",                [colored(f"{f1s[best_idx]:.3f}", score_f1(f1s[best_idx]))], ""),
            ("Accuracy",          [colored(f"{acc_model:.3f}", score_acc_delta(acc_model, acc_persist))], ""),
            ("Baseline accuracy", [f"{acc_persist:.3f}"], ""),
        ],
        col_widths=[8], left_width=20, with_note=False,
    ))
    report.add("")
    report.set_result("rain", {
        "threshold":         round(best_thr, 4),
        "auc":               round(float(auc), 4),
        "f1":                round(float(f1s[best_idx]), 4),
        "accuracy":          round(float(acc_model), 4),
        "baseline_accuracy": round(float(acc_persist), 4),
    })

# ===================== 天气多分类（单级 5 类） =====================
if "weather" in TARGETS:
    report.add(section("Weather multiclass classification"))
    WEATHER_CLASSES   = list(ALL_CLASSES)
    WEATHER_CLASS_IDX = {c: i for i, c in enumerate(WEATHER_CLASSES)}
    # num_class 依赖类别数，运行时补充
    WEATHER_PARAMS_RUN = dict(WEATHER_PARAMS, num_class=len(WEATHER_CLASSES))

    train_w = train.reset_index(drop=True)
    test_w  = test.reset_index(drop=True)

    # 直接从已按行对齐的 train/test 的 weather_code 取标签，不依赖全局 feat 的索引。
    # 原因：温度回归段会执行 test = test.merge(...)，merge 会把 test 的索引重置为
    # 0..N-1，此时再用 y_all.loc[test.index] 会取到 feat 前 N 行（训练期）的标签，
    # 造成行错位，导致"单独训练 weather"与"全部训练"的标签不一致。
    y_train_w = train["weather_code"].map(WEATHER_CODE_MAP)
    y_test_w  = test["weather_code"].map(WEATHER_CODE_MAP)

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
        WEATHER_PARAMS_RUN, dtrain_w, WEATHER_NUM_ROUNDS, None, [], "weather"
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

    report.add(render_table(
        "Weather multiclass classification", ["weather"],
        [
            ("Classes",         [f"{len(WEATHER_CLASSES)}"], ""),
            ("Balance power",   [f"{WEATHER_BALANCE_POWER:.2f}"], ""),
            ("Accuracy",        [colored(f"{acc_w:.3f}", score_weather_delta(delta))], ""),
            ("Macro F1",        [colored(f"{macro_f1:.3f}", score_weather_macro_f1(macro_f1))], ""),
            ("Weighted F1",     [f"{weighted_f1:.3f}"], ""),
            ("Baseline accuracy", [f"{naive_acc:.3f}"], ""),
            ("Samples",         [f"{len(y_test_labels)}"], ""),
        ],
        col_widths=[8], left_width=18, with_note=False,
    ))
    report.add("")
    # 混淆矩阵与分类报告只写入 JSON 报告，不在终端展示
    report.set_result("weather", {
        "accuracy":          round(float(acc_w), 4),
        "macro_f1":          round(float(macro_f1), 4),
        "weighted_f1":       round(float(weighted_f1), 4),
        "baseline_accuracy": round(float(naive_acc), 4),
        "class_count":       int(len(WEATHER_CLASSES)),
        "balance_power":     WEATHER_BALANCE_POWER,
        "confusion_matrix": {
            "labels": list(WEATHER_CLASSES),
            "matrix": confusion_matrix(y_test_labels, pred_labels,
                                       labels=WEATHER_CLASSES).tolist(),
        },
        "classification_report": classification_report(
            y_test_labels, pred_labels,
            labels=WEATHER_CLASSES, zero_division=0, digits=3,
        ),
    })

# ===================== 写出报告 =====================
report_path = report.write()
print(f"{RESET}更详细的报告已存入：\n  ./reports/{report_path.name}")
