"""训练配置：所有可调参数集中在此文件，方便微调而无需改动 train.py。

修改本文件后重新运行 `uv run python train.py [all|tmax|tmin|rain|weather]`
即可生效。参数按"路径 / 数据 / 各模型 / 进度条 / 评分阈值"分组。

还支持 JSON 覆盖（图形化微调工具使用）：
- 同目录下的 `config.override.json` 会覆盖同名参数（dict 做深合并）；
- 环境变量 `WEATHER_CONFIG_OVERRIDE` 指向的 JSON 文件会在训练时临时覆盖，
  适合"临时调参、不落盘"的场景。
"""
import json as _json
import os as _os
from pathlib import Path

# ===================== 路径配置 =====================
BASE_DIR   = Path(__file__).resolve().parent
DATA_PATH  = BASE_DIR / "data" / "liyang_daily.csv"
MODEL_DIR  = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"          # 每次训练的报告输出目录

# ===================== 数据配置 =====================
TEST_START = "2020-01-01"                   # 该日期起作为测试集

# 不参与建模的列（目标列 + 原始观测列）
EXCLUDE = (
    "date",
    "tmax", "tmin", "precip", "weather_code",
    "cloud_cover", "humidity", "pressure", "wind_max", "wetbulb",
)

# ===================== 训练目标 =====================
# 支持的模型目标，命令行按此校验与排序
VALID_TARGETS = ("tmax", "tmin", "rain", "weather")

# ===================== 温度回归 =====================
TEMP_PARAMS = dict(
    objective="regression", max_depth=6, num_leaves=31,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=80, reg_lambda=1.0, random_state=42, verbose=-1,
)
TEMP_NUM_ROUNDS  = 1500
TEMP_EARLY_STOP  = 80

# ===================== 晴雨二分类 =====================
RAIN_PARAMS = dict(
    objective="binary", max_depth=3, num_leaves=31,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=80, reg_lambda=1.0, random_state=42, verbose=-1,
)
RAIN_NUM_ROUNDS     = 600
RAIN_LABEL_THRESHOLD = 0.1                # 降水量 > 该值判为雨天

# ===================== 天气多分类（单级 5 类） =====================
# 晴/多云/小雨/大雨/雪，取自 features.ALL_CLASSES
WEATHER_BALANCE_POWER = 0.5               # 类别加权强度：0=不加权，1=完全加权，0.5=平方根（推荐）
WEATHER_PARAMS = dict(
    objective="multiclass",
    max_depth=6, num_leaves=31,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=50, reg_lambda=1.0,
    random_state=42, verbose=-1,
)
WEATHER_NUM_ROUNDS = 800

# ===================== 进度条 =====================
PROGRESS_BAR_WIDTH     = 10
PROGRESS_REFRESH_EVERY = 50

# ===================== 评分阈值 =====================
# 数值越小越好
MAE_EXCELLENT, MAE_GOOD, MAE_FAIR = 1.5, 2.2, 3.0
# 数值越大越好
AUC_EXCELLENT, AUC_GOOD, AUC_FAIR = 0.85, 0.75, 0.65
F1_EXCELLENT,  F1_GOOD,  F1_FAIR  = 0.75, 0.65, 0.55
# 相对基线的增量（越大越好）
ACC_DELTA_EXCELLENT, ACC_DELTA_FAIR = 0.02, -0.05
WEATHER_DELTA_EXCELLENT, WEATHER_DELTA_GOOD, WEATHER_DELTA_FAIR = 0.25, 0.15, 0.05
WEATHER_MACRO_F1_EXCELLENT, WEATHER_MACRO_F1_GOOD, WEATHER_MACRO_F1_FAIR = 0.55, 0.40, 0.25


# ===================== JSON 覆盖（图形化微调工具） =====================
_OVERRIDE_PATH = BASE_DIR / "config.override.json"


def _read_override(path):
    """读取覆盖 JSON；文件缺失或格式错误时返回空字典。"""
    try:
        with open(path, encoding="utf-8") as fh:
            data = _json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _deep_merge(base, extra):
    """把 extra 深合并到 base 副本上（dict 递归合并，其余直接覆盖）。"""
    out = dict(base)
    for key, value in extra.items():
        if isinstance(out.get(key), dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _apply_override(override):
    """用 JSON 覆盖值替换同名全局变量。未知键忽略，避免污染命名空间。"""
    for key, value in override.items():
        if key not in globals():
            continue
        current = globals()[key]
        if isinstance(current, dict) and isinstance(value, dict):
            globals()[key] = _deep_merge(current, value)
        else:
            globals()[key] = value


_override = _read_override(_OVERRIDE_PATH)

# 环境变量指向的覆盖文件优先级更高，用于临时调参、不落盘
_env_path = _os.environ.get("WEATHER_CONFIG_OVERRIDE")
if _env_path:
    _override = {**_override, **_read_override(_os.path.join(BASE_DIR, _env_path))}

_apply_override(_override)


def reload_config():
    """重新执行本模块，使 config.override.json 的变化立即生效。

    供图形化微调工具在保存覆盖配置后刷新内存中的配置；训练脚本无需调用。
    """
    import importlib
    import sys
    importlib.reload(sys.modules[__name__])
