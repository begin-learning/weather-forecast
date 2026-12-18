"""训练配置：所有可调参数集中在此文件，方便微调而无需改动 train.py。

修改本文件后重新运行 `uv run python train.py [all|tmax|tmin|rain|weather]`
即可生效。参数按"路径 / 数据 / 各模型 / 进度条 / 评分阈值"分组。
"""
from pathlib import Path

from features import NEIGHBOR_GRADIENT_COLS

# ===================== 路径配置 =====================
BASE_DIR   = Path(__file__).resolve().parent
DATA_PATH  = BASE_DIR / "data" / "liyang_daily.csv"
MODEL_DIR  = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"          # 每次训练的报告输出目录

# ===================== 数据配置 =====================
TEST_START = "2020-01-01"                   # 该日期起作为测试集

# 不参与建模的列（目标列 + 原始观测列 + 邻居梯度原始列）
EXCLUDE = (
    "date",
    "tmax", "tmin", "precip", "weather_code",
    "cloud_cover", "humidity", "pressure", "wind_max", "wetbulb",
    *NEIGHBOR_GRADIENT_COLS,                # 邻居梯度原始值（用 lag/roll 版本）
)

# ===================== 训练目标 =====================
VALID_TARGETS = ("tmax", "tmin", "rain", "weather")

# ===================== 最高温回归 =====================
TMAX_PARAMS = dict(
    objective="regression", max_depth=6, num_leaves=23,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=80, reg_lambda=1.0, random_state=42, verbose=-1,
)
TMAX_NUM_ROUNDS  = 1500
TMAX_EARLY_STOP  = 80

# ===================== 最低温回归 =====================
TMIN_PARAMS = dict(
    objective="regression", max_depth=6, num_leaves=23,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=80, reg_lambda=1.0, random_state=42, verbose=-1,
)
TMIN_NUM_ROUNDS  = 1500
TMIN_EARLY_STOP  = 80

# ===================== 晴雨二分类 =====================
RAIN_PARAMS = dict(
    objective="binary", max_depth=3, num_leaves=31,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=80, reg_lambda=1.0, random_state=42, verbose=-1,
)
RAIN_NUM_ROUNDS      = 600
RAIN_LABEL_THRESHOLD = 0.1

# ===================== 天气多分类（单级 5 类） =====================
WEATHER_BALANCE_POWER = 1.0     # 类别加权强度：0=不加权，1=完全加权，0.5=平方根（推荐）
WEATHER_PARAMS = dict(
    objective="multiclass",
    max_depth=11, num_leaves=31,
    learning_rate=0.03,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    min_data_in_leaf=80, reg_lambda=1.0,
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
