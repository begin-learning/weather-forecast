"""报告输出与终端展示工具。

- 展示：颜色、表格渲染等，供 train.py 复用；
- 报告：Report 类收集参数与各模型结果，训练结束后写入 REPORT_DIR，
  统一使用带时间的 JSON 文件（`YYYYMMDD_HHMMSS.json`）。

JSON 结构（键名统一英文）：
    {
      "time": "YYYY-MM-DD HH:MM:SS",
      "parameter": { "data_path": ..., "temperature": {...}, ... },
      "result": { "tmax": {...}, "tmin": ..., "rain": ..., "weather": {...} }
    }
其中 weather 结果额外包含混淆矩阵（confusion_matrix）与分类报告
（classification_report）。未训练的模型对应结果为 null。
"""
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

# ===================== 颜色 / 排版 =====================
BLUE_BG_WHITE = "\033[44;97m"
BLACK_BG_BLUE = "\033[40;94m"
BOLD          = "\033[1m"
RESET         = "\033[0m"
CLEAR_LINE    = "\r\033[2K"
RULE          = "\033[2m"  # 灰色细分隔线

SCORE_COLORS = {
    "糟糕": "\033[91m", "一般": "\033[93m",
    "好": "\033[92m", "极好": "\033[94m",
}

ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def strip_ansi(s):
    """去掉 ANSI 转义，用于写入纯文本报告。"""
    return ANSI_RE.sub("", s)


def dw(s):
    """按东亚字符宽度计算字符串显示宽度。"""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in strip_ansi(s))


def place(s, width, align="left"):
    """按显示宽度对齐。"""
    vis = dw(s)
    gap = max(0, width - vis)
    if align == "right":
        return " " * gap + s
    if align == "center":
        l = gap // 2
        return " " * l + s + " " * (gap - l)
    return s + " " * gap


def cell(s, width, color="", align="left"):
    """带背景色的单元格。"""
    body = place(s, width, align)
    return color + body + (RESET if color else "")


def colored(s, level):
    """按评分等级着色。"""
    c = SCORE_COLORS.get(level)
    return f"{c}{s}{RESET}" if c else s


def render_table(title, headers, rows, col_widths, left_width, note_width=28, with_note=True):
    """渲染一张带标题的表格。

    with_note=False 时省略"说明"列，用于终端极简版。
    """
    lines = []
    first = cell(title, left_width, BLUE_BG_WHITE)
    for h, w in zip(headers, col_widths):
        first += cell(h, w, BLACK_BG_BLUE, "center")
    if with_note:
        first += cell("Note", note_width, BLACK_BG_BLUE, "left")
    lines.append(first)
    for lh, vals, note in rows:
        line = cell(lh, left_width, BLACK_BG_BLUE)
        for v, w in zip(vals, col_widths):
            line += place(v, w, "right")
        if with_note:
            line += place(note, note_width, "left")
        lines.append(line)
    return "\n".join(lines)


def section(title):
    """分节标题：灰线 + 加粗彩色标题 + 灰线。"""
    w = 64
    line = "─" * w
    return f"{RULE}{line}{RESET}\n{BOLD}{BLUE_BG_WHITE}{place(title, w, 'left')}{RESET}\n{RULE}{line}{RESET}"


def build_parameters():
    """汇总当前生效的配置，作为报告的 parameter 字段。"""
    from config import (
        DATA_PATH, MODEL_DIR, REPORT_DIR, TEST_START, EXCLUDE,
        VALID_TARGETS,
        TMAX_PARAMS, TMAX_NUM_ROUNDS, TMAX_EARLY_STOP,
        TMIN_PARAMS, TMIN_NUM_ROUNDS, TMIN_EARLY_STOP,
        RAIN_PARAMS, RAIN_NUM_ROUNDS, RAIN_LABEL_THRESHOLD,
        WEATHER_PARAMS, WEATHER_NUM_ROUNDS, WEATHER_BALANCE_POWER,
        MAE_EXCELLENT, MAE_GOOD, MAE_FAIR,
        AUC_EXCELLENT, AUC_GOOD, AUC_FAIR,
        F1_EXCELLENT, F1_GOOD, F1_FAIR,
        ACC_DELTA_EXCELLENT, ACC_DELTA_FAIR,
        WEATHER_DELTA_EXCELLENT, WEATHER_DELTA_GOOD, WEATHER_DELTA_FAIR,
        WEATHER_MACRO_F1_EXCELLENT, WEATHER_MACRO_F1_GOOD, WEATHER_MACRO_F1_FAIR,
    )
    return {
        "data_path": str(DATA_PATH),
        "model_dir": str(MODEL_DIR),
        "report_dir": str(REPORT_DIR),
        "test_start": TEST_START,
        "exclude": list(EXCLUDE),
        "valid_targets": list(VALID_TARGETS),
        "temperature": {
            "tmax": {**TMAX_PARAMS, "num_rounds": TMAX_NUM_ROUNDS, "early_stop": TMAX_EARLY_STOP},
            "tmin": {**TMIN_PARAMS, "num_rounds": TMIN_NUM_ROUNDS, "early_stop": TMIN_EARLY_STOP},
        },
        "rain": {
            **RAIN_PARAMS,
            "num_rounds": RAIN_NUM_ROUNDS,
            "rain_label_threshold": RAIN_LABEL_THRESHOLD,
        },
        "weather": {
            **WEATHER_PARAMS,
            "num_rounds": WEATHER_NUM_ROUNDS,
            "balance_power": WEATHER_BALANCE_POWER,
        },
        "score_thresholds": {
            "mae": [MAE_EXCELLENT, MAE_GOOD, MAE_FAIR],
            "auc": [AUC_EXCELLENT, AUC_GOOD, AUC_FAIR],
            "f1": [F1_EXCELLENT, F1_GOOD, F1_FAIR],
            "acc_delta": [ACC_DELTA_EXCELLENT, ACC_DELTA_FAIR],
            "weather_delta": [WEATHER_DELTA_EXCELLENT, WEATHER_DELTA_GOOD, WEATHER_DELTA_FAIR],
            "weather_macro_f1": [WEATHER_MACRO_F1_EXCELLENT, WEATHER_MACRO_F1_GOOD, WEATHER_MACRO_F1_FAIR],
        },
    }


# ===================== 报告收集 / 输出 =====================
# 报告中 result 的固定键，未训练的模型保持 null
RESULT_KEYS = ("tmax", "tmin", "rain", "weather")


class Report:
    """收集参数与各模型结果，训练结束后写出带时间命名的 JSON 报告。

    文件名形如 `20261216_195030.json`，JSON 顶层字段为
    `{time, parameter, result}`，time 带时分秒。

    用法：
        report = Report(REPORT_DIR, build_parameters())
        report.add(render_table(...))          # 终端展示（不写入报告）
        report.set_result("tmax", {...})
        report.write()
    """

    def __init__(self, report_dir, parameters=None):
        self.report_dir = Path(report_dir)
        now = datetime.now()
        self.time = now.strftime("%Y-%m-%d %H:%M:%S")
        self.stamp = now.strftime("%Y%m%d_%H%M%S")   # 文件名用
        self.parameters = dict(parameters or {})
        self.results = {key: None for key in RESULT_KEYS}
        self.blocks = []          # 终端展示用文本块

    # ---------- 收集 ----------
    def add(self, text=""):
        """打印一段文本到终端（不写入 JSON 报告）。"""
        print(text)
        self.blocks.append(text)

    def set_result(self, target, value):
        """记录某个模型的结果；target 必须是 RESULT_KEYS 之一。"""
        if target in RESULT_KEYS:
            self.results[target] = value

    # ---------- 输出 ----------
    @property
    def path(self):
        return self.report_dir / f"{self.stamp}.json"

    def write(self):
        """写出 `YYYYMMDD_HHMMSS.json` 并返回路径。"""
        self.report_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "time": self.time,
            "parameter": self.parameters,
            "result": self.results,
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return self.path
