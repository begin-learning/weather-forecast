"""报告输出与终端展示工具。

- 展示：颜色、表格渲染、分节标题等，供 train.py 复用；
- 报告：Report 类收集参数与各模型结果，训练结束后写入 REPORT_DIR，
  统一使用带时间的 JSON 文件（`YYYYMMDD_HHMMSS.json`），同一份报告覆盖同名的旧报告。

报告结构：
    {
      "time": "YYYY-MM-DD HH:MM:SS",
      "parameter": { ...本次训练生效的参数... },
      "result": { "tmax": {...} | null, "tmin": ..., "rain": ..., "weather": ... }
    }
未训练的模型对应结果为 null。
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


def render_table(title, headers, rows, col_widths, left_width, note_width=28):
    """渲染一张带标题的表格。"""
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


def banner(title, subtitle=None):
    """报告顶部的横幅标题。"""
    w = 64
    line = "█" * w
    out = [f"{BOLD}{line}{RESET}", f"{BOLD}{BLUE_BG_WHITE}{place(title, w, 'center')}{RESET}", f"{BOLD}{line}{RESET}"]
    if subtitle:
        out.append(subtitle)
    out.append("")
    return "\n".join(out)


def section(title):
    """分节标题：灰线 + 加粗彩色标题 + 灰线。"""
    w = 64
    line = "─" * w
    return f"{RULE}{line}{RESET}\n{BOLD}{BLUE_BG_WHITE}{place(title, w, 'left')}{RESET}\n{RULE}{line}{RESET}"


def build_parameters():
    """汇总当前生效的配置，作为报告的 parameter 字段。

    先刷新 config（重新应用覆盖配置），再读取，确保报告记录的是本次实际生效值。
    """
    import config as _config
    _config.reload_config()
    from config import (
        DATA_PATH, MODEL_DIR, REPORT_DIR, TEST_START, EXCLUDE,
        VALID_TARGETS,
        TEMP_PARAMS, TEMP_NUM_ROUNDS, TEMP_EARLY_STOP,
        RAIN_PARAMS, RAIN_NUM_ROUNDS, RAIN_LABEL_THRESHOLD,
        WEATHER_PARAMS, WEATHER_NUM_ROUNDS, WEATHER_BALANCE_POWER,
        PROGRESS_BAR_WIDTH, PROGRESS_REFRESH_EVERY,
        MAE_EXCELLENT, MAE_GOOD, MAE_FAIR,
        AUC_EXCELLENT, AUC_GOOD, AUC_FAIR,
        F1_EXCELLENT, F1_GOOD, F1_FAIR,
        ACC_DELTA_EXCELLENT, ACC_DELTA_FAIR,
        WEATHER_DELTA_EXCELLENT, WEATHER_DELTA_GOOD, WEATHER_DELTA_FAIR,
        WEATHER_MACRO_F1_EXCELLENT, WEATHER_MACRO_F1_GOOD, WEATHER_MACRO_F1_FAIR,
    )
    return {
        "数据路径": str(DATA_PATH),
        "模型目录": str(MODEL_DIR),
        "报告目录": str(REPORT_DIR),
        "测试集起点": TEST_START,
        "排除列": list(EXCLUDE),
        "支持目标": list(VALID_TARGETS),
        "温度回归": {
            **TEMP_PARAMS,
            "轮数": TEMP_NUM_ROUNDS,
            "早停": TEMP_EARLY_STOP,
        },
        "晴雨二分类": {
            **RAIN_PARAMS,
            "轮数": RAIN_NUM_ROUNDS,
            "降水阈值": RAIN_LABEL_THRESHOLD,
        },
        "天气多分类": {
            **WEATHER_PARAMS,
            "轮数": WEATHER_NUM_ROUNDS,
            "加权强度": WEATHER_BALANCE_POWER,
        },
        "进度条": {"宽度": PROGRESS_BAR_WIDTH, "刷新间隔": PROGRESS_REFRESH_EVERY},
        "评分阈值": {
            "MAE": [MAE_EXCELLENT, MAE_GOOD, MAE_FAIR],
            "AUC": [AUC_EXCELLENT, AUC_GOOD, AUC_FAIR],
            "F1": [F1_EXCELLENT, F1_GOOD, F1_FAIR],
            "ACC_DELTA": [ACC_DELTA_EXCELLENT, ACC_DELTA_FAIR],
            "WEATHER_DELTA": [WEATHER_DELTA_EXCELLENT, WEATHER_DELTA_GOOD, WEATHER_DELTA_FAIR],
            "WEATHER_MACRO_F1": [WEATHER_MACRO_F1_EXCELLENT, WEATHER_MACRO_F1_GOOD, WEATHER_MACRO_F1_FAIR],
        },
    }


def build_editable_parameters():
    """返回以 config 变量名组织的可调参数，供微调表单直接编辑。

    与 build_parameters() 的区别：键名对齐 config 全局变量，便于直接作为
    config.override.json 的覆盖内容。
    """
    import config as _config
    _config.reload_config()
    from config import (
        TEST_START,
        TEMP_NUM_ROUNDS, TEMP_EARLY_STOP, TEMP_PARAMS,
        RAIN_NUM_ROUNDS, RAIN_LABEL_THRESHOLD, RAIN_PARAMS,
        WEATHER_NUM_ROUNDS, WEATHER_BALANCE_POWER, WEATHER_PARAMS,
    )
    return {
        "TEST_START": TEST_START,
        "TEMP_NUM_ROUNDS": TEMP_NUM_ROUNDS,
        "TEMP_EARLY_STOP": TEMP_EARLY_STOP,
        "TEMP_PARAMS": dict(TEMP_PARAMS),
        "RAIN_NUM_ROUNDS": RAIN_NUM_ROUNDS,
        "RAIN_LABEL_THRESHOLD": RAIN_LABEL_THRESHOLD,
        "RAIN_PARAMS": dict(RAIN_PARAMS),
        "WEATHER_NUM_ROUNDS": WEATHER_NUM_ROUNDS,
        "WEATHER_BALANCE_POWER": WEATHER_BALANCE_POWER,
        "WEATHER_PARAMS": dict(WEATHER_PARAMS),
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
