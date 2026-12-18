# 🌦️ 天气预报 (weather-forecast)

一个很小、自给自足的溧阳（江苏）每日天气预报项目。说白了就是个**个人练手项目**：
用 LightGBM 做预测，加一点特征工程，再靠 GitHub Actions 每天自动生成一个
GitHub Pages 页面，看看今天、明天天气怎么样。没有花里胡哨的基建，主打一个简单。

它会训练四个互相独立的模型：

- **`tmax` / `tmin`** — 日最高 / 最低气温（回归）
- **`rain`** — 有雨 / 无雨（二分类）
- **`weather`** — 5 类天气：晴、多云、小雨、大雨、雪

特征上同时用了**时间特征**（滞后、滚动统计、差分、季节正余弦）和**空间梯度特征**
（几个邻近城市的压力、湿度、云量、气温梯度），用来捕捉区域性的天气规律。

> 🇬🇧 English version: [README.md](README.md)

## ✨ 都有啥

- **四个模型**，各自独立调参（`tmax` 和 `tmin` 完全分开，想怎么调就怎么调）。
- **时间特征**：滞后（1/2/3/7 天）、滚动均值/最大/最小/标准差（3/7 天）、
  一阶差分、年内季节正余弦。
- **空间特征**：每个邻近城市的压力、湿度、云量、气温梯度（`<变量>_diff_<后缀>`），
  以及邻居降水滞后值。
- **增量拉数据**：从免费的 [Open-Meteo](https://open-meteo.com/) 拉取历史与预报数据，
  只补缺失日期，重复跑很省。
- **时间戳 JSON 报告**：写进 `./reports`，含完整参数、各模型指标、天气混淆矩阵和
  分类报告。终端只显示精简小结。
- **预测脚本**：预测明天，或回测任意一天并与实况对比。
- **每日自动化**：GitHub Action 拉取最新数据、重新训练、生成干净的 HTML 页面
  （今天 + 明天），发布到 GitHub Pages。

## 📁 目录结构

```
.
├── config.py              # 所有可调参数（路径、超参、阈值）
├── features.py            # 特征工程 + 天气类别定义
├── train.py               # 训练入口（命令行）
├── report.py              # 报告收集 + 终端表格渲染
├── fetch_historical.py    # 下载/补全城市数据，重建主 CSV
├── generate_page.py       # 生成 GitHub Pages 的 HTML（今天 + 明天）
├── predict/
│   ├── tomorrow.py        # 预测明天（自动补近期数据）
│   └── for_date.py        # 预测并对比指定日期
├── data/
│   ├── liyang_daily.csv   # 主数据集（溧阳 + 邻居梯度）
│   └── cities/            # 各城市原始 CSV（liyang、nanjing、xuancheng、wuxi）
├── models/                # 保存的 LightGBM 模型与阈值
├── reports/               # 带时间戳的 JSON 训练报告
├── docs/                  # GitHub Pages 输出 (index.html)
├── LICENSE                # MIT license
└── .github/workflows/     # 每日自动更新 + Pages 部署
```

## 🚀 快速开始

需要 Python ≥ 3.12，直接用 `venv`，不需要额外工具。

```bash
# 0. 创建并激活虚拟环境
python -m venv .venv
source .venv/bin/activate

# 1. 安装依赖
pip install lightgbm numpy pandas requests scikit-learn

# 2. 拉取历史数据（增量，只补缺失日期）
python fetch_historical.py --start 1960-01-01

# 3. 训练所有模型
python train.py all

# 4. 预测
python predict/tomorrow.py
python predict/for_date.py 2025-11-01
```

## 📥 拉取数据

`fetch_historical.py` 从 Open-Meteo 拉取每日观测，按城市存到 `data/cities/`。
它是**增量式**的：会读回已有日期，只请求缺失区间，重复运行很省。

```bash
# 所有城市，从 1960 到今天
python fetch_historical.py --start 1960-01-01

# 指定区间和城市
python fetch_historical.py --start 2015-01-01 --end 2025-12-31 \
    --cities nanjing wuxi
```

当前配置的邻近城市：

| 城市 | 角色 | 后缀 |
| --- | --- | --- |
| `liyang` | 主目标 | (主) |
| `nanjing` | 邻居 | `nj` |
| `xuancheng` | 邻居 | `xc` |
| `wuxi` | 邻居 | `wx` |

想加城市，在 `fetch_historical.py` 的 `CITIES` 里加一条即可，梯度列会自动生成。

## 🎓 训练

```bash
python train.py all        # tmax、tmin、rain、weather
python train.py weather    # 只训天气模型
python train.py tmax tmin  # 只训温度模型
```

模型保存在 `models/`：

- `lgbm_tmax.txt`、`lgbm_tmin.txt` — 温度回归
- `lgbm_rain.txt` — 晴雨二分类
- `lgbm_weather.txt` — 天气多分类
- `thresholds.json` — 最优降雨概率阈值
- `weather_classes.json` — 类别标签顺序

### 终端输出

短小精悍，带颜色评分（红 → 黄 → 绿 → 蓝）。完整内容写进 JSON 报告：

```
更详细的报告已存入：
  ./reports/20261218_192300.json
```

### 报告格式

每次训练写一个 `reports/YYYYMMDD_HHMMSS.json`：

```json
{
  "time": "2026-12-18 19:23:00",
  "parameter": { "data_path": "...", "temperature": {...}, "rain": {...}, "weather": {...} },
  "result": {
    "tmax": { "best_iteration": 502, "mae_model": 1.9642 },
    "tmin": { "...": "..." },
    "rain": { "threshold": 0.3238, "auc": 0.822 },
    "weather": {
      "accuracy": 0.5474,
      "macro_f1": 0.4688,
      "weighted_f1": 0.5414,
      "confusion_matrix": { "labels": ["晴", "多云", "小雨", "大雨", "雪"], "matrix": [[...]] },
      "classification_report": "..."
    }
  }
}
```

没训练的模型，`result` 里对应值为 `null`。

## 🔍 预测

### 明天

```bash
python predict/tomorrow.py
```

通过预报 API 补全近期缺失数据，然后预测明天的 `tmax`、`tmin`、降雨概率和天气类别。

### 指定日期

```bash
python predict/for_date.py 2025-11-01
```

预测该日期，并和实况放在一起对比，标出误差 / 是否正确。日期必须在本地数据里
（近期日期先跑 `fetch_historical.py`）。

## ⚙️ 配置

所有可调参数都在 `config.py`：

- **路径**：`DATA_PATH`、`MODEL_DIR`、`REPORT_DIR`。
- **数据**：`TEST_START`、`EXCLUDE`。
- **超参**（完全分开）：
  - `TMAX_PARAMS`、`TMAX_NUM_ROUNDS`、`TMAX_EARLY_STOP`
  - `TMIN_PARAMS`、`TMIN_NUM_ROUNDS`、`TMIN_EARLY_STOP`
  - `RAIN_PARAMS`、`RAIN_NUM_ROUNDS`、`RAIN_LABEL_THRESHOLD`
  - `WEATHER_PARAMS`、`WEATHER_NUM_ROUNDS`、`WEATHER_BALANCE_POWER`
- **评分阈值**：用于终端颜色徽章。

改完重跑 `train.py` 即可。

## ⚙️ 自动更新与 GitHub Pages

`.github/workflows/daily.yml` 每天定时运行（UTC cron，也支持手动触发）：

1. 拉取最新数据；
2. 重新训练模型；
3. 用 `generate_page.py` 重新生成 `docs/index.html`；
4. 把 `docs/` 发布到 GitHub Pages。

页面刻意做得朴素：两张卡片，一张**今天**、一张**明天**，显示预测的天气、气温和
降雨概率。本地预览：

```bash
python generate_page.py     # 生成 docs/index.html
```

在仓库 Settings → *Pages → Build and deployment → Source* 选 **GitHub Actions**。

## 🌐 训练结果与对比

下面数字来自一次完整的 `python train.py all`（测试集从 2020-01-01 起）。

### 当前训练结果

| 模型 | 指标 | 数值 |
| --- | --- | --- |
| `tmax` | MAE（°C） | **1.746** |
| `tmin` | MAE（°C） | **1.160** |
| `rain` | AUC | **0.861** |
| `rain` | F1 | **0.778** |
| `weather` | 准确率 | **0.621** |
| `weather` | Macro-F1 | **0.573** |
| `weather` | Weighted-F1 | **0.618** |

### 与本地基线模型对比

下面两个基线是经典的「不费脑子」预测：**持续性**（明天 = 今天）和**气候平均**
（历史同期均值 / 最多类占比）。本仓库的 LightGBM 模型在**同一测试集**上与之对比。

| 模型 | tmax MAE | tmin MAE | 晴雨准确率 | 天气准确率 |
| --- | --- | --- | --- | --- |
| **LightGBM（本仓库）** | **1.746** | **1.160** | **0.759** | **0.621** |
| 持续性（Persistence） | 2.331 | 1.713 | 0.699 | — |
| 气候平均（Climatology） | 3.335 | 2.578 | — | 0.396 |

训练模型在每一个有基线的指标上都优于两者：温度 MAE 比持续性好约 25%，天气准确率
也明显高于「最多类」占比。晴雨 AUC/F1、天气 Macro/Weighted-F1 没有标准基线，
故只在上面的「当前训练结果」表中列出。

> **关于公开全球模型：** ECMWF HRES、NOAA GFS、DWD ICON、AROME、GraphCast、
> Pangu-Weather、FengWu 都是全球 NWP / AI 模型，不会针对本项目的溧阳测试集公布
> 城市级每日 MAE / AUC，因此无法做逐数字对比。上表对比的是在**同一测试划分**下
> 的本地基线。

数据来源说明：本项目使用 **Open-Meteo**，它汇总了多个国家气象机构与模型输出；
历史数据有约 5–6 天延迟，所以近期日期从预报 API 拉取。

## 📝 说明

- 数据来自免费的 **Open-Meteo** API。
- 天气类别映射遵循 WMO 天气码（见 `features.py` 中的 `WEATHER_CODE_MAP`）。
- 终端颜色评分只是视觉辅助，JSON 报告里是原始指标。

## 📄 许可证

以 **MIT 许可证**发布，见 [LICENSE](LICENSE)。

这是个个人学习项目——随便用、随便改、随便二次开发。
