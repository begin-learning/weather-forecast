#!/usr/bin/env python3
"""图形化微调工具（基于 Python 标准库，单文件提供服务）。

启动：
    uv run python tuning_server.py [端口]      # 默认 8000
然后在浏览器打开 http://127.0.0.1:8000

界面为"平行对比表格"：每一竖列代表一次训练（含编号、训练、保存按钮），
行分"参数"与"结果"两组，参数行中与当前保存值不同的单元格会高亮，
训练完成后填充结果行（普通行 #333，关键行 #555 并按红→黄→绿→蓝打分着色）。

实现说明：
- 仅用标准库 http.server，无需额外依赖；
- 训练在后台子进程执行，不阻塞页面；同一时间只允许一个任务；
- 临时调参通过环境变量 WEATHER_CONFIG_OVERRIDE 指向临时 JSON 实现，
  由 config.py 在导入时覆盖同名参数；保存按钮则写入 config.override.json。
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from report import build_editable_parameters, build_parameters

BASE_DIR   = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
OVERRIDE   = BASE_DIR / "config.override.json"

DEFAULT_PORT = 8000
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\r")


# ===================== 训练任务状态 =====================
class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = "idle"          # idle / running / done / failed
        self.column = None
        self.targets = []
        self.persist = False
        self.started = None
        self.finished = None
        self.returncode = None
        self.log = []

    def snapshot(self):
        with self.lock:
            return {
                "state": self.state,
                "column": self.column,
                "targets": self.targets,
                "persist": self.persist,
                "started": self.started,
                "finished": self.finished,
                "returncode": self.returncode,
                "log": list(self.log)[-500:],
            }

    def append_log(self, line):
        with self.lock:
            self.log.append(line)
            if len(self.log) > 2000:
                self.log = self.log[-1000:]


job = Job()


def latest_report():
    """读取最新一份带时间命名的 JSON 报告。"""
    if not REPORT_DIR.exists():
        return None
    files = sorted(REPORT_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None
    try:
        return json.loads(files[0].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_training(column, targets, override, persist):
    """后台线程：写入覆盖配置并执行 train.py。"""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", prefix="weather_override_", delete=False,
            encoding="utf-8", dir=str(BASE_DIR),
        ) as fh:
            json.dump(override, fh, ensure_ascii=False)
            tmp_path = fh.name

        if persist:
            OVERRIDE.write_text(json.dumps(override, ensure_ascii=False, indent=2),
                                encoding="utf-8")

        env = dict(os.environ)
        env["WEATHER_CONFIG_OVERRIDE"] = tmp_path

        with job.lock:
            job.state = "running"
            job.column = column
            job.targets = list(targets)
            job.persist = bool(persist)
            job.started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            job.finished = None
            job.returncode = None
            job.log = []

        job.append_log(f"[列 {column}] python train.py {' '.join(targets)}"
                       f"{'（持久化）' if persist else '（不保存）'}")

        cmd = [sys.executable, "train.py", *targets]
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(BASE_DIR), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
        except OSError as exc:
            job.append_log(f"[错误] 启动训练失败：{exc}")
            with job.lock:
                job.state = "failed"
                job.finished = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return

        for raw in proc.stdout:
            line = ANSI_RE.sub("", raw).rstrip()
            if line:
                job.append_log(line)
        code = proc.wait()

        with job.lock:
            job.state = "done" if code == 0 else "failed"
            job.returncode = code
            job.finished = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ===================== HTTP 处理 =====================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>天气模型 · 平行对比调参</title>
<style>
  :root{ --bg:#222; --fg:#eee; --line:#333; --panel:#2a2a2a; --dim:#888; }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);font-size:13px;
       font-family:"Segoe UI","PingFang SC","Microsoft YaHei",system-ui,sans-serif}
  header{display:flex;align-items:center;justify-content:space-between;gap:12px;
         padding:10px 16px;background:#1c1c1c;border-bottom:1px solid var(--line)}
  header h1{margin:0;font-size:15px;font-weight:600}
  header h1 span{color:#4aa3ff}
  .status{font-size:12px;color:var(--dim);display:flex;align-items:center;gap:8px}
  .dot{width:9px;height:9px;border-radius:50%;background:var(--dim)}
  .dot.run{background:#f59e0b;animation:p 1s infinite}
  .dot.done{background:#22c55e}
  .dot.fail{background:#ef4444}
  @keyframes p{0%,100%{opacity:1}50%{opacity:.3}}
  .wrap{padding:14px;overflow:auto}
  .scroll{max-height:calc(100vh - 110px);overflow:auto;border:1px solid var(--line);
          border-radius:8px;background:var(--bg)}
  table{border-collapse:separate;border-spacing:0;width:max-content;min-width:100%}
  th,td{border-right:1px solid var(--line);border-bottom:1px solid var(--line);
        padding:2px 8px;font-size:12px;line-height:1.4;white-space:nowrap;
        background:transparent}
  thead th{position:sticky;top:0;background:var(--panel);z-index:2;
           padding:4px 8px;text-align:center;vertical-align:middle}
  thead th.corner{text-align:left;position:sticky;top:0;left:0;z-index:3;
                  background:var(--panel);min-width:150px}
  tbody th.lab,tbody td.lab{position:sticky;left:0;background:#262626;z-index:1;
                            text-align:left;font-weight:500}
  tbody tr.sec td{background:#1f1f1f;font-weight:600;color:#4aa3ff;
                  padding:2px 8px;font-size:11px;letter-spacing:.04em}
  .no{font-weight:700;color:#4aa3ff;margin-right:6px}
  .btns{display:flex;gap:4px;justify-content:center}
  .btn{padding:2px 8px;border-radius:5px;border:1px solid var(--line);cursor:pointer;
       background:#333;color:var(--fg);font-size:11px}
  .btn:hover{background:#3f3f3f;border-color:#555}
  .btn:disabled{opacity:.4;cursor:not-allowed}
  .btn.primary{background:#1e6fd9;border-color:#1e6fd9;color:#fff}
  .btn.primary:hover{background:#2a83f0}
  .addcol{min-width:90px}
  input.param{width:100%;background:transparent;color:var(--fg);border:1px solid transparent;
              border-radius:4px;padding:1px 4px;font-size:12px;font-family:inherit}
  input.param:hover{border-color:#444}
  input.param:focus{outline:none;border-color:#4aa3ff;background:#2c2c2c}
  td.pcell.diff{background:#4a3a1a}
  td.rcell{color:var(--dim);text-align:center}
  td.rcell.filled{background:#333;color:var(--fg)}
  td.rcell.filled.key{background:#555;font-weight:600}
  .lab.model{font-weight:600;color:#fff;padding-top:3px;padding-bottom:3px;white-space:nowrap}
  .lab.child{padding-left:26px}
  .mname{margin-right:6px}
  .mcell{background:transparent}
  input[type=checkbox]{accent-color:#4aa3ff;width:14px;height:14px;
                       vertical-align:middle;margin-left:8px;cursor:pointer}
  .legend{display:flex;gap:14px;align-items:center;margin-top:10px;font-size:11px;color:var(--dim)}
  .sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px}
</style>
</head>
<body>
<header>
  <h1>当地天气预测 · <span>平行对比调参</span></h1>
  <div class="status"><span class="dot" id="dot"></span><span id="msg">空闲</span></div>
</header>
<div class="wrap">
  <div class="scroll" id="scroll">
    <table id="tbl"><thead id="thead"></thead><tbody id="tbody"></tbody></table>
  </div>
  <div class="legend">
    <span><span class="sw" style="background:#4a3a1a"></span>与当前保存不同</span>
    <span><span class="sw" style="background:#333"></span>结果已填充</span>
    <span><span class="sw" style="background:#555"></span>关键数据（红→黄→绿→蓝）</span>
  </div>
</div>

<script>
// ---------- 共用参数行 ----------
const TEMP_ROWS = [
  {label:"训练轮数", path:"TEMP_NUM_ROUNDS", type:"number"},
  {label:"早停耐心", path:"TEMP_EARLY_STOP", type:"number"},
  {label:"学习率",     path:"TEMP_PARAMS.learning_rate", type:"number"},
  {label:"最大深度",   path:"TEMP_PARAMS.max_depth", type:"number"},
  {label:"叶子数",     path:"TEMP_PARAMS.num_leaves", type:"number"},
  {label:"行子采样",   path:"TEMP_PARAMS.subsample", type:"number"},
  {label:"列子采样",   path:"TEMP_PARAMS.colsample_bytree", type:"number"},
  {label:"叶子最小样本", path:"TEMP_PARAMS.min_data_in_leaf", type:"number"},
  {label:"正则化 λ",  path:"TEMP_PARAMS.reg_lambda", type:"number"},
  {label:"随机种子",   path:"TEMP_PARAMS.random_state", type:"number"},
];
const RAIN_ROWS = [
  {label:"训练轮数", path:"RAIN_NUM_ROUNDS", type:"number"},
  {label:"降水阈值", path:"RAIN_LABEL_THRESHOLD", type:"number"},
  {label:"学习率",     path:"RAIN_PARAMS.learning_rate", type:"number"},
  {label:"最大深度",   path:"RAIN_PARAMS.max_depth", type:"number"},
  {label:"叶子数",     path:"RAIN_PARAMS.num_leaves", type:"number"},
  {label:"行子采样",   path:"RAIN_PARAMS.subsample", type:"number"},
  {label:"列子采样",   path:"RAIN_PARAMS.colsample_bytree", type:"number"},
  {label:"叶子最小样本", path:"RAIN_PARAMS.min_data_in_leaf", type:"number"},
  {label:"正则化 λ",  path:"RAIN_PARAMS.reg_lambda", type:"number"},
  {label:"随机种子",   path:"RAIN_PARAMS.random_state", type:"number"},
];
const WEATHER_ROWS = [
  {label:"训练轮数", path:"WEATHER_NUM_ROUNDS", type:"number"},
  {label:"加权强度", path:"WEATHER_BALANCE_POWER", type:"number"},
  {label:"学习率",     path:"WEATHER_PARAMS.learning_rate", type:"number"},
  {label:"最大深度",   path:"WEATHER_PARAMS.max_depth", type:"number"},
  {label:"叶子数",     path:"WEATHER_PARAMS.num_leaves", type:"number"},
  {label:"行子采样",   path:"WEATHER_PARAMS.subsample", type:"number"},
  {label:"列子采样",   path:"WEATHER_PARAMS.colsample_bytree", type:"number"},
  {label:"叶子最小样本", path:"WEATHER_PARAMS.min_data_in_leaf", type:"number"},
  {label:"正则化 λ",  path:"WEATHER_PARAMS.reg_lambda", type:"number"},
  {label:"随机种子",   path:"WEATHER_PARAMS.random_state", type:"number"},
];

// ---------- 参数分组（左侧树：模型父行 + 该模型参数子行） ----------
const PARAM_GROUPS = [
  {key:"tmax",   name:"最高温",   rows:TEMP_ROWS},
  {key:"tmin",   name:"最低温",   rows:TEMP_ROWS},
  {key:"rain",   name:"晴雨二分类", rows:RAIN_ROWS},
  {key:"weather", name:"天气多分类", rows:WEATHER_ROWS},
];

// ---------- 结果分组（左侧树：模型父行 + 该模型结果子行） ----------
const RESULT_GROUPS = [
  {key:"tmax", name:"最高温", rows:[
    {label:"早停", path:"tmax.best_iteration"},
    {label:"模型MAE", path:"tmax.mae_model", scored:"mae"},
    {label:"持续性MAE", path:"tmax.mae_persist"},
    {label:"气候MAE", path:"tmax.mae_clim"},
  ]},
  {key:"tmin", name:"最低温", rows:[
    {label:"早停", path:"tmin.best_iteration"},
    {label:"模型MAE", path:"tmin.mae_model", scored:"mae"},
    {label:"持续性MAE", path:"tmin.mae_persist"},
    {label:"气候MAE", path:"tmin.mae_clim"},
  ]},
  {key:"rain", name:"晴雨二分类", rows:[
    {label:"最优阈值", path:"rain.threshold"},
    {label:"AUC", path:"rain.auc", scored:"auc"},
    {label:"F1", path:"rain.f1", scored:"f1"},
    {label:"准确率", path:"rain.accuracy", scored:"acc"},
    {label:"基线准确率", path:"rain.baseline_accuracy"},
  ]},
  {key:"weather", name:"天气多分类", rows:[
    {label:"准确率", path:"weather.accuracy", scored:"acc"},
    {label:"Macro F1", path:"weather.macro_f1", scored:"macro_f1"},
    {label:"Weighted F1", path:"weather.weighted_f1", scored:"f1"},
    {label:"基线准确率", path:"weather.baseline_accuracy"},
    {label:"类别数", path:"weather.class_count"},
    {label:"加权强度", path:"weather.balance_power"},
  ]},
];

// ---------- 打分：metric -> {方向, 阈值组名} ----------
const SCORING = {
  mae:      {dir:"lower", group:"MAE"},
  auc:      {dir:"higher", group:"AUC"},
  f1:       {dir:"higher", group:"F1"},
  acc:      {dir:"higher", group:"F1"},
  macro_f1: {dir:"higher", group:"WEATHER_MACRO_F1"},
};
const COLOR_STOPS = [
  [0.0, [239, 68, 68]],   // 红
  [0.4, [250, 204, 21]],  // 黄
  [0.7, [34, 197, 94]],   // 绿
  [1.0, [59, 130, 246]],  // 蓝
];

// ---------- 状态 ----------
let state = {
  saved: null,        // 当前保存的参数
  scoring: null,      // 阈值
  columns: [],        // 各训练列（每列含自己的参数与模型勾选）
  nextId: 1,
};

// 每个列默认勾选的模型
const DEFAULT_MODELS = {tmax:true, tmin:true, rain:true, weather:true};

function getPath(obj, path){
  return path.split(".").reduce((o,k)=> (o==null?undefined:o[k]), obj);
}
// 按点号路径写入（自动补齐中间层对象，避免把 "A.B" 当成字面量键）
function setPath(obj, path, value){
  const keys = path.split(".");
  let o = obj;
  for(let i=0;i<keys.length-1;i++){
    if(typeof o[keys[i]]!=="object" || o[keys[i]]===null) o[keys[i]] = {};
    o = o[keys[i]];
  }
  o[keys[keys.length-1]] = value;
}
function num(v){ if(v===""||v==null) return null; const n=Number(v); return Number.isFinite(n)?n:v; }
function diff(a,b){
  const na=Number(a), nb=Number(b);
  if(a!==""&&b!==""&&Number.isFinite(na)&&Number.isFinite(nb)) return Math.abs(na-nb)>1e-9;
  return String(a)!==String(b);
}
function lerp(x0,x1,y0,y1,x){ return y0+(y1-y0)*((x-x0)/(x1-x0)); }
function mix(a,b,t){ return a+(b-a)*t; }
function scoreOf(metric, v){
  const s = SCORING[metric];
  if(!s) return null;
  const t = state.scoring && state.scoring[s.group];
  if(!t) return null;
  const x = Number(v);
  if(!Number.isFinite(x)) return null;
  const [exc, good, fair] = t;
  if(s.dir==="higher"){
    if(x>=exc) return 1;
    if(x>=good) return lerp(good,exc,0.5,1,x);
    if(x>=fair) return lerp(fair,good,0,0.5,x);
    return 0;
  } else {
    if(x<=exc) return 1;
    if(x<=good) return lerp(exc,good,1,0.5,x);
    if(x<=fair) return lerp(good,fair,0.5,0,x);
    return 0;
  }
}
function scoreColor(s){
  s = Math.max(0, Math.min(1, s));
  for(let i=0;i<COLOR_STOPS.length-1;i++){
    const [x0,c0]=COLOR_STOPS[i], [x1,c1]=COLOR_STOPS[i+1];
    if(s<=x1){
      const t=(s-x0)/(x1-x0);
      const r=Math.round(mix(c0[0],c1[0],t));
      const g=Math.round(mix(c0[1],c1[1],t));
      const b=Math.round(mix(c0[2],c1[2],t));
      return `rgb(${r},${g},${b})`;
    }
  }
  return "rgb(59,130,246)";
}

// ---------- 渲染 ----------
function colCells(){ return state.columns.length; }

function renderHead(){
  const thead = document.getElementById("thead");
  let h = `<tr><th class="corner">项目</th>`;
  state.columns.forEach(c=>{
    h += `<th data-col="${c.id}"><span class="no">#${c.no}</span>` +
         `<div class="btns">` +
         `<button class="btn primary" data-act="train" data-col="${c.id}">训练</button>` +
         `<button class="btn" data-act="save" data-col="${c.id}">保存</button>` +
         `</div></th>`;
  });
  h += `<th class="addcol"><button class="btn" id="addCol">＋ 添加列</button></th>`;
  thead.innerHTML = h;
}

function renderBody(){
  const tbody = document.getElementById("tbody");
  let h = "";
  const n = colCells() + 1; // 含标签列
  const renderSection = (title)=> `<tr class="sec"><td class="lab" colspan="${n}">${title}</td></tr>`;

  // 模型父行：左侧模型名 +（参数组）每列一个训练勾选
  const modelHead = (g, withCheck)=>{
    let cells = "";
    state.columns.forEach(c=>{
      if(withCheck){
        const checked = c.models && c.models[g.key] ? "checked" : "";
        cells += `<td class="mcell"><input type="checkbox" data-col="${c.id}" data-model="${g.key}" ${checked}></td>`;
      } else {
        cells += `<td class="mcell"></td>`;
      }
    });
    return `<tr><th class="lab model"><span class="mname">${g.name}</span></th>` +
           cells + `<td></td></tr>`;
  };

  // ---------- 参数 ----------
  h += renderSection("参数");
  PARAM_GROUPS.forEach(g=>{
    h += modelHead(g, true);
    g.rows.forEach(r=>{
      h += `<tr><th class="lab child">${r.label}</th>`;
      state.columns.forEach(c=>{
        const val = getPath(c.params, r.path);
        const d = state.saved && diff(val, getPath(state.saved, r.path));
        h += `<td class="pcell${d?' diff':''}" data-col="${c.id}" data-path="${r.path}">` +
             `<input class="param" type="${r.type||'number'}" step="any" value="${val==null?'':val}"></td>`;
      });
      h += `<td></td></tr>`;
    });
  });

  // ---------- 结果 ----------
  h += renderSection("结果");

  // 报告时间
  h += `<tr><th class="lab child">报告时间</th>`;
  state.columns.forEach(c=>{
    const filled = c.time != null;
    h += `<td class="rcell${filled?' filled':''}" data-col="${c.id}" data-path="time">${filled?c.time:'—'}</td>`;
  });
  h += `<td></td></tr>`;

  RESULT_GROUPS.forEach(g=>{
    h += modelHead(g, false);
    g.rows.forEach(r=>{
      h += `<tr><th class="lab child">${r.label}</th>`;
      state.columns.forEach(c=>{
        const filled = c.results != null;
        const val = filled ? getPath(c.results, r.path) : "";
        const cls = filled ? "rcell filled" + (r.scored?" key":"") : "rcell";
        let txt = "—", color = "";
        if(filled){
          if(val==null||val==="") txt="—";
          else if(Array.isArray(val)) txt=val.join(", ");
          else txt=String(val);
          if(r.scored && txt!=="—"){ const s=scoreOf(r.scored, val); if(s!=null) color=` style="color:${scoreColor(s)}"`; }
        }
        h += `<td class="${cls}" data-col="${c.id}" data-path="${r.path}"${color}>${txt}</td>`;
      });
      h += `<td></td></tr>`;
    });
  });

  tbody.innerHTML = h;
}

function renderAll(){
  renderHead();
  renderBody();
  updateButtons();
}

function updateButtons(){
  const running = jobRunning();
  document.querySelectorAll("button[data-act]").forEach(b=> b.disabled = running);
  document.getElementById("addCol").disabled = running;
}

// ---------- 事件 ----------
function onInput(e){
  const td = e.target.closest("td.pcell");
  if(!td) return;
  const col = state.columns.find(c=>c.id==td.dataset.col);
  if(!col) return;
  setPath(col.params, td.dataset.path, num(e.target.value));
  const d = diff(getPath(col.params, td.dataset.path), getPath(state.saved, td.dataset.path));
  td.classList.toggle("diff", d);
  e.target.value = getPath(col.params, td.dataset.path)==null?"":getPath(col.params, td.dataset.path);
}

function onClick(e){
  const addBtn = e.target.closest("#addCol");
  if(addBtn){ addColumn(); return; }
  const cb = e.target.closest("input[type=checkbox][data-model]");
  if(cb){
    const col = state.columns.find(c=>c.id==cb.dataset.col);
    if(col){
      if(!col.models) col.models = {};
      col.models[cb.dataset.model] = cb.checked;
    }
    return;
  }
  const btn = e.target.closest("button[data-act]");
  if(!btn) return;
  const col = state.columns.find(c=>c.id==btn.dataset.col);
  if(!col) return;
  if(btn.dataset.act==="train") trainColumn(col);
  else if(btn.dataset.act==="save") saveColumn(col);
}

// ---------- 列操作 ----------
function addColumn(){
  const params = JSON.parse(JSON.stringify(state.saved || {}));
  // 模型是否启用跟随上一列；没有上一行时用默认
  const prev = state.columns[state.columns.length - 1];
  const models = prev ? {...prev.models} : {...DEFAULT_MODELS};
  state.columns.push({
    id: state.nextId++,
    no: state.columns.length + 1,
    params,
    models,
    results: null,
    time: null,
  });
  renderAll();
}

function saveColumn(col){
  api("/api/override", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({override: col.params}),
  }).then(async ()=>{
    await loadConfig();
    renderAll();
    setMsg("已保存为当前覆盖配置","done");
  }).catch(err=>alert("保存失败："+err.message));
}

function trainColumn(col){
  if(jobRunning()){ alert("已有训练任务正在进行"); return; }
  const targets = Object.keys(col.models || {}).filter(k=>col.models[k]);
  if(targets.length === 0){ alert("请至少勾选一个要训练的模型"); return; }
  col.results = null;
  col.time = null;
  state.running = true;
  renderBody();
  updateButtons();
  api("/api/train", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({override: col.params, persist: false, column: col.id, targets}),
  }).then(()=>{
    setMsg("训练中…","run");
    poll(col.id);
  }).catch(err=>{
    state.running = false;
    setMsg(err.message,"fail");
    renderBody();
    updateButtons();
  });
}

let pollTimer = null;
function poll(colId){
  if(pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async ()=>{
    const s = await api("/api/status");
    if(s.column === colId && (s.state==="done" || s.state==="failed")){
      clearInterval(pollTimer); pollTimer=null;
      state.running = false;
      if(s.state==="done"){
        const rep = await api("/api/report");
        const col = state.columns.find(c=>c.id===colId);
        if(col && rep && rep.result){
          col.results = rep.result;
          col.time = rep.time;
        }
        renderBody();
        setMsg("完成","done");
      } else {
        renderBody();
        setMsg("训练失败","fail");
      }
      updateButtons();
    }
  }, 1500);
}

function jobRunning(){
  return state.running === true;
}

// ---------- 服务请求 ----------
async function api(path, options){
  const res = await fetch(path, options);
  const text = await res.text();
  let data = null;
  try{ data = text? JSON.parse(text): null; }catch(e){ data = {raw:text}; }
  if(!res.ok) throw new Error((data&&data.error)||("HTTP "+res.status));
  return data;
}

async function loadConfig(){
  const cfg = await api("/api/config");
  state.saved = cfg.parameters;
  state.scoring = cfg.scoring;
  if(state.columns.length === 0){
    addColumn();
    addColumn();
  }
  renderAll();
}

function setMsg(text, kind){
  document.getElementById("msg").textContent = text;
  const dot = document.getElementById("dot");
  dot.className = "dot " + (kind==="run"?"run":kind==="done"?"done":kind==="fail"?"fail":"");
}

// ---------- 启动 ----------
document.getElementById("tbody").addEventListener("input", onInput);
document.getElementById("thead").addEventListener("click", onClick);
document.getElementById("tbody").addEventListener("click", onClick);

loadConfig().catch(err=>setMsg("加载配置失败","fail"));

// 页面重新可见时同步任务状态
document.addEventListener("visibilitychange", async ()=>{
  if(document.visibilityState!=="visible") return;
  try{
    const s = await api("/api/status");
    state.running = s.state==="running";
    if(s.state==="done" && s.column){
      const rep = await api("/api/report");
      const col = state.columns.find(c=>c.id===s.column);
      if(col && rep && rep.result){ col.results=rep.result; col.time=rep.time; renderBody(); }
    }
    setMsg(s.state==="running"?"训练中…":s.state==="failed"?"训练失败":"空闲",
           s.state==="running"?"run":s.state==="failed"?"fail":"");
    updateButtons();
  }catch(e){}
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload, ctype="application/json; charset=utf-8"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}

    def log_message(self, fmt, *args):  # 静默默认访问日志
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/config":
            self._send(200, {
                "parameters": build_editable_parameters(),
                "scoring": build_parameters()["评分阈值"],
                "override_active": OVERRIDE.exists(),
            })
        elif self.path == "/api/status":
            snap = job.snapshot()
            snap["running"] = snap["state"] == "running"
            self._send(200, snap)
        elif self.path == "/api/report":
            self._send(200, latest_report() or {})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/api/train":
            data = self._read_json()
            column = data.get("column")
            override = data.get("override") or {}
            persist = bool(data.get("persist"))
            if job.snapshot()["state"] == "running":
                self._send(409, {"error": "已有训练任务正在运行"})
                return
            targets = [t for t in (data.get("targets") or [])
                       if t in ("tmax", "tmin", "rain", "weather")]
            threading.Thread(target=run_training, args=(column, targets, override, persist),
                             daemon=True).start()
            self._send(202, {"ok": True, "column": column, "persist": persist,
                             "targets": targets})
        elif self.path == "/api/override":
            data = self._read_json()
            override = data.get("override") or {}
            OVERRIDE.write_text(json.dumps(override, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            self._send(200, {"ok": True, "override_active": True})
        else:
            self._send(404, {"error": "not found"})


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"天气模型平行对比调参工具已启动： http://127.0.0.1:{port}")
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
        server.shutdown()


if __name__ == "__main__":
    main()
