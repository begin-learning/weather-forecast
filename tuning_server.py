#!/usr/bin/env python3
"""图形化微调工具（基于 Python 标准库，单文件提供服务）。

启动：
    uv run python tuning_server.py [端口]      # 默认 8000
然后在浏览器打开 http://127.0.0.1:8000

功能：
- 浏览/编辑 config.py 中的训练超参数（温度回归、晴雨二分类、天气多分类）；
- 选择训练目标（all / tmax / tmin / rain / weather）；
- 一键训练：可"临时调参"（不落盘）或"保存覆盖配置后训练"；
- 实时查看训练日志与最新带时间命名的 JSON 报告结果。

实现说明：
- 仅用标准库 http.server，无需额外依赖；
- 训练在后台线程中以子进程运行，不阻塞页面；
- 临时调参通过环境变量 WEATHER_CONFIG_OVERRIDE 指向临时 JSON 文件实现，
  由 config.py 在导入时读取并覆盖同名参数。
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

from report import build_editable_parameters

BASE_DIR    = Path(__file__).resolve().parent
REPORT_DIR  = BASE_DIR / "reports"
OVERRIDE    = BASE_DIR / "config.override.json"

DEFAULT_PORT = 8000
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\r")


# ===================== 训练任务状态 =====================
class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = "idle"          # idle / running / done / failed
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


def run_training(targets, override, persist):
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
            job.targets = list(targets)
            job.persist = bool(persist)
            job.started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            job.finished = None
            job.returncode = None
            job.log = []

        job.append_log(f"$ python train.py {' '.join(targets) if targets else 'all'}"
                       f"{'（持久化覆盖配置）' if persist else '（临时覆盖配置）'}")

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
<title>天气模型 · 图形化微调</title>
<style>
  :root{
    --bg:#0f172a; --panel:#1e293b; --panel2:#273449; --line:#334155;
    --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --accent2:#22c55e;
    --warn:#f59e0b; --err:#ef4444; --ok:#22c55e;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);
       font-family:"Segoe UI","PingFang SC","Microsoft YaHei",system-ui,sans-serif;
       font-size:14px;line-height:1.5}
  header{padding:18px 24px;border-bottom:1px solid var(--line);
         background:linear-gradient(90deg,#1e293b,#0f172a);
         display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
  header h1{margin:0;font-size:18px;font-weight:600}
  header h1 span{color:var(--accent)}
  .pill{font-size:12px;padding:4px 10px;border-radius:999px;border:1px solid var(--line);
        background:var(--panel2);color:var(--muted)}
  .pill.ok{color:var(--ok);border-color:var(--ok)}
  .pill.run{color:var(--warn);border-color:var(--warn)}
  .wrap{display:grid;grid-template-columns:minmax(340px,460px) 1fr;gap:20px;padding:20px;
        max-width:1500px;margin:0 auto;align-items:start}
  @media (max-width:1000px){.wrap{grid-template-columns:1fr}}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;
        padding:16px;margin-bottom:16px}
  .card h2{margin:0 0 12px;font-size:14px;font-weight:600;color:var(--accent);
           padding-bottom:8px;border-bottom:1px solid var(--line)}
  .targets{display:flex;flex-wrap:wrap;gap:8px}
  .targets label{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;
                 border:1px solid var(--line);border-radius:999px;cursor:pointer;
                 background:var(--panel2);user-select:none}
  .targets label:has(input:checked){border-color:var(--accent);color:var(--accent);
                                    background:rgba(56,189,248,.1)}
  .targets input{accent-color:var(--accent)}
  .field{display:grid;grid-template-columns:1fr 96px;gap:8px;align-items:center;margin-bottom:8px}
  .field span{color:var(--muted);font-size:13px}
  .field input{width:100%;padding:6px 8px;border-radius:8px;border:1px solid var(--line);
               background:var(--panel2);color:var(--text);font-size:13px}
  .field input:focus{outline:none;border-color:var(--accent)}
  .grp{margin-bottom:14px}
  .grp-title{font-size:12px;color:var(--muted);margin:0 0 8px;
             text-transform:uppercase;letter-spacing:.04em}
  .btn{padding:9px 16px;border-radius:8px;border:1px solid var(--line);cursor:pointer;
       background:var(--panel2);color:var(--text);font-size:13px;font-weight:500}
  .btn:hover{border-color:var(--accent)}
  .btn:disabled{opacity:.5;cursor:not-allowed}
  .btn.primary{background:var(--accent);border-color:var(--accent);color:#05202e;font-weight:600}
  .btn.primary:hover{background:#7dd3fc}
  .btn.ghost{background:transparent}
  .btn.danger:hover{border-color:var(--err);color:var(--err)}
  .actions{display:flex;flex-wrap:wrap;gap:10px}
  .hint{color:var(--muted);font-size:12px;margin-top:10px}
  .status-line{display:flex;align-items:center;gap:10px;margin-bottom:10px}
  .dot{width:9px;height:9px;border-radius:50%;background:var(--muted);flex:none}
  .dot.running{background:var(--warn);animation:pulse 1s infinite}
  .dot.done{background:var(--ok)} .dot.failed{background:var(--err)}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}
  pre{background:#0b1120;border:1px solid var(--line);border-radius:10px;padding:12px;
      overflow:auto;max-height:320px;font-size:12px;line-height:1.5;
      font-family:"SF Mono",Consolas,"Courier New",monospace;white-space:pre-wrap;word-break:break-all}
  pre.log{max-height:260px}
  table{width:100%;border-collapse:collapse;font-size:13px}
  th,td{padding:7px 9px;text-align:right;border-bottom:1px solid var(--line)}
  th:first-child,td:first-child{text-align:left;color:var(--muted)}
  th{color:var(--accent);font-weight:600}
  .json{background:#0b1120;border:1px solid var(--line);border-radius:10px;padding:12px;
        overflow:auto;max-height:340px;font-size:12px;
        font-family:"SF Mono",Consolas,monospace;white-space:pre-wrap;word-break:break-all}
  .empty{color:var(--muted);font-size:13px;padding:8px 0}
  .ok-text{color:var(--ok)} .err-text{color:var(--err)}
</style>
</head>
<body>
<header>
  <h1>当地天气预测 · <span>图形化微调工具</span></h1>
  <div class="pill" id="ovPill">覆盖配置：检测中…</div>
</header>
<div class="wrap">
  <div>
    <div class="card">
      <h2>训练目标</h2>
      <div class="targets" id="targets"></div>
      <div class="hint">勾选要训练的模型，至少选一个。</div>
    </div>

    <div class="card">
      <h2>超参数</h2>
      <div id="fields"></div>
    </div>

    <div class="card">
      <h2>操作</h2>
      <div class="actions">
        <button class="btn primary" id="btnTrainTemp">临时训练</button>
        <button class="btn" id="btnTrainSave">保存并训练</button>
        <button class="btn ghost" id="btnSave">保存覆盖配置</button>
        <button class="btn danger" id="btnReset">清空覆盖</button>
      </div>
      <div class="hint">
        「临时训练」用当前参数训练但不写入覆盖配置；「保存并训练」会把参数写入
        config.override.json 后训练。
      </div>
    </div>
  </div>

  <div>
    <div class="card">
      <h2>训练状态</h2>
      <div class="status-line">
        <span class="dot" id="dot"></span>
        <strong id="stateText">空闲</strong>
        <span class="pill" id="timePill"></span>
      </div>
      <pre class="log" id="log"><span class="empty">暂无训练记录</span></pre>
    </div>

    <div class="card">
      <h2>最新报告结果</h2>
      <div id="report"><span class="empty">尚无报告，先运行一次训练。</span></div>
    </div>
  </div>
</div>

<script>
// 字段定义：label + config 中的点号路径
const SCHEMA = [
  {group:"数据", fields:[
    {key:"TEST_START", label:"测试集起点", type:"text"}
  ]},
  {group:"温度回归", fields:[
    {key:"TEMP_NUM_ROUNDS", label:"训练轮数", type:"number"},
    {key:"TEMP_EARLY_STOP", label:"早停耐心", type:"number"},
    {key:"TEMP_PARAMS.learning_rate", label:"学习率", type:"number"},
    {key:"TEMP_PARAMS.max_depth", label:"最大深度", type:"number"},
    {key:"TEMP_PARAMS.num_leaves", label:"叶子数", type:"number"},
    {key:"TEMP_PARAMS.subsample", label:"行子采样", type:"number"},
    {key:"TEMP_PARAMS.colsample_bytree", label:"列子采样", type:"number"},
    {key:"TEMP_PARAMS.min_data_in_leaf", label:"叶子最小样本", type:"number"},
    {key:"TEMP_PARAMS.reg_lambda", label:"正则化 λ", type:"number"},
    {key:"TEMP_PARAMS.random_state", label:"随机种子", type:"number"}
  ]},
  {group:"晴雨二分类", fields:[
    {key:"RAIN_NUM_ROUNDS", label:"训练轮数", type:"number"},
    {key:"RAIN_LABEL_THRESHOLD", label:"降水阈值", type:"number"},
    {key:"RAIN_PARAMS.learning_rate", label:"学习率", type:"number"},
    {key:"RAIN_PARAMS.max_depth", label:"最大深度", type:"number"},
    {key:"RAIN_PARAMS.num_leaves", label:"叶子数", type:"number"},
    {key:"RAIN_PARAMS.subsample", label:"行子采样", type:"number"},
    {key:"RAIN_PARAMS.colsample_bytree", label:"列子采样", type:"number"},
    {key:"RAIN_PARAMS.min_data_in_leaf", label:"叶子最小样本", type:"number"},
    {key:"RAIN_PARAMS.reg_lambda", label:"正则化 λ", type:"number"},
    {key:"RAIN_PARAMS.random_state", label:"随机种子", type:"number"}
  ]},
  {group:"天气多分类", fields:[
    {key:"WEATHER_NUM_ROUNDS", label:"训练轮数", type:"number"},
    {key:"WEATHER_BALANCE_POWER", label:"类别加权强度", type:"number"},
    {key:"WEATHER_PARAMS.learning_rate", label:"学习率", type:"number"},
    {key:"WEATHER_PARAMS.max_depth", label:"最大深度", type:"number"},
    {key:"WEATHER_PARAMS.num_leaves", label:"叶子数", type:"number"},
    {key:"WEATHER_PARAMS.subsample", label:"行子采样", type:"number"},
    {key:"WEATHER_PARAMS.colsample_bytree", label:"列子采样", type:"number"},
    {key:"WEATHER_PARAMS.min_data_in_leaf", label:"叶子最小样本", type:"number"},
    {key:"WEATHER_PARAMS.reg_lambda", label:"正则化 λ", type:"number"},
    {key:"WEATHER_PARAMS.random_state", label:"随机种子", type:"number"}
  ]}
];
const TARGET_DEFS = [
  {key:"tmax", label:"最高温"}, {key:"tmin", label:"最低温"},
  {key:"rain", label:"晴雨分类"}, {key:"weather", label:"天气分类"},
  {key:"all", label:"全部 (all)"}
];
const ALL_TARGETS = ["tmax","tmin","rain","weather"];

// ---------- 工具 ----------
function getNested(obj, path){
  return path.split(".").reduce((o,k)=> (o==null?undefined:o[k]), obj);
}
function setNested(obj, path, value){
  const keys = path.split(".");
  let cur = obj;
  for(let i=0;i<keys.length-1;i++){
    if(typeof cur[keys[i]]!=="object" || cur[keys[i]]===null) cur[keys[i]]={};
    cur = cur[keys[i]];
  }
  cur[keys[keys.length-1]] = value;
}
function numOrRaw(v){
  if(v===""||v==null) return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : v;
}
async function api(path, options){
  const res = await fetch(path, options);
  const text = await res.text();
  let data = null;
  try{ data = text? JSON.parse(text): null; }catch(e){ data = {raw:text}; }
  if(!res.ok) throw new Error((data&&data.error)||("HTTP "+res.status));
  return data;
}

// ---------- 渲染 ----------
function renderTargets(){
  const box = document.getElementById("targets");
  box.innerHTML = TARGET_DEFS.map(t=>`
    <label><input type="checkbox" data-target="${t.key}" ${t.key==="all"?"":"checked"}>
      ${t.label}</label>`).join("");
  box.querySelectorAll("input").forEach(el=>{
    if(el.dataset.target==="all"){
      el.addEventListener("change",()=>{
        box.querySelectorAll('input[data-target]').forEach(c=>{
          if(c!==el) c.checked = el.checked;
        });
      });
    }
  });
}
function renderFields(){
  const box = document.getElementById("fields");
  box.innerHTML = SCHEMA.map(g=>`
    <div class="grp">
      <div class="grp-title">${g.group}</div>
      ${g.fields.map(f=>`
        <div class="field">
          <span>${f.label}</span>
          <input type="${f.type}" id="f_${f.key}" step="any" value="">
        </div>`).join("")}
    </div>`).join("");
}
function fillValues(cfg){
  SCHEMA.forEach(g=>g.fields.forEach(f=>{
    const el = document.getElementById("f_"+f.key);
    const v = getNested(cfg, f.key);
    if(v!==undefined && v!==null) el.value = v;
  }));
}
function collectOverride(){
  const o = {};
  SCHEMA.forEach(g=>g.fields.forEach(f=>{
    const el = document.getElementById("f_"+f.key);
    setNested(o, f.key, numOrRaw(el.value));
  }));
  return o;
}
function selectedTargets(){
  const checked = [...document.querySelectorAll('input[data-target]:checked')]
    .map(c=>c.dataset.target).filter(k=>k!=="all");
  return checked.length ? checked : ALL_TARGETS;
}

// ---------- 状态展示 ----------
const STATE_TEXT = {idle:"空闲", running:"训练中", done:"已完成", failed:"失败"};
function updateStatus(s){
  const dot = document.getElementById("dot");
  const st = document.getElementById("stateText");
  dot.className = "dot " + s.state;
  st.textContent = STATE_TEXT[s.state] || s.state;
  const tp = document.getElementById("timePill");
  if(s.started){
    tp.textContent = (s.finished? "完成于 "+s.finished : "开始于 "+s.started)
      + (s.returncode!==null&&s.returncode!==undefined? " (exit "+s.returncode+")" : "");
  }else{ tp.textContent = ""; }
  const log = document.getElementById("log");
  if(s.log && s.log.length){
    log.textContent = s.log.join("\n");
    log.scrollTop = log.scrollHeight;
  }
  document.getElementById("btnTrainTemp").disabled = s.state==="running";
  document.getElementById("btnTrainSave").disabled = s.state==="running";
}
function renderReport(rep){
  const box = document.getElementById("report");
  if(!rep){ box.innerHTML = '<span class="empty">尚无报告，先运行一次训练。</span>'; return; }
  const r = rep.result || {};
  const row = (name, val)=>`<tr><td>${name}</td><td>${val===null||val===undefined?'<span class="empty">null（未训练）</span>':val}</td></tr>`;
  let html = `<table><tr><th>模型</th><th>关键结果</th></tr>`;
  const labels = {tmax:"最高温", tmin:"最低温", rain:"晴雨分类", weather:"天气分类"};
  for(const k of ALL_TARGETS){
    const v = r[k];
    if(v===null||v===undefined){
      html += `<tr><td>${labels[k]}</td><td><span class="empty">null（未训练）</span></td></tr>`;
    }else if(k==="rain"){
      html += `<tr><td>${labels[k]}</td><td>AUC ${v.auc} · F1 ${v.f1} · 准确率 ${v.accuracy}</td></tr>`;
    }else if(k==="weather"){
      html += `<tr><td>${labels[k]}</td><td>准确率 ${v.accuracy} · MacroF1 ${v.macro_f1} · WeightedF1 ${v.weighted_f1}</td></tr>`;
    }else {
      html += `<tr><td>${labels[k]}</td><td>MAE ${v.mae_model}（基线 ${v.mae_persist}）</td></tr>`;
    }
  }
  html += `</table>`;
  html += `<div class="hint">报告时间：${rep.time}　训练目标：${(rep.parameter&&rep.parameter["训练目标"]||[]).join(", ")||"—"}</div>`;
  box.innerHTML = html;
}

// ---------- 初始化与轮询 ----------
async function loadConfig(){
  const cfg = await api("/api/config");
  fillValues(cfg.parameters);
  const pill = document.getElementById("ovPill");
  pill.textContent = cfg.override_active ? "覆盖配置：已启用" : "覆盖配置：默认";
  pill.className = "pill " + (cfg.override_active? "ok":"");
}
async function refresh(){
  try{
    const s = await api("/api/status");
    updateStatus(s);
    if(s.state!=="running"){
      renderReport(await api("/api/report"));
    }
  }catch(e){ /* 忽略瞬时错误 */ }
}
async function startTrain(persist){
  const targets = selectedTargets();
  const override = collectOverride();
  try{
    await api("/api/train", {
      method:"POST",
      headers:{"Content-Type":"application/json"},
      body: JSON.stringify({targets, override, persist})
    });
  }catch(e){
    alert("启动训练失败："+e.message);
  }
}
async function saveOverride(){
  try{
    await api("/api/override", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({override: collectOverride()})
    });
    document.getElementById("ovPill").textContent = "覆盖配置：已保存";
    document.getElementById("ovPill").className = "pill ok";
  }catch(e){ alert("保存失败："+e.message); }
}
async function resetOverride(){
  if(!confirm("确定清空覆盖配置，恢复 config.py 默认值？")) return;
  await api("/api/reset", {method:"POST"});
  await loadConfig();
}

renderTargets();
renderFields();
loadConfig().catch(()=>{});
refresh();
setInterval(refresh, 1500);
document.getElementById("btnTrainTemp").onclick = ()=>startTrain(false);
document.getElementById("btnTrainSave").onclick = ()=>startTrain(true);
document.getElementById("btnSave").onclick = saveOverride;
document.getElementById("btnReset").onclick = resetOverride;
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
                "override_active": OVERRIDE.exists(),
                "override_path": str(OVERRIDE),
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
            targets = data.get("targets") or []
            override = data.get("override") or {}
            persist = bool(data.get("persist"))
            if job.snapshot()["state"] == "running":
                self._send(409, {"error": "已有训练任务正在运行"})
                return
            threading.Thread(target=run_training, args=(targets, override, persist),
                             daemon=True).start()
            self._send(202, {"ok": True, "targets": targets, "persist": persist})
        elif self.path == "/api/override":
            data = self._read_json()
            override = data.get("override") or {}
            OVERRIDE.write_text(json.dumps(override, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            self._send(200, {"ok": True, "override_active": True})
        elif self.path == "/api/reset":
            if OVERRIDE.exists():
                OVERRIDE.unlink()
            self._send(200, {"ok": True, "override_active": False})
        else:
            self._send(404, {"error": "not found"})


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"天气模型微调工具已启动： http://127.0.0.1:{port}")
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
        server.shutdown()


if __name__ == "__main__":
    main()
