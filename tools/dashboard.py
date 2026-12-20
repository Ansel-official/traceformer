"""训练看板 v3 —— http://127.0.0.1:8777 （5 秒自动刷新）

版式：
  ① 正在跑：卡片（进度条 / 当前 val / best / ms / ETA / 配置）
  ② 最佳成绩：按模型家族一行（Transformer / GridOnly 30M / 150M / 340M+ / 9片 / Trace）
  ③ 曲线：标签页切换家族，只画该家族，不糊
  ④ 全部 run：按家族分组的小表
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(os.path.dirname(ROOT), ".work")

STEP_RE = re.compile(
    r"step\s+(\d+)\s+train=([\d.]+)\s+val_bpc=([\d.]+)\s+best=([\d.]+)\s+\((\d+) ms/step\)")
MODEL_RE = re.compile(r"模型\s+([\d,]+)\s+参数\s+d=(\d+)\s+L=(\d+)\s+seg=(\d+)\s+seq=(\d+)\s+batch=(\d+)")
DONE_RE = re.compile(r"✅.*best bpc ([\d.]+)\s+(\d+)s")

NOTES = {
    "tf_4090": "Transformer 150M 基线（lr3e-4，最优）",
    "tf30": "Transformer 30M 基线",
    "tf": "Transformer lr6e-4（欠收敛）",
    "tf_b": "Transformer 续训",
    "tf_c": "Transformer 续训 → 6.856",
    "grid30": "GridOnly 30M 基线",
    "grid_jepa": "JEPA 0.5 → 打平",
    "grid_jepa2": "JEPA 2.0/H3 → 变差",
    "grid_selfch": "双通道 → 变差",
    "grid_memoff": "记忆消融（10k）",
    "grid_dil2": "全层 dilation 2 → 差（7k 停）",
    "grid_dil124": "dilation 1,2,4",
    "grid_dil1248": "dilation 1,2,4,8 → 30M 最优",
    "grid_dil1248_b": "dil1248 续训 10k",
    "grid_lr3e4": "GridOnly 150M 基线（lr3e-4）",
    "grid_lr3e4_b": "150M 续训 10k",
    "gridd": "GridOnly 150M（lr6e-4）",
    "c6000d_dil1248": "150M dil1248 @6000D",
    "c3080_dil1248": "150M dil1248 @3080Ti",
    "c6000d_340m": "340M dil1248 @6000D",
    "c6000d_530m": "530M dil1248 @6000D",
    "c6000d_1300m": "1.3B dil1248 @6000D（已取消）",
    "c2080x2_trace": "Trace Infer 150M @2080Ti x2",
    "c6000d_trace500m": "Trace Infer 500M @6000D",
    "c3080_9s": "150M dil1248 @9片 3080Ti(113)",
    "c555_9s": "150M dil1248 @9片 3080Ti(555)",
    "c2080x2_dil1248": "150M dil1248 @9片 2080Ti x2",
    "c2080x2_dil1248_b": "续训 10k",
    "grid_dil1248_9s": "30M dil1248 @9片 本地",
    "cv100_dil1248": "150M dil1248 @9片 V100（已关）",
}

FAMILY_ORDER = ["Trace", "Transformer", "GridOnly·30M", "GridOnly·150M",
                "GridOnly·340M+", "9片·150M", "其它"]
FAMILY_COLOR = {
    "Trace": "#f778ba", "Transformer": "#79c0ff", "GridOnly·30M": "#7ee787",
    "GridOnly·150M": "#ffa657", "GridOnly·340M+": "#d2a8ff",
    "9片·150M": "#a5d6ff", "其它": "#8b949e",
}


def _read_text(path: str) -> str:
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "ignore")
    if b"\x00" in raw[:200]:
        return raw.decode("utf-16-le", "ignore")
    return raw.decode("utf-8", "ignore")


def _family(name: str, params: int | None) -> str:
    if "trace" in name:
        return "Trace"
    if name.startswith("tf") or name.startswith("selfch"):
        return "Transformer"
    if "9s" in name or "9shard" in name or "9sh" in name:
        return "9片·150M"
    if params is None:
        return "其它"
    if params < 60e6:
        return "GridOnly·30M"
    if params < 250e6:
        return "GridOnly·150M"
    return "GridOnly·340M+"


def parse_log(path: str) -> dict:
    base = os.path.basename(path)
    name = base[6:-4] if base.startswith("train_") else base
    steps, vals = [], []
    best = None
    last_step = None
    ms = None
    done = False
    params = d = L = batch = seq = None
    try:
        for line in _read_text(path).splitlines():
            m = STEP_RE.search(line)
            if m:
                last_step = int(m.group(1))
                steps.append(last_step)
                vals.append(float(m.group(3)))
                ms = int(m.group(5))
                b = float(m.group(4))
                best = b if best is None else min(best, b)
            mm = MODEL_RE.search(line)
            if mm:
                params = int(mm.group(1).replace(",", ""))
                d = int(mm.group(2)); L = int(mm.group(3))
                batch = int(mm.group(6)); seq = int(mm.group(5))
            if DONE_RE.search(line):
                done = True
    except OSError:
        pass
    wal = os.path.getmtime(path) if os.path.exists(path) else 0
    running = (not done) and last_step is not None and (time.time() - wal < 7200)
    eta = None
    if running and ms and last_step and ms * last_step > 0:
        eta = f"{max(1, (steps[-1] - steps[0]) and (steps[-1]/max(1, len(steps)-1) - last_step))}" if False else None
    return {"name": name, "family": _family(name, params), "vals": vals,
            "steps": steps, "best": best, "last": last_step, "ms": ms,
            "done": done, "running": running, "params": params, "d": d, "L": L,
            "batch": batch, "seq": seq, "mtime": wal,
            "note": NOTES.get(name, ""), "eta": eta}


def collect() -> dict:
    out = []
    if os.path.isdir(WORK):
        for fn in sorted(os.listdir(WORK)):
            if fn.startswith("train_") and fn.endswith(".log"):
                out.append(parse_log(os.path.join(WORK, fn)))
    out.sort(key=lambda r: r["mtime"], reverse=True)
    fams = {}
    for r in out:
        fams.setdefault(r["family"], []).append(r)
    return {"runs": out, "families": fams, "order": FAMILY_ORDER,
            "colors": FAMILY_COLOR, "now": time.time()}


HTML = r"""<!doctype html><html><head><meta charset="utf-8">
<title>Traceformer · 训练看板</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--line:#30363d;--fg:#e6edf3;--mut:#8b949e;--acc:#58a6ff}
*{box-sizing:border-box}
body{margin:0;padding:22px 26px 40px;background:var(--bg);color:var(--fg);
     font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;font-size:13px}
h1{font-size:19px;margin:0;letter-spacing:.2px}
h2{font-size:13px;color:var(--mut);font-weight:600;text-transform:uppercase;
   letter-spacing:.6px;margin:26px 0 10px}
.top{display:flex;align-items:baseline;gap:14px}
.top .meta{color:var(--mut);font-size:12px}
#cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .t{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}
.card .name{font-weight:600;font-size:13.5px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#3fb950;margin-right:6px}
.bar{height:5px;background:#21262d;border-radius:3px;overflow:hidden;margin:8px 0 10px}
.bar>i{display:block;height:100%;background:#3fb950}
.kv{display:grid;grid-template-columns:repeat(3,1fr);gap:6px 10px}
.kv div{color:var(--mut);font-size:11.5px}
.kv b{display:block;color:var(--fg);font-size:14px;font-weight:600;font-variant-numeric:tabular-nums;margin-top:1px}
.note{color:var(--mut);font-size:11.5px;margin-top:8px}
table{border-collapse:collapse;width:100%;font-size:12.5px;background:var(--panel);
      border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:7px 10px;border-bottom:1px solid #21262d;text-align:left}
th{color:var(--mut);font-weight:600;font-size:11.5px;background:#12171f}
td.n{text-align:right;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:none}
.tag{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;margin-right:6px}
.best{color:#7ee787;font-weight:600}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
.tabs button{background:#21262d;color:var(--fg);border:1px solid var(--line);
             border-radius:16px;padding:4px 12px;cursor:pointer;font-size:12px}
.tabs button.on{background:#1f6feb;border-color:#1f6feb}
.chartbox{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px 10px 4px}
canvas{width:100%;height:auto;display:block}
code{background:#1c2128;padding:1px 5px;border-radius:4px;color:#c9d1d9}
footer{margin-top:24px;color:var(--mut);font-size:11.5px;line-height:1.9}
</style></head><body>
<div class="top"><h1>Traceformer · 训练看板</h1>
<span class="meta" id="meta"></span></div>

<h2>正在跑</h2>
<div id="cards"></div>

<h2>最佳成绩（按家族，取 best bpc）</h2>
<table id="bestTbl"></table>

<h2>val_bpc 曲线</h2>
<div class="tabs" id="tabs"></div>
<div class="chartbox"><canvas id="cv" width="1280" height="340"></canvas></div>

<h2>全部 run</h2>
<div id="allRuns"></div>

<footer>
<code>bpc</code> bits/char（越低越好，随机=14.0）· <code>ms/step</code> 每步毫秒 ·
<code>params</code> 参数量 · 状态：跑着 / 完成（✅）/ 停（2h 无新日志或未完成）。
曲线：每个家族单独一张图，横轴 step、纵轴 val_bpc。
</footer>
<script>
let DATA = null, CUR = null, BESTTAB = null;
const fmtM = p => p ? (p/1e6).toFixed(1)+'M' : '-';
async function tick(){
  const r = await fetch('/api/status'); DATA = await r.json();
  document.getElementById('meta').textContent =
    '更新 ' + new Date().toLocaleTimeString() + ' · 共 ' + DATA.runs.length + ' 个 run · 跑着 ' + DATA.runs.filter(r=>r.running).length;
  renderCards(); renderBest(); renderAll();
  if (!CUR) CUR = pickTab();
  renderTabs();
}
function pickTab(){
  const fams = DATA.order.filter(f => (DATA.families[f]||[]).some(r=>r.vals.length));
  if (!fams.length) return null;
  const run = DATA.runs.find(r=>r.running);
  if (run && fams.includes(run.family)) return run.family;
  return fams[0];
}
function renderTabs(){
  const hist = DATA.runs;
  const fams = DATA.order.filter(f => DATA.families[f] && DATA.families[f].length);
  const el = document.getElementById('tabs');
  el.innerHTML = fams.map(f =>
    `<button class="${f===CUR?'on':''}" onclick="CUR='${f}';renderTabs();draw()">${f}</button>`).join('');
  draw();
}
function renderCards(){
  const runs = DATA.runs.filter(r=>r.running);
  const el = document.getElementById('cards');
  if (!runs.length){ el.innerHTML = '<div class="note">（目前没有正在跑的 run）</div>'; return; }
  el.innerHTML = runs.map(r=>{
    const pct = r.last && r.last > 0 ? Math.min(100, r.last/60000*100) : 0;
    return `<div class="card">
      <div class="t"><span class="name"><i class="dot"></i>${r.name}</span>
      <span class="note">${r.note||''}</span></div>
      <div class="bar"><i style="width:${pct}%"></i></div>
      <div class="kv">
        <div>当前 val_bpc<b>${r.vals.at(-1) ?? '-'}</b></div>
        <div>best bpc<b class="best">${r.best ?? '-'}</b></div>
        <div>步数<b>${r.last ?? '-'}<small style="color:#8b949e;font-weight:400"> · ${pct.toFixed(0)}%</small></b></div>
        <div>ms/step<b>${r.ms ?? '-'}</b></div>
        <div>参数<b>${fmtM(r.params)}</b></div>
        <div>配置<b>${r.d ? 'd'+r.d+' · L'+r.L : '-'}</b></div>
      </div></div>`;
  }).join('');
}
function renderBest(){
  const fams = DATA.order;
  let rows = '';
  for (const f of fams){
    const rs = (DATA.families[f]||[]).filter(r=>r.best!=null);
    if (!rs.length) continue;
    rs.sort((a,b)=>a.best-b.best);
    for (const r of rs.slice(0,3)){
      rows += `<tr><td><span class="tag" style="background:${DATA.colors[f]}22;color:${DATA.colors[f]}">${f}</span>${r.name}</td>
        <td class="n best">${r.best}</td><td class="n">${r.ms ?? '-'}</td>
        <td class="n">${fmtM(r.params)}</td>
        <td class="n">${r.last ?? '-'}</td><td>${r.note||''}</td></tr>`;
    }
  }
  document.getElementById('bestTbl').innerHTML =
    '<tr><th>家族 · run</th><th>best bpc</th><th>ms/step</th><th>参数</th><th>步数</th><th>备注</th></tr>' + rows;
}
function renderAll(){
  let h = '';
  for (const f of DATA.order){
    const rs = DATA.families[f]||[];
    if (!rs.length) continue;
    h += `<h2 style="margin-top:18px">${f}（${rs.length}）</h2><table><tr>
      <th>run</th><th>best bpc</th><th>当前 val</th><th>步数</th><th>ms/step</th>
      <th>参数</th><th>d/L</th><th>状态</th><th>备注</th></tr>`;
    const sorted = rs.slice().sort((a,b)=>(a.best??999)-(b.best??999));
    for (const r of sorted){
      const st = r.running ? '<span style="color:#3fb950">跑着</span>'
                 : (r.done ? '<span style="color:#8b949e">完成</span>' : '<span style="color:#8b949e">停</span>');
      h += `<tr><td>${r.name}</td><td class="n">${r.best ?? '-'}</td>
        <td class="n">${r.vals.at(-1) ?? '-'}</td><td class="n">${r.last ?? '-'}</td>
        <td class="n">${r.ms ?? '-'}</td><td class="n">${fmtM(r.params)}</td>
        <td class="n">${r.d ? r.d+'/'+r.L : '-'}</td><td>${st}</td><td>${r.note||''}</td></tr>`;
    }
    h += '</table>';
  }
  document.getElementById('allRuns').innerHTML = h;
}
function draw(){
  const cv = document.getElementById('cv'), g = cv.getContext('2d');
  const W = cv.width, H = cv.height, L=52, R=14, T=18, B=34;
  g.clearRect(0,0,W,H);
  const runs = (DATA.families[CUR]||[]).filter(r=>r.vals.length);
  if (!runs.length){ g.fillStyle='#8b949e'; g.font='13px sans-serif';
    g.fillText('该家族暂无曲线', L, H/2); return; }
  const allV = runs.flatMap(r=>r.vals).filter(isFinite);
  const lo = Math.floor(Math.min(...allV)*10)/10 - 0.05;
  const hi = Math.ceil(Math.max(...allV)*10)/10 + 0.05;
  const maxS = Math.max(...runs.flatMap(r=>r.steps), 1);
  const X = s => L + s/maxS*(W-L-R), Y = v => T + (hi-v)/(hi-lo)*(H-T-B);
  g.strokeStyle='#30363d'; g.fillStyle='#8b949e'; g.font='11px sans-serif';
  for (let i=0;i<=4;i++){
    const v = lo + (hi-lo)*i/4;
    g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(W-R, Y(v)); g.stroke();
    g.fillText(v.toFixed(2), 6, Y(v)+4);
  }
  g.fillText('step', W-40, H-8);
  g.save(); g.translate(14, T+60); g.rotate(-Math.PI/2); g.fillText('val_bpc', 0, 0); g.restore();
  const colors = ['#79c0ff','#7ee787','#ffa657','#d2a8ff','#ff7b72','#a5d6ff','#f778ba','#e3b341'];
  runs.slice(0,8).forEach((r,i)=>{
    const c = colors[i%colors.length];
    g.strokeStyle=c; g.lineWidth=1.6; g.beginPath();
    r.steps.forEach((s,j)=>{ const x=X(s), y=Y(r.vals[j]); j?g.lineTo(x,y):g.moveTo(x,y); });
    g.stroke();
    g.fillStyle=c; g.fillText(r.name, W-210, T+14+i*15);
  });
}
tick(); setInterval(tick, 5000);
</script></body></html>"""


MINI = r"""<!doctype html><html><head><meta charset="utf-8">
<title>Traceformer · 监控</title>
<style>
body{margin:0;padding:10px 12px;background:#0d1117;color:#e6edf3;
     font-family:'Segoe UI','Microsoft YaHei',sans-serif;font-size:12px}
h1{font-size:12px;color:#8b949e;font-weight:600;margin:0 0 8px;letter-spacing:.4px}
.r{padding:7px 9px;border:1px solid #30363d;border-radius:7px;margin-bottom:6px;background:#161b22}
.n{display:flex;justify-content:space-between;font-weight:600;font-size:12px}
.v{display:flex;gap:12px;color:#8b949e;margin-top:3px;font-size:11px}
.v b{color:#e6edf3}
.best{color:#7ee787}
.bar{height:4px;background:#21262d;border-radius:2px;margin-top:5px;overflow:hidden}
.bar>i{display:block;height:100%;background:#3fb950}
.t{color:#8b949e;font-size:10px;margin-top:6px}
</style></head><body>
<h1>Traceformer · 监控</h1>
<div id="list"></div>
<div class="t" id="ts"></div>
<script>
async function tick(){
  const d = await (await fetch('/api/status')).json();
  const runs = d.runs.filter(r=>r.running);
  const el = document.getElementById('list');
  el.innerHTML = runs.length ? runs.map(r=>{
    const pct = r.last ? Math.min(100, r.last/30000*100) : 0;
    return `<div class="r"><div class="n"><span>${r.name}</span>
      <span class="best">${r.best ?? '-'}</span></div>
      <div class="bar"><i style="width:${pct}%"></i></div>
      <div class="v"><span>step <b>${r.last??'-'}</b></span>
      <span>val <b>${r.vals.at(-1)??'-'}</b></span>
      <span>${r.ms??'-'} ms</span>
      <span>${r.params?(r.params/1e6).toFixed(0)+'M':''}</span></div></div>`;
  }).join('') : '<div style="color:#8b949e">（没有在跑的）</div>';
  document.getElementById('ts').textContent = '更新 ' + new Date().toLocaleTimeString() + ' · 详情见 /';
}
tick(); setInterval(tick, 5000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            body = json.dumps(collect()).encode("utf-8")
            ctype = "application/json"
        elif self.path.startswith("/mini"):
            body = MINI.encode("utf-8")
            ctype = "text/html; charset=utf-8"
        else:
            body = HTML.encode("utf-8")
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8777)
    args = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
