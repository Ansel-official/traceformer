"""GridOnlyLM 本地 Web Demo —— 零依赖单文件，跑起来就能用。

    python tools/web_demo.py --port 8910
    # 打开 http://127.0.0.1:8910/

页面很克制：一个输入框、一个生成按钮、一块输出、右边一排记忆状态。
每生成一次，文本都会被写进记忆板，所以后面的生成能"记得"前面说过什么。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import GridOnlyLM  # noqa: E402
from traceformer.tokenizer import load_tokenizer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK = threading.Lock()

MODEL = None
CFG = None
TK = None
STATE = None
META: dict = {}

PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>Traceformer · Grid-Only</title>
<style>
  :root { --ink:#111; --muted:#6b7280; --line:#e5e7eb; --bg:#fff; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:15px/1.7 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }
  .wrap { max-width: 980px; margin: 0 auto; padding: 40px 24px 80px; }
  h1 { font-size:17px; font-weight:600; margin:0 0 4px; letter-spacing:.2px; }
  .sub { color:var(--muted); font-size:13px; margin-bottom:28px; }
  .row { display:flex; gap:28px; align-items:flex-start; }
  .main { flex:1; min-width:0; }
  .side { width:210px; flex-shrink:0; }
  textarea { width:100%; min-height:92px; padding:12px 14px; border:1px solid var(--line);
             border-radius:10px; font:inherit; resize:vertical; outline:none; }
  textarea:focus { border-color:#c7cbd1; }
  .ctrl { display:flex; gap:10px; align-items:center; margin:12px 0 20px; }
  button { padding:8px 16px; border:1px solid var(--line); background:#fff; border-radius:8px;
           font:inherit; cursor:pointer; }
  button:hover { background:#f9fafb; }
  button.primary { background:#111; color:#fff; border-color:#111; }
  button.primary:disabled { opacity:.45; cursor:default; }
  .out { white-space:pre-wrap; word-break:break-word; border:1px solid var(--line);
         border-radius:10px; padding:16px; min-height:120px; font-size:14px; line-height:1.8; }
  .side h2 { font-size:12px; font-weight:600; color:var(--muted); margin:0 0 10px;
             letter-spacing:.06em; text-transform:uppercase; }
  .kv { display:flex; justify-content:space-between; font-size:13px; padding:7px 0;
        border-bottom:1px solid var(--line); }
  .kv span:last-child { color:var(--muted); font-variant-numeric:tabular-nums; }
  .hint { color:var(--muted); font-size:12px; margin-top:14px; line-height:1.6; }
</style></head>
<body><div class="wrap">
  <h1>Traceformer · Grid-Only</h1>
  <div class="sub">没有注意力。因果卷积看段内，Grid Memory 看跨段。</div>
  <div class="row">
    <div class="main">
      <textarea id="prompt" placeholder="输入一段开头，它会接着写……">记忆</textarea>
      <div class="ctrl">
        <button class="primary" id="go">生成</button>
        <button id="reset">清空记忆</button>
        <span id="msg" class="sub" style="margin:0"></span>
      </div>
      <div class="out" id="out"></div>
      <h2 style="font-size:12px;font-weight:600;color:#6b7280;margin:26px 0 10px;
                 letter-spacing:.06em;text-transform:uppercase;">读入材料（写进记忆）</h2>
      <textarea id="memtext" placeholder="粘贴一段文字，点「读入记忆」，之后的生成会带上这段内容……"></textarea>
      <div class="ctrl">
        <button id="read">读入记忆</button>
        <span id="msg2" class="sub" style="margin:0"></span>
      </div>
    </div>
    <div class="side">
      <h2>记忆板</h2>
      <div id="mem"></div>
      <div class="hint">每次生成的内容都会写进记忆；点「清空记忆」重置。</div>
    </div>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
async function api(path, body) {
  const r = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'},
                               body: JSON.stringify(body || {})});
  return await r.json();
}
function renderMem(m) {
  if (!m) return;
  $('mem').innerHTML = Object.entries(m).map(([k,v]) =>
    `<div class="kv"><span>${k}</span><span>${v}</span></div>`).join('');
}
async function generate() {
  const p = $('prompt').value;
  $('go').disabled = true; $('msg').textContent = '生成中…';
  try {
    const r = await api('/api/generate', {prompt: p, max_new: 220});
    $('out').textContent = r.text || r.error || '';
    renderMem(r.memory);
    $('msg').textContent = r.sec ? r.sec.toFixed(1) + ' s' : '';
  } catch (e) { $('out').textContent = String(e); }
  $('go').disabled = false;
}
$('go').onclick = generate;
$('reset').onclick = async () => { const r = await api('/api/reset'); renderMem(r.memory);
                                   $('out').textContent = ''; };
$('read').onclick = async () => {
  const t = $('memtext').value.trim();
  if (!t) { $('msg2').textContent = '先粘贴一段材料'; return; }
  $('msg2').textContent = '读入中…';
  const r = await api('/api/read', {text: t});
  renderMem(r.memory);
  $('msg2').textContent = r.error ? r.error : ('已读入 ' + r.chars + ' 字符');
};
fetch('/api/memory').then(r => r.json()).then(d => renderMem(d.memory));
</script>
</body></html>
"""


def load_model(ckpt: str, device) -> None:
    global MODEL, CFG, TK, STATE, META
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    CFG = TraceFormerConfig(**blob["cfg"])
    MODEL = GridOnlyLM(CFG).to(device).eval()
    MODEL.load_state_dict(blob["state_dict"])
    TK = load_tokenizer(blob, os.path.join(ROOT, "checkpoints"))
    STATE = MODEL.init_state(1, device)
    META = {"ckpt": os.path.basename(ckpt), "params": sum(p.numel() for p in MODEL.parameters()),
            "bpc": blob.get("best_bpc"), "steps": blob.get("steps")}


def enc(text: str, device) -> torch.Tensor:
    return torch.tensor([TK.encode(text)], dtype=torch.long, device=device)


def cfg_text_limit() -> int:
    """读入材料的长度上限：一次别喂太多，否则显存/时间都吃不消。"""
    return int(CFG.max_seq_len) * 8


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # 安静点
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/memory":
            with LOCK:
                self._send(200, json.dumps({"memory": MODEL.memory_report(STATE),
                                            "meta": META}).encode())
        else:
            self._send(404, b"{}")

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/api/reset":
            with LOCK:
                global STATE
                STATE = MODEL.init_state(1, next(MODEL.parameters()).device)
                self._send(200, json.dumps({"memory": MODEL.memory_report(STATE)}).encode())
            return
        if self.path == "/api/read":
            text = str(payload.get("text", ""))[: cfg_text_limit()]
            try:
                with LOCK:
                    dev = next(MODEL.parameters()).device
                    ids = enc(text, dev)
                    MODEL.forward(ids, state=STATE)      # 读一遍 = 写进记忆
                    body = {"chars": len(text), "memory": MODEL.memory_report(STATE)}
            except Exception as exc:  # noqa: BLE001
                body = {"error": f"{type(exc).__name__}: {exc}"}
            self._send(200, json.dumps(body, ensure_ascii=False).encode("utf-8"))
            return
        if self.path != "/api/generate":
            self._send(404, b"{}")
            return
        prompt = str(payload.get("prompt", ""))[:400]
        max_new = int(payload.get("max_new", 200))
        try:
            with LOCK:
                import time
                t0 = time.time()
                ids = enc(prompt, next(MODEL.parameters()).device)
                out = MODEL.generate(ids, max_new_tokens=max_new, temperature=0.85,
                                     top_k=40, state=STATE)
                gen = TK.decode(out[0, ids.shape[1]:].tolist())
                body = {"text": prompt + gen, "memory": MODEL.memory_report(STATE),
                        "sec": time.time() - t0}
        except Exception as exc:  # noqa: BLE001
            body = {"error": f"{type(exc).__name__}: {exc}"}
        self._send(200, json.dumps(body, ensure_ascii=False).encode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "grid_only.pt"))
    ap.add_argument("--port", type=int, default=8910)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    load_model(args.ckpt, device)
    print(f"模型 {META['ckpt']}  {META['params']:,} 参数  bpc={META['bpc']:.3f}")
    print(f"打开 http://127.0.0.1:{args.port}/")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
