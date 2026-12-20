"""下载预训练小模型到本地缓存（走 hf-mirror）。

用法：python tools/dl_model.py Qwen/Qwen2.5-0.5B
"""
import os
import sys
import time

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"   # 强制覆盖（镜像站，国内可达）
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B"
t0 = time.time()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

print(f"HF_ENDPOINT={os.environ['HF_ENDPOINT']}", flush=True)
tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
print(f"tokenizer ok ({time.time() - t0:.0f}s)", flush=True)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", trust_remote_code=True)
n = sum(p.numel() for p in model.parameters())
print(f"model ok: {n / 1e6:.0f}M params, hidden={model.config.hidden_size}, "
      f"layers={model.config.num_hidden_layers}, dtype={model.dtype} "
      f"({time.time() - t0:.0f}s)", flush=True)
print("layers:", len(model.model.layers), " attn:", type(model.model.layers[0].self_attn).__name__)
print("layer has layer_idx attr:", hasattr(model.model.layers[0].self_attn, "layer_idx"))
