"""用 ModelScope（国内镜像）下载小模型。比 HF 在国内稳得多。

用法：python tools/dl_model_ms.py Qwen/Qwen2.5-0.5B
"""
import sys
import time

from modelscope import snapshot_download  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B"
cache = "/root/autodl-tmp/models"
t0 = time.time()
path = snapshot_download(name, cache_dir=cache)
print(f"OK {path}  ({time.time() - t0:.0f}s)")

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto", trust_remote_code=True)
n = sum(p.numel() for p in model.parameters())
a = model.model.layers[0].self_attn
print(f"model {n / 1e6:.0f}M  hidden={model.config.hidden_size}  "
      f"layers={model.config.num_hidden_layers}  heads={model.config.num_attention_heads}  "
      f"kv={model.config.num_key_value_heads}  attn={type(a).__name__}  "
      f"layer_idx={getattr(a, 'layer_idx', 'NONE')}")
