"""看一眼 Qwen2.5 的 rotary 模块挂在哪、以及 kernels 是从哪触发���"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import AutoModelForCausalLM  # noqa: E402

p = "/root/autodl-tmp/models/models/Qwen--Qwen2.5-0.5B/snapshots/master"
m = AutoModelForCausalLM.from_pretrained(p, dtype="float32")
print("rotary modules:", [n for n, _ in m.named_modules() if "rotary" in n.lower()])
print("attn type:", type(m.model.layers[0].self_attn).__name__)
print("cfg rope_theta:", getattr(m.config, "rope_theta", None))
print("model.config._attn_implementation:", getattr(m.config, "_attn_implementation", None))
# 找 kernels 调用点
import transformers  # noqa: E402

root = os.path.dirname(transformers.__file__)
hits = []
for dirpath, _d, files in os.walk(root):
    for fn in files:
        if not fn.endswith(".py"):
            continue
        fp = os.path.join(dirpath, fn)
        try:
            t = open(fp, "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if "get_kernel" in t:
            hits.append(fp.replace(root, "transformers"))
print("kernels call sites:", hits[:8])
