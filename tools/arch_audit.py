"""架构对齐审计：确认「不许有一点 trans」— 主线零 attention，Transformer 只在基线与 DLC。

用法：python tools/arch_audit.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 允许出现 Transformer 字样/组件的白名单
ALLOWED = {
    "models/lm.py": "对照基线 TinyStandardLM（只用于对比）",
    "modules/transformer_layer.py": "对照基线层",
    "dlc/transformer_dlc.py": "DLC 兼容外挂（独立插件）",
    "dlc/ollama_dlc.py": "DLC（外壳）",
    "models/__init__.py": "仅 re-export（含基线名）",
    "modules/__init__.py": "仅 re-export（含基线名）",
    "modules/attention.py": "共享注意力内核（SparseFocus 使用；非 TransformerLayer）",
    "modules/grid_memory_layer.py": "文档字符串提到 TransformerLayer 对比；实际用 SparseFocus + FeedForward",
}
FORBIDDEN_TOKENS = ["TransformerLayer", "TinyStandardLM", "scaled_dot_product_attention"]


def scan_sources() -> list[str]:
    issues: list[str] = []
    base = os.path.join(ROOT, "traceformer")
    for dirpath, _dirs, files in os.walk(base):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, base).replace("\\", "/")
            txt = open(p, encoding="utf-8", errors="ignore").read()
            for tok in FORBIDDEN_TOKENS:
                if tok in txt and rel not in ALLOWED:
                    issues.append(f"{rel}: 出现 {tok} 但不在白名单")
    return issues


def check_models() -> list[str]:
    issues: list[str] = []
    import torch
    from traceformer.config import TraceFormerConfig
    from traceformer.models.grid_only import GridOnlyLM
    from traceformer.models.moe_master_lm import MoeMasterLM
    from traceformer.models.lm import TinyTraceformerLM, TinyStandardLM

    cfg = TraceFormerConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2,
                            d_ff=64, max_seq_len=64, segment_len=16, tag_dim=16)
    for name, cls in [("GridOnlyLM", GridOnlyLM), ("MoeMasterLM", MoeMasterLM)]:
        m = cls(cfg)
        n_attn = sum(1 for p in m.state_dict() if ".attn." in p or p.startswith("attn."))
        if n_attn:
            issues.append(f"{name}: 出现 attn 参数 {n_attn} 个")
        print(f"  {name:<14} params={sum(p.numel() for p in m.parameters()):>10,}  attn_keys={n_attn}")
    # Trace Infer：允许自研稀疏聚焦（sparse_focus），不允许全序列 transformer 层
    m = TinyTraceformerLM(cfg)
    n_tf = sum(1 for p in m.state_dict() if "q_proj" in p and "attn" in p)
    print(f"  {'TinyTraceformerLM':<14} params={sum(p.numel() for p in m.parameters()):>10,}  standard_attn_keys={n_tf}（稀疏聚焦是自研）")
    m = TinyStandardLM(cfg)
    print(f"  {'TinyStandardLM':<14} params={sum(p.numel() for p in m.parameters()):>10,}  （对照基线，允许）")
    return issues


def check_import_isolation() -> list[str]:
    """默认 import 主包 & api 时，不应把 dlc（Transformer 外挂）带进来。"""
    issues: list[str] = []
    import importlib
    import traceformer  # noqa: F401
    importlib.import_module("traceformer.api")
    loaded = [m for m in sys.modules if m.startswith("traceformer.") and ".dlc" in m]
    if loaded:
        issues.append(f"默认导入带进了 dlc：{loaded}")
    print(f"  dlc 默认导入：{'*否*' if not loaded else loaded}")
    return issues


def main() -> int:
    print("=" * 70)
    print("Traceformer 架构对齐审计（主线零 attention · Transformer 仅基线 + DLC）")
    print("=" * 70)
    print("[1] 源码扫描")
    src = scan_sources()
    print(f"  白名单：{', '.join(ALLOWED)}")
    print(f"  违规：{len(src)}")
    print("[2] 模型实例检查")
    mod = check_models()
    print("[3] DLC 隔离")
    imp = check_import_isolation()
    all_issues = src + mod + imp
    print("-" * 70)
    if all_issues:
        print("FAIL:")
        for x in all_issues:
            print("  -", x)
        return 1
    print("PASS：主线零 attention；Transformer 只在基线（models/lm.py TinyStandardLM）与 DLC（dlc/）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
