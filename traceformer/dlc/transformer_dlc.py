"""核心模块七：Transformer DLC 兼容外挂（独立插件层）。

- **纯血主线**：主架构零 attention（GridOnly / Trace Infer 皆自研），本包是**唯一的** Transformer 兼容层，
  且与主架构在物理代码层面解耦（只有用到时才 import）。
- **独立 DLC 插槽**：Transformer 引擎通过 `CallableExpert` 挂到 Trace MOE Master 上 ——
  「用我们的外壳（TSC / 路由 / 记忆 / MoE Master），跑他们的引擎」。
- **定向优化**：DLC 内部保留对旧模型做微调 / 轻量化的能力（wraps a torch model's parameters）。

用法::

    from traceformer.dlc.transformer_dlc import TransformerDLC
    dlc = TransformerDLC(generate_fn=my_fn)   # or model=...
    master.register(dlc.as_expert())
"""
from __future__ import annotations

__all__ = ["TransformerDLC"]


class TransformerDLC:
    """Transformer 兼容外挂：独立插件，非核心依赖。"""

    def __init__(self, model=None, generate_fn=None, name: str = "dlc_transformer",
                 keywords: tuple = ("翻译", "摘要", "续写", "生成"), boost: float = 0.55):
        self.model = model
        self.generate_fn = generate_fn
        self.name = name
        self.keywords = tuple(keywords)
        self.boost = float(boost)
        self.loaded = (model is not None) or (generate_fn is not None)

    # ---- 生成（优先外部 generate_fn；否则试模型自身的 generate）----
    def generate(self, prompt: str, max_new_tokens: int = 64) -> str:
        if self.generate_fn is not None:
            return str(self.generate_fn(prompt))
        m = self.model
        if m is not None and hasattr(m, "generate"):
            try:
                out = m.generate(prompt, max_new_tokens=max_new_tokens)
                return str(out)
            except Exception as e:  # noqa: BLE001
                return f"（DLC 生成失败：{e}）"
        return "（DLC 未加载任何引擎：传入 model 或 generate_fn）"

    # ---- 挂到 Trace MOE Master ----
    def as_expert(self):
        from ..moe_master import CallableExpert
        return CallableExpert(self.name, "Transformer DLC", fn=self.generate,
                              keyword=self.keywords, boost=self.boost, output="text")

    # ---- 微调入口（保留接口）----
    def finetune(self, data=None, steps: int = 0) -> dict:
        if self.model is None or not hasattr(self.model, "parameters"):
            return {"ok": False, "reason": "no torch model loaded"}
        n = sum(p.numel() for p in self.model.parameters())
        return {"ok": True, "params": n, "steps": int(steps), "note": "DLC 微调接口占位"}
