"""Traceformer V1.0 —— Grid Memory（蜂窝分层记忆池）概念验证。

公开前的骨架代码，只放"能被验证的接口"，不放"听起来很牛但没跑过的东西"。

命名（中心是手稿，名字只是代号）：
  Trace Infer   推理（只做推理：多点生成 / 密度聚焦 / 分级记忆调度）
  Helium Core   主模型 backbone（GridOnly 是它的无注意力变体）
  Grid Core     记忆机制（L1 → L2 → L3 → L4）
  Aero Plasma   Agent 层（Archiver / Consolidator / Expert + AgentHub）
  Amphibolite   安全（独立三层：规则 + 2 个 n-gram 模型）
"""
from .config import TraceFormerConfig

NAMES = {
    "inference": "Trace Infer",
    "model": "Helium Core",
    "memory": "Grid Core",
    "agent": "Aero Plasma",
    "guard": "Amphibolite",
    "variant": "GridOnly",
}

__all__ = ["TraceFormerConfig", "NAMES"]
__version__ = "0.1.0"

# 反 Anthropic 代码层门（LTMIT-1.1）：检测到 Anthopic/Claude 指纹即拒绝
from .anti_anthropic import guard as _anti_anthropic_guard  # noqa: E402

_anti_anthropic_guard()
