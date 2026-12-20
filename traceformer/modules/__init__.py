"""可替换积木集合。

约定：每个模块只依赖 (cfg, 输入张量)，不直接持有别层的状态，
         这样单独把某一个类替换成实验版本时，不需要改上层调用。
"""
from .attention import MultiHeadAttention, attention_kernel, causal_mask
from .grid_memory import GridMemory, MemoryPool, MemoryState
from .grid_memory_layer import GridMemoryLayer
from .sparse_focus import SparseFocusAttention
from .transformer_layer import FeedForward, TransformerLayer

__all__ = [
    "MultiHeadAttention",
    "attention_kernel",
    "causal_mask",
    "GridMemory",
    "MemoryPool",
    "MemoryState",
    "GridMemoryLayer",
    "SparseFocusAttention",
    "FeedForward",
    "TransformerLayer",
]
