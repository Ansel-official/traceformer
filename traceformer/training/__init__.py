"""训练相关工具：检索器的弱监督监督信号。

对外只暴露 loss 与指标，不碰模型内部结构。
"""
from .retrieval import recall_at_1, retrieval_loss

__all__ = ["retrieval_loss", "recall_at_1"]
