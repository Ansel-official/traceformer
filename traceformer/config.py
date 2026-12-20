"""全局配置：所有模块共用的超参，集中在这里方便一次性换掉。

设计原则：一个 dataclass 打天下，模块之间只传 cfg 不传裸参数，
这样后面把某一个积木换掉（比如 L2 的检索换成向量库）不用改调用方。

字段按手稿章节编排，方便把每个超参追溯到设计条目：
    §1.1 → tag_dim / tag_hint_scale
    §2   → lock_len_threshold / lock_turn_threshold
    §3   → attn_impl / logit_softcap
    §5   → n_l2 / n_l3 / n_l4 / decay_lambda / refresh_on_hit
    §6   → token_budget
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TraceFormerConfig:
    # ---------------- 词表 / 尺寸 ----------------
    vocab_size: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 512           # SwiGLU 的隐层宽度
    dropout: float = 0.0
    max_seq_len: int = 4096   # 学习式绝对位置编码的上限

    # ---------------- §3 注意力实现 ----------------
    # "sdpa"  : PyTorch 融合内核，不显式物化 [B,H,T,T] 分数矩阵
    # "eager" : 手写 softmax(QK^T)V，会把分数矩阵显式存下来
    #           —— 长度扫描时用它才能肉眼看到 O(N^2) 的显存爆炸
    attn_impl: str = "sdpa"
    # >0 时对注意力 logits 做 softcap: s <- cap·tanh(s/cap)，
    # 把注意力权重的动态范围压进 (-cap, +cap)（手稿"动态范围 limiter"）。
    # sdpa 内核不支持自定义 softcap，开这个会自动回退到 eager。
    logit_softcap: float = 0.0

    # ---------------- §1.1 标签空间 ----------------
    tag_dim: int = 64         # TAG 维度（§1.1 编码器与 §5 归档必须一致）
    tag_hint_scale: float = 0.5  # 外部 TAG 注入检索空间的强度（0 = 只用模型自学）

    # ---------------- §1.1 词法通道（混合检索） ----------------
    # 实测（docs/04）：单向量 + 无条件 + 从零训练的 TAG 编码器，在"段里大部分是噪声"
    # 的情况下根本冷启动不了（ret_loss 精确停在 ln N）。所以保留一条**词法通路**：
    # 用段内 IDF（越罕见越重要）给每个 token 加权，哈希到同一 tag_dim 空间，
    # 与学习到的语义相似度直接相加。lex_weight=0 即关闭，退化成纯语义检索。
    lex_weight: float = 2.0
    # 槽内容用"IDF 最高的 S 个 token 的真实隐状态"，而不是冻住的 Perceiver 压缩。
    # 关闭它 = 回到 V1 的压缩器行为（会退化，见 docs/04/05）。
    idf_slots: bool = True

    # ---------------- §5 Grid Memory / 蜂窝分层记忆池 ----------------
    # L1 处理池大小 = 一个 segment 的 token 数。
    # docs/13 实测：段长是"墙钟开销"和"记忆利用率"的权衡旋钮 ——
    # 段越短，段循环的调度开销越大（seq=512 时 32/64/128/256 → 5.06×/2.35×/1.11×/0.99×）；
    # 段越长，记忆被调用的次数越少。真实文本上 seq=512 的最优值是 128。
    segment_len: int = 64
    n_slot_tokens: int = 4    # 每个记忆槽用几个 token 表示（1 个槽 = 4 个 KV）
    mem_heads: int = 1        # 压缩器（Perceiver）的注意力头数，1 头最省参数
    n_l2: int = 64            # L2 短期池槽位数（环形缓冲）
    n_l3: int = 256           # L3 长期池槽位数（空位优先 + 重要度驱逐）
    n_l4: int = 16            # L4 高层框架池槽位数（只由 Archiver 写）
    # >0 时每 N 个 segment 归并成一个 episode 框架写进 L4（会话内，不推荐）
    episode_segments: int = 0
    # 会话结束时写**一个** L4 框架 —— 手稿原图："结束/转给L4"、"在每次对话结束后子任务 Agent 归档"。
    # L4 的注入次数应当极少（每个会话一次），不是每个 episode 一次。
    l4_closeout: bool = False
    mem_topk: int = 8         # 每个 segment 检索多少个槽
    # §3.3 局部密度聚焦：段内只允许看「keyword 锚点 + 窗口」，0 = 关闭（默认）
    anchor_topk: int = 0
    anchor_window: int = 8
    l2_gate: float = 0.25     # L2 命中阈值：top-1 的 softmax 置信度 >= 它就算命中
    gate_tau: float = 0.1     # 命中判定的 softmax 温度（余弦相似度 -> 概率）
    hit_bonus: float = 0.05   # 高频记忆加成（手稿"高频关键词优先"）
    decay_lambda: float = 0.05  # 衰减强度：score -= λ·log(1+age)
    refresh_on_hit: bool = True  # 被检索命中就刷新 age（LFU/LRU 混合）
    # 分层下探门控：True = L2 命中就**硬锁** L3/L4（手稿"L2 找到就不用查 L3"的字面实现）。
    # 实测（docs/06）：做成硬锁会让晋升进 L3 的旧记忆召回直接掉到 0 ——
    # 因为"L2 top1 置信度够高"并不等于"答案就在 L2"。所以默认 False：
    # 正确性优先，先全池检索；等有了可靠的命中判据再打开它省算力。
    hierarchical: bool = False

    # ---------------- §1.2 / §2 分流与锁容 ----------------
    lock_len_threshold: int = 256   # 动态锁容阈值一（tokens）
    lock_turn_threshold: int = 3    # 动态锁容阈值二（对话轮数）

    # ---------------- §6 token 预算 ----------------
    token_budget: int = 8192        # 单轮允许消耗的 token 总量

    # ---------------- Grid-Only（无 Transformer）----------------
    # docs/20：完全不用注意力时，段内靠"因果深度卷积"做局部混合。
    # 卷积核 5 意味着单层只看最近 5 个 token；8 层堆起来感受野 ~33，其余全靠记忆。
    conv_kernel: int = 5
    # 膨胀系数（WaveNet 式）：1=普通卷积；2/4/8 把单层感受野从 5 拉到 9/17/33
    conv_dilation: int = 1
    # 多尺度膨胀循环：如 (1,2,4) 表示第 i 层用 cycle[i % len]，兼顾局部与长程
    conv_dilation_cycle: tuple = ()
    # 记忆融合时最多看多少个槽（不是全局注意力，是一次查表：M 个槽里加权求和）
    fuse_slots: int = 8
    # **关键旋钮**：除了按 TAG 检索，还无条件把"最近 K 段"也塞进记忆。
    # 没有它，纯相似度检索经常捞回很久以前的无关段，而真正需要的"上一段"反而捞不到
    # —— 实测（docs/19/20）记忆贡献≈0，主要就是栽在这里。
    recency_slots: int = 2

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, "d_model 必须能被 n_heads 整除"
        assert self.d_model % self.mem_heads == 0, "d_model 必须能被 mem_heads 整除"
        assert self.max_seq_len >= self.segment_len
        assert self.segment_len >= self.n_slot_tokens, "段长必须 >= 槽位数（IDF 挑 token 时按段取）"
        assert self.tag_dim > 0, "tag_dim 必须为正"
