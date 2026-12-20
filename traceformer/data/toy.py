"""Toy Dataset —— 长程回忆的合成任务（不需要外部数据，纯 torch 生成）

两个任务，都是"很久以前出现过的东西，现在要复述出来"：

  copy    [BOS] payload(P) [SEP] filler(F) [ASK] payload(P) [EOS]
  needle  [BOS] filler_a   payload(P) [SEP] filler_b [ASK] payload(P) [EOS]

payload 是随机的内容词，filler 是另一组填充词（词表不重叠，模型必须区分"内容"和"噪声"）。
只有最后那次 payload 和 EOS 计入 loss，所以信号非常干净。

序列长度精确等于 seq_len：
    total = 1(BOS) + P + 1(SEP) + F + 1(ASK) + P + 1(EOS) = 2P + F + 4
    =>  F = seq_len - 2P - 4
"""
from __future__ import annotations

import torch

# 特殊 token
PAD, BOS, SEP, ASK, EOS = 0, 1, 2, 3, 4

# 两个互不重叠的词池
CONTENT_START, CONTENT_N = 8, 64      # 8..71    内容词（payload 用）
FILLER_START, FILLER_N = 80, 64       # 80..143  填充词（filler 用）

IGNORE = -100                          # CrossEntropy 的忽略标签


def make_batch(
    task: str = "copy",
    batch: int = 4,
    seq_len: int = 256,
    device: torch.device | str = "cpu",
    payload_len: int = 8,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """生成一个 batch。

    返回:
        ids    [B, N]  int64  输入 token
        labels [B, N]  int64  已右移一位的目标（-100 = 不算 loss）
    """
    if task not in ("copy", "needle"):
        raise ValueError(f"未知任务 {task!r}，只支持 'copy' / 'needle'")
    p = payload_len
    f = seq_len - 2 * p - 4
    if f < p + 1:
        raise ValueError(f"seq_len={seq_len} 太短，payload_len={p} 时至少需要 {3 * p + 5}")

    dev = torch.device(device)
    gen = generator

    def content(shape):
        return torch.randint(CONTENT_START, CONTENT_START + CONTENT_N, shape, device=dev, generator=gen)

    def filler(shape):
        return torch.randint(FILLER_START, FILLER_START + FILLER_N, shape, device=dev, generator=gen)

    payload = content((batch, p))                       # [B,P] 每条样本都不一样
    one = lambda v: torch.full((batch, 1), v, dtype=torch.long, device=dev)  # noqa: E731

    if task == "copy":
        body = filler((batch, f))                       # [B,F]
        parts = [one(BOS), payload, one(SEP), body, one(ASK), payload, one(EOS)]
    else:
        fa = f // 2
        fb = f - fa
        parts = [
            one(BOS),
            filler((batch, fa)),
            payload,
            one(SEP),
            filler((batch, fb)),
            one(ASK),
            payload,
            one(EOS),
        ]

    ids = torch.cat(parts, dim=1)                       # [B,N]
    assert ids.shape[1] == seq_len, (ids.shape, seq_len)

    # 标签：只教最后那次 payload + EOS（模型必须靠记忆把它捞回来）
    start = seq_len - p - 1                             # 最终 payload 的起始位置
    shifted = ids[:, 1:]                                # [B,N-1] 位置 t 要预测的值
    keep = torch.arange(seq_len - 1, device=dev) >= (start - 1)   # [N-1]
    labels = torch.where(keep.unsqueeze(0), shifted, torch.full_like(shifted, IGNORE))
    labels = torch.cat([labels, torch.full((batch, 1), IGNORE, dtype=torch.long, device=dev)], dim=1)
    return ids, labels


# --------------------------------------------------------------------------- #
# kv_recall：每段埋一个键值对，末尾用 key 查 value
# 这是验证"检索器能不能学会"的关键任务：
#   - 如果答案是常量（比如永远在第 0 段），路由器只要学个偏置就行，测不出东西
#   - 这里答案落在哪一段，完全由末尾查询的 key 决定 —— 必须真的做内容检索
# --------------------------------------------------------------------------- #
KEY_START, KEY_N = 8, 16      # key  8..23
VAL_START, VAL_N = 24, 16     # value 24..39


def make_kv_batch(
    batch: int = 4,
    segment_len: int = 64,
    n_pairs: int = 7,
    device="cpu",
    generator: torch.Generator | None = None,
    pair_offset: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """把 (n_pairs+1) 个 segment 拼成一条序列。

    段 0..P-1：填充词里插一个 (key, value) 对，位置随机
    段 P     ：填充 + 末尾 [ASK, key_q, value_q, EOS]

    返回:
        ids    [B, N]  N = (n_pairs+1) * segment_len
        labels [B, N]  只有"预测 value_q"那一位不是 -100
        meta   {"answer_seg": [B] long, "answer_pos": [B] long}
    """
    dev = torch.device(device)
    n_seg = n_pairs + 1
    n = n_seg * segment_len
    b = batch

    def rand(a, z, shape):
        return torch.randint(a, z, shape, device=dev, generator=generator)

    ids = rand(FILLER_START, FILLER_START + 8, (b, n)).clone()   # 填充词只用 8 个（高频重复，像真实文本里的虚词）
    ids[:, 0] = BOS

    # 每个样本自己的一套 key/value。
    # key 必须**样本内唯一**：否则同一个 key 出现两次、value 不同，答案就是多义的，
    # 模型再怎么练也只能停在"均价"上（实测会卡在 ln(值表大小) 附近）。
    key = torch.stack([
        torch.randperm(KEY_N, device=dev, generator=generator)[:n_pairs] + KEY_START
        for _ in range(b)
    ])                                                  # [B,P]
    val = rand(VAL_START, VAL_START + VAL_N, (b, n_pairs))

    bidx = torch.arange(b, device=dev)
    # 每段埋一个键值对
    for s in range(n_pairs):
        base = s * segment_len
        if pair_offset is None:
            off = rand(0, max(1, segment_len - 16), (b,)) + base + 8
        else:
            off = torch.full((b,), base + pair_offset, device=dev, dtype=torch.long)
        ids[bidx, off] = key[:, s]
        ids[bidx, off + 1] = val[:, s]

    # 查询段
    qseg = n_pairs
    base = qseg * segment_len
    pick = rand(0, n_pairs, (b,))
    qkey = key[bidx, pick]
    qval = val[bidx, pick]

    # 查询段：key 在前、ASK 在后 —— 标准 induction 布局。
    # 这样在 ASK 位置，前一个 token 正好是 key_q，注意力才有东西可以匹配；
    # 反过来（ASK 在前）indction head 匹配到的是 ASK 本身，什么也找不到。
    ids[:, base + segment_len - 4] = qkey
    ids[:, base + segment_len - 3] = ASK
    ids[:, base + segment_len - 2] = qval
    ids[:, base + segment_len - 1] = EOS

    # 只在"预测 value_q"那一位算 loss（ASK 位置预测下一个 token = 答案）
    labels = torch.full((b, n), IGNORE, dtype=torch.long, device=dev)
    labels[bidx, base + segment_len - 3] = qval

    meta = {
        "answer_seg": pick.to(torch.long),                       # [B] 答案在第几段
        "answer_pos": (pick * segment_len).to(torch.long),        # [B]
    }
    return ids, labels, meta
