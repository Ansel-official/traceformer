"""模型层的正确性测试。

最重要的两条：
    1. 因果性：改动未来 token 不能影响过去位置的 logits
    2. 退化等价：当 segment_len == 序列长度（记忆不参与）时，
       Traceformer 与标准 Transformer 在权重对齐后 logits 必须**逐位相同**
       —— 这是"SparseFocus 是零数值漂移的 drop-in 替换"的硬证据
"""
from __future__ import annotations

import unittest

import torch

from tests import tiny_cfg
from traceformer.models import TinyStandardLM, TinyTraceformerLM
from traceformer.modules.attention import attention_kernel, split_heads


def _align(std: TinyStandardLM, tr: TinyTraceformerLM) -> None:
    """把 Traceformer 的权重灌进基线（两边的 block 子模块同名同形状）。"""
    src = tr.state_dict()
    dst = std.state_dict()
    common = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
    std.load_state_dict({**dst, **common})


class TestShapes(unittest.TestCase):
    def test_arbitrary_lengths(self):
        cfg = tiny_cfg(segment_len=16)
        m = TinyTraceformerLM(cfg).eval()
        for n in (1, 15, 16, 17, 40):
            with torch.no_grad():
                out = m(torch.randint(0, cfg.vocab_size, (2, n)))
            self.assertEqual(tuple(out.shape), (2, n, cfg.vocab_size))

    def test_levels_param_passthrough(self):
        cfg = tiny_cfg(segment_len=8)
        m = TinyTraceformerLM(cfg).eval()
        with torch.no_grad():
            a = m(torch.randint(0, cfg.vocab_size, (1, 32)), levels=("L1",))
            b = m(torch.randint(0, cfg.vocab_size, (1, 32)), levels=("L1", "L2"))
        self.assertEqual(tuple(a.shape), tuple(b.shape))


class TestCausality(unittest.TestCase):
    def test_future_does_not_leak(self):
        cfg = tiny_cfg(segment_len=16)
        torch.manual_seed(0)
        m = TinyTraceformerLM(cfg).eval()
        a = torch.randint(0, cfg.vocab_size, (1, 48))
        b = a.clone()
        b[0, 32:] = torch.randint(0, cfg.vocab_size, (16,))
        with torch.no_grad():
            la, lb = m(a), m(b)
        self.assertLess(float((la[0, :32] - lb[0, :32]).abs().max()), 1e-6)


class TestDegeneration(unittest.TestCase):
    def test_identical_logits_when_single_segment(self):
        cfg = tiny_cfg(segment_len=16, max_seq_len=64)
        torch.manual_seed(1234)
        std = TinyStandardLM(cfg).eval()
        tr = TinyTraceformerLM(cfg).eval()
        _align(std, tr)
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        with torch.no_grad():
            d = (std(x) - tr(x)).abs().max()
        self.assertEqual(float(d), 0.0)


class TestSoftcap(unittest.TestCase):
    """§3 动态范围 limiter：把注意力权重的动态范围压住。"""

    def test_softcap_changes_output(self):
        q = torch.tensor([[[[1.0, 0.0]]]])                    # [1,1,1,2]
        k = torch.tensor([[[[100.0, 0.0], [0.0, 1.0]]]])     # [1,1,2,2]
        v = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])       # [1,1,2,2]
        plain = attention_kernel(q, k, v, impl="eager", causal=False)
        capped = attention_kernel(q, k, v, impl="eager", causal=False, softcap=1.0)
        self.assertAlmostEqual(float(plain[0, 0, 0, 0]), 1.0, places=3)
        # softcap 之后不再是"全押第一个 token"
        self.assertLess(float(capped[0, 0, 0, 0]), 0.95)

    def test_softcap_no_nan(self):
        q = torch.randn(2, 2, 5, 4)
        k = torch.randn(2, 2, 5, 4)
        v = torch.randn(2, 2, 5, 4)
        out = attention_kernel(q, k, v, impl="eager", causal=True, softcap=2.0)
        self.assertFalse(bool(torch.isnan(out).any()))

    def test_split_heads_roundtrip(self):
        x = torch.randn(2, 5, 8)
        h = split_heads(x, 2)
        self.assertEqual(tuple(h.shape), (2, 2, 5, 4))


if __name__ == "__main__":
    unittest.main()
