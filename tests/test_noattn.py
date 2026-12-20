"""Grid-Only（无注意力）模型的单测。

重点验证三件事：
  1. **真的没有注意力** —— 模型里不该出现 MultiheadAttention / SDPA
  2. **因果性** —— 改未来的 token 不能影响过去的 logits（卷积左侧 pad 必须写对）
  3. **推理** —— generate 能跑、记忆会被写、跨调用可以续接
"""
from __future__ import annotations

import unittest

import torch

from traceformer.config import TraceFormerConfig
from traceformer.models import GridOnlyLM
from traceformer.modules.noattn import CausalConvMixer, MemoryFuse


def small_cfg(**kw):
    base = dict(vocab_size=48, d_model=64, n_heads=4, n_layers=3, d_ff=128,
                segment_len=16, max_seq_len=64, n_l2=16, n_l3=8,
                n_slot_tokens=2, mem_topk=2, conv_kernel=5)
    base.update(kw)
    return TraceFormerConfig(**base)


class TestNoAttention(unittest.TestCase):
    def test_model_has_no_attention_module(self):
        cfg = small_cfg()
        m = GridOnlyLM(cfg)
        names = [type(mod).__name__.lower() for mod in m.modules()]
        for bad in ("multiheadattention", "scaled_dot_product"):
            self.assertFalse(any(bad in n for n in names), f"模型里出现了 {bad}")

    def test_conv_is_causal(self):
        torch.manual_seed(0)
        conv = CausalConvMixer(32, k=5).eval()
        x = torch.randn(2, 10, 32)
        with torch.no_grad():
            y = conv(x)
            x2 = x.clone()
            x2[:, 7:] += 5.0          # 只改未来的位置
            y2 = conv(x2)
        # 前 7 个位置不能被影响
        self.assertTrue(torch.allclose(y[:, :7], y2[:, :7], atol=1e-6),
                        "卷积不是因果的：改了未来却影响了过去")
        # 后面的位置应当变化
        self.assertFalse(torch.allclose(y[:, 7:], y2[:, 7:], atol=1e-4))

    def test_whole_model_is_causal(self):
        cfg = small_cfg()
        torch.manual_seed(0)
        m = GridOnlyLM(cfg).eval()
        x = torch.randint(0, 48, (2, 32))
        with torch.no_grad():
            a = m(x)
            x2 = x.clone()
            x2[:, 20:] = (x2[:, 20:] + 7) % 48
            b = m(x2)
        self.assertTrue(torch.allclose(a[:, :20], b[:, :20], atol=1e-5),
                        "整体不是因果的")

    def test_forward_shapes(self):
        cfg = small_cfg()
        m = GridOnlyLM(cfg)
        out = m(torch.randint(0, 48, (2, 32)))
        self.assertEqual(out.shape, (2, 32, 48))

    def test_memory_fuse_handles_empty(self):
        fuse = MemoryFuse(32).eval()
        x = torch.randn(2, 8, 32)
        self.assertIsNone(fuse(x, None))
        self.assertIsNone(fuse(x, torch.zeros(2, 0, 32)))

    def test_memory_is_written(self):
        cfg = small_cfg()
        m = GridOnlyLM(cfg).eval()
        st = m.init_state(1)
        with torch.no_grad():
            m(torch.randint(0, 48, (1, 64)), state=st)
        self.assertGreater(int(st.step), 0)
        self.assertGreater(int(st.ptr2), 0)


class TestGenerate(unittest.TestCase):
    def test_generate_length(self):
        cfg = small_cfg()
        m = GridOnlyLM(cfg).eval()
        ids = torch.randint(0, 48, (1, 20))
        out = m.generate(ids, max_new_tokens=12, top_k=8)
        self.assertEqual(out.shape, (1, 32))
        self.assertTrue(torch.equal(out[:, :20], ids))

    def test_generate_keeps_memory(self):
        cfg = small_cfg()
        m = GridOnlyLM(cfg).eval()
        st = m.init_state(1)
        m.generate(torch.randint(0, 48, (1, 40)), max_new_tokens=8, state=st, top_k=8)
        self.assertGreater(int(st.step), 0)

    def test_session_can_continue(self):
        """同一个 state 跨两次调用继续（模拟多轮对话共用一块记忆板）。"""
        cfg = small_cfg()
        m = GridOnlyLM(cfg).eval()
        st = m.init_state(1)
        a = m.generate(torch.randint(0, 48, (1, 32)), max_new_tokens=4, state=st, top_k=8)
        before = int(st.step)
        b = m.generate(a, max_new_tokens=4, state=st, top_k=8)
        self.assertGreaterEqual(int(st.step), before)
        self.assertEqual(b.shape[1], a.shape[1] + 4)


if __name__ == "__main__":
    unittest.main()
