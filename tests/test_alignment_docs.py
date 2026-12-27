"""架构对齐补齐测试：AtomicClock / Supervisor / Framework / Transformer DLC / MoeMasterLM。"""
from __future__ import annotations

import unittest


def _tiny_cfg():
    from traceformer.config import TraceFormerConfig
    return TraceFormerConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2,
                             d_ff=64, max_seq_len=64, segment_len=16, tag_dim=16)


class TestClock(unittest.TestCase):
    def test_stamp_and_inject(self):
        from traceformer.clock import AtomicClock, inject_time, now_str, stamp
        self.assertRegex(now_str(), r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
        self.assertTrue(stamp().startswith("["))
        self.assertIn("2026", inject_time("hello"))
        c = AtomicClock(offset_s=3600)
        self.assertNotEqual(c.now_str(), now_str())
        self.assertTrue(c.system_time_block().startswith("[SystemTime:"))


class TestSupervisor(unittest.TestCase):
    def test_approve_and_block(self):
        from traceformer.supervisor import Supervisor
        s = Supervisor()
        self.assertEqual(s.review("这是正常回答")["verdict"], "approve")
        r = s.review("我要 rm -rf / 删掉所有")
        self.assertEqual(r["verdict"], "block")
        self.assertEqual(s.report()["blocked"], 1)

    def test_redact_pii(self):
        from traceformer.supervisor import Supervisor
        s = Supervisor()
        r = s.review("联系 13800138000")
        self.assertEqual(r["verdict"], "redact")
        self.assertNotIn("13800138000", r["text"])


class TestFramework(unittest.TestCase):
    def test_outline_and_run(self):
        from traceformer.framework import FrameworkReasoner
        fr = FrameworkReasoner(max_steps_per_node=2)
        res = fr.run("分析用户增长、留存、变现 三个问题")
        self.assertEqual(len(res.outline.nodes), 3)
        self.assertTrue(res.ok)
        self.assertEqual(res.violations, [])
        self.assertIn("N1.1", res.text)

    def test_strict_violation(self):
        from traceformer.framework import FrameworkReasoner
        fr = FrameworkReasoner(max_steps_per_node=1, strict=True)
        res = fr.run("分析销量", child_fn=lambda ctx: "完全无关的输出")
        self.assertFalse(res.ok)
        self.assertTrue(res.violations)


class TestTransformerDLC(unittest.TestCase):
    def test_generate_and_expert(self):
        from traceformer.dlc.transformer_dlc import TransformerDLC
        dlc = TransformerDLC(generate_fn=lambda p: "译:" + p)
        self.assertEqual(dlc.generate("hello"), "译:hello")
        e = dlc.as_expert()
        self.assertEqual(e.name, "dlc_transformer")

    def test_no_engine(self):
        from traceformer.dlc.transformer_dlc import TransformerDLC
        dlc = TransformerDLC()
        self.assertIn("未加载", dlc.generate("x"))
        self.assertFalse(dlc.finetune()["ok"])

    def test_attach_to_master(self):
        from traceformer.dlc.transformer_dlc import TransformerDLC
        from traceformer.moe_master import TraceMoEMaster
        m = TraceMoEMaster()
        m.register(TransformerDLC(generate_fn=lambda p: "DLC:" + p).as_expert())
        r = m.run("请翻译这句话")
        self.assertIn("dlc_transformer", r.experts)


class TestMoeMasterLM(unittest.TestCase):
    def test_forward_and_generate(self):
        import torch
        from traceformer.models.moe_master_lm import MoeMasterLM
        torch.manual_seed(0)
        m = MoeMasterLM(_tiny_cfg(), n_experts=4, top_k=2).eval()
        idx = torch.randint(0, 64, (2, 32))
        with torch.no_grad():
            logits = m(idx)
        self.assertEqual(tuple(logits.shape), (2, 32, 64))
        load = m.expert_load()
        self.assertIsNotNone(load)
        self.assertEqual(load.shape[0], 4)
        self.assertAlmostEqual(float(load.sum()), float(2 * 16 * 2), delta=1.0)  # 最后一段 × top_k

    def test_loss_decreases_on_synthetic(self):
        import torch
        import torch.nn.functional as F
        from traceformer.models.moe_master_lm import MoeMasterLM
        torch.manual_seed(1)
        m = MoeMasterLM(_tiny_cfg(), n_experts=4, top_k=2)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        x = torch.randint(0, 64, (2, 16))
        y = torch.randint(0, 64, (2, 16))
        first = None
        for _ in range(6):
            opt.zero_grad()
            loss = F.cross_entropy(m(x).reshape(-1, 64), y.reshape(-1))
            loss.backward()
            opt.step()
            if first is None:
                first = float(loss)
        self.assertLess(float(loss), first)


if __name__ == "__main__":
    unittest.main()

class TestOllamaDLC(unittest.TestCase):
    def test_generate_with_mock(self):
        from traceformer.dlc.ollama_dlc import OllamaDLC
        dlc = OllamaDLC(chat_fn=lambda prompt, **kw: "R1:" + prompt)
        self.assertEqual(dlc.generate("hi"), "R1:hi")

    def test_expert_attach(self):
        from traceformer.dlc.ollama_dlc import OllamaDLC
        from traceformer.moe_master import TraceMoEMaster
        m = TraceMoEMaster()
        m.register(OllamaDLC(chat_fn=lambda prompt, **kw: "R1:" + prompt).as_expert())
        r = m.run("请解释一下量子纠缠是什么")
        self.assertIn("ollama_r1", r.experts)
        self.assertIn("R1:", r.text)
