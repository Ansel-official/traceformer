"""分词器适配层：字符级和 BPE 必须行为一致（encode/decode 往返）。"""
from __future__ import annotations

import os
import unittest

from traceformer.tokenizer import BpeTokenizer, CharTokenizer, load_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BPE = os.path.join(ROOT, "checkpoints", "bpe.json")


class TestCharTokenizer(unittest.TestCase):
    def test_roundtrip(self):
        stoi = {"a": 0, "b": 1, "<unk>": 2}
        itos = ["a", "b", "<unk>"]
        tk = CharTokenizer(stoi, itos)
        self.assertEqual(tk.encode("ab"), [0, 1])
        self.assertEqual(tk.decode([0, 1]), "ab")

    def test_unknown_char(self):
        tk = CharTokenizer({"a": 0, "<unk>": 1}, ["a", "<unk>"])
        self.assertEqual(tk.encode("az"), [0, 1])
        self.assertEqual(tk.vocab_size, 2)


@unittest.skipUnless(os.path.exists(BPE), "没有 bpe.json，跳过")
class TestBpeTokenizer(unittest.TestCase):
    def setUp(self):
        self.tk = BpeTokenizer(BPE)

    def test_roundtrip(self):
        text = "蜂窝分层记忆池"
        self.assertEqual(self.tk.decode(self.tk.encode(text)), text)

    def test_compression(self):
        text = "记忆" * 50
        ids = self.tk.encode(text)
        self.assertLess(len(ids), len(text), "BPE 应该比字符级更短")

    def test_vocab_size(self):
        # 词表大小会随语料变（8192 / 16384 都训过），所以只断言"合理"而不是具体值
        self.assertGreaterEqual(self.tk.vocab_size, 1024)
        self.assertLessEqual(self.tk.vocab_size, 65536)


class TestLoader(unittest.TestCase):
    def test_char_blob(self):
        tk = load_tokenizer({"tokenizer": "char", "stoi": {"a": 0}, "itos": ["a"]})
        self.assertEqual(tk.kind, "char")

    @unittest.skipUnless(os.path.exists(BPE), "没有 bpe.json，跳过")
    def test_bpe_blob(self):
        tk = load_tokenizer({"tokenizer": "bpe", "tokenizer_path": BPE}, ".")
        self.assertEqual(tk.kind, "bpe")
        self.assertGreater(tk.vocab_size, 1024)


if __name__ == "__main__":
    unittest.main()
