"""统一的分词器适配层：字符级和 BPE 用同一套接口。

    tok.encode(text) -> list[int]
    tok.decode(ids)  -> str
    tok.vocab_size

checkpoint 里用 `"tokenizer": "bpe"` / `"char"` 区分，`load_tokenizer(blob)` 自动挑。
"""
from __future__ import annotations

import os


class CharTokenizer:
    """字符级：之前一直用的那种，stoi/itos 直接存进 checkpoint。"""

    kind = "char"

    def __init__(self, stoi: dict[str, int], itos: list[str]):
        self.stoi = stoi
        self.itos = itos

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        unk = self.stoi["<unk>"]
        return [self.stoi.get(c, unk) for c in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


class BpeTokenizer:
    """BPE：词表 8192，平均 2.4~2.9 个字/token，同样的上下文能装更多字。"""

    kind = "bpe"

    def __init__(self, path: str):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(path)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text).ids

    def decode(self, ids) -> str:
        return self._tok.decode([int(i) for i in ids])


def load_tokenizer(blob: dict, base_dir: str | None = None):
    """从 checkpoint 的 blobs 里恢复分词器。"""
    kind = blob.get("tokenizer", "char")
    if kind == "bpe":
        path = blob.get("tokenizer_path")
        if not path or not os.path.exists(path):
            # checkpoint 可能在别的机器上生成，路径失效时退回约定位置
            path = os.path.join(base_dir or ".", "bpe.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到 BPE 词表：{path}")
        return BpeTokenizer(path)
    return CharTokenizer(blob["stoi"], blob["itos"])
