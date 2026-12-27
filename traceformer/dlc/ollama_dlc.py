"""DLC：Ollama 本地模型接入（如 DeepSeek-R1）—— 「用我们的外壳，跑他们的引擎」。

- 外壳：TSC 安全闸 + 分水岭路由 + Trace MOE Master 专家席（我们的）
- 引擎：Ollama 本地推理（他们的）
- 不改权重，不改模型结构 —— 只把它挂成一个专家（`CallableExpert`）

用法::

    from traceformer.dlc.ollama_dlc import OllamaDLC
    from traceformer.moe_master import TraceMoEMaster
    m = TraceMoEMaster()
    m.register(OllamaDLC().as_expert())
    print(m.run("用一句话解释什么是记忆").text)
"""
from __future__ import annotations

import json
import urllib.request

__all__ = ["OllamaDLC", "ollama_chat", "list_ollama_models", "DEFAULT_BASE", "DEFAULT_MODEL"]

DEFAULT_BASE = "http://127.0.0.1:11434"
DEFAULT_MODEL = "deepseek-r1:8b-6g"


def list_ollama_models(base: str = DEFAULT_BASE, timeout: int = 5) -> list[str]:
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "ignore"))
        return [m.get("name", "") for m in data.get("models", [])]
    except Exception:  # noqa: BLE001
        return []


def ollama_chat(prompt: str, model: str = DEFAULT_MODEL, base: str = DEFAULT_BASE,
                num_predict: int = 64, timeout: int = 180,
                options: dict | None = None) -> str:
    """Ollama /api/chat（非流式）。"""
    opts = {"num_predict": int(num_predict)}
    if options:
        opts.update(options)
    body = json.dumps({"model": model, "stream": False,
                       "messages": [{"role": "user", "content": str(prompt)}],
                       "options": opts}).encode("utf-8")
    req = urllib.request.Request(base.rstrip("/") + "/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8", "ignore"))
    return str(data.get("message", {}).get("content", ""))


class OllamaDLC:
    """Ollama 模型 DLC：把本地 Ollama 模型（默认 deepseek-r1:8b-6g）挂成专家。"""

    def __init__(self, model: str = DEFAULT_MODEL, base: str = DEFAULT_BASE,
                 name: str = "ollama_r1",
                 keywords: tuple = ("解释", "为什么", "分析", "讲讲", "推理", "写一段"),
                 boost: float = 0.6, num_predict: int = 64, options: dict | None = None,
                 chat_fn=None):
        self.model = model
        self.base = base
        self.name = name
        self.keywords = tuple(keywords)
        self.boost = float(boost)
        self.num_predict = int(num_predict)
        self.options = dict(options or {})
        self._chat = chat_fn or ollama_chat

    def generate(self, prompt: str) -> str:
        try:
            return self._chat(prompt, model=self.model, base=self.base,
                              num_predict=self.num_predict, options=self.options)
        except TypeError:
            return self._chat(prompt)
        except Exception as e:  # noqa: BLE001
            return f"（Ollama DLC 调用失败：{e}）"

    def as_expert(self):
        from ..moe_master import CallableExpert
        return CallableExpert(self.name, "DLC · Ollama/" + self.model,
                              fn=self.generate, keyword=self.keywords,
                              boost=self.boost, output="text")

    def available(self) -> bool:
        return self.model in list_ollama_models(self.base)
