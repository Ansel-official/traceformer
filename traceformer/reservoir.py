"""Aero Apsis V1 —— 蓄水池（Param Reservoir）+ 可手把手教（TeachableCore）+ 自主规划（Planner）。

来源（Ansel）：
- 2026-12-28 21:15 QQ：第一个 MoE 模型名字定下来了叫 **Aero Apsis V1**（在 V2PRO 里）；
  “传统的预训练就是把权重和所有参数堆高楼，我们造一个蓄水池……把所有参数放在内存里面，放在存储里面，
   他本人的参数只需很小一个就等于前额叶和海马体，懂吗？他的主参数只需学习技能并做到极限，并且保留一些常识”
  路线：分点预训练 - 组合测试 - 分点加强（堆参数+配置存储）后训练 - 沙箱模拟学习自训练 - 能力考核
- 2026-12-29 12:17 QQ：「自我训练加强一下，从底层开始重构，做一个可以手把手教的，母模型晚一些，
  先把这个训练出来，让它可以自主规划，我要让它变得更强」

设计：
- SkillPack       一个技能包（小参数块 + 元信息），存在蓄水池里
- ParamReservoir  蓄水池：技能包的集中存储（内存 + 磁盘 JSON），按需检索/组合/强化
- TeachableCore   可手把手教的小核心（≈ 前额叶 + 海马体）：只记“任务→步骤→答案”的映射与少量常识
- AeroApsisV1     第一版组装体：小核心 + 蓄水池 + 专家席（TraceMoEMaster，可换）
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

__all__ = ["SkillPack", "ParamReservoir", "TeachSample", "TeachableCore", "AeroApsisV1"]


@dataclass
class SkillPack:
    """一个技能包：小参数块 + 元信息（存进蓄水池）。"""

    pack_id: str
    name: str
    domain: str = "general"
    tags: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)
    utility: float = 0.5
    uses: int = 0
    created: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SkillPack":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class ParamReservoir:
    """蓄水池：技能参数集中池（内存 + 可选磁盘持久化）。"""

    def __init__(self, path: Optional[str] = None):
        self._packs: Dict[str, SkillPack] = {}
        self.path = path
        if path and os.path.exists(path):
            self.load(path)

    # ---------- 基本存取 ----------
    def put(self, pack: SkillPack) -> SkillPack:
        old = self._packs.get(pack.pack_id)
        if old is not None:
            pack.uses = max(pack.uses, old.uses)
            pack.utility = max(pack.utility, old.utility)
        self._packs[pack.pack_id] = pack
        return pack

    def get(self, pack_id: str) -> Optional[SkillPack]:
        return self._packs.get(pack_id)

    def remove(self, pack_id: str) -> bool:
        return self._packs.pop(pack_id, None) is not None

    def __len__(self) -> int:
        return len(self._packs)

    def __contains__(self, pack_id: str) -> bool:
        return pack_id in self._packs

    # ---------- 检索 / 组合 / 强化 ----------
    @staticmethod
    def _tokens(text: str) -> set:
        return {t for t in re.split(r"[^0-9a-zA-Z\u4e00-\u9fff]+", str(text).lower()) if t}

    def search(self, query: str, k: int = 3) -> List[SkillPack]:
        """关键词/标签匹配，按“匹配度 + utility”排序。"""
        q = self._tokens(query)
        qs = str(query).lower()
        scored = []
        for p in self._packs.values():
            toks = set(p.tags) | self._tokens(p.name)
            overlap = len(q & toks) if q else 0
            if q and overlap == 0:  # 子串兜底：query 与 tag/name 互相包含也算命中
                for t in toks:
                    if t and (t in qs or qs in t):
                        overlap += 1
            score = overlap * 2.0 + p.utility
            if overlap > 0 or not q:
                scored.append((score, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:k]]

    def compose(self, pack_ids: List[str]) -> Dict[str, Any]:
        """把多个技能包的小参数合并成一份（后写覆盖前写）。"""
        out: Dict[str, Any] = {}
        for pid in pack_ids:
            p = self.get(pid)
            if p is not None:
                out.update(p.params)
        return out

    def reinforce(self, pack_id: str, reward: float) -> Optional[float]:
        """自训练：按结果好坏更新 utility（0~1 夹紧，指数滑动）。"""
        p = self.get(pack_id)
        if p is None:
            return None
        p.uses += 1
        r = max(0.0, min(1.0, float(reward)))
        p.utility = round(0.8 * p.utility + 0.2 * r, 4)
        return p.utility

    def stats(self) -> Dict[str, Any]:
        packs = list(self._packs.values())
        return {
            "n_packs": len(packs),
            "domains": sorted({p.domain for p in packs}),
            "total_params": sum(len(p.params) for p in packs),
            "avg_utility": round(sum(p.utility for p in packs) / len(packs), 4) if packs else 0.0,
        }

    # ---------- 持久化 ----------
    def save(self, path: Optional[str] = None) -> str:
        path = path or self.path
        if not path:
            raise ValueError("没有 path，无法保存蓄水池")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([p.to_dict() for p in self._packs.values()], fh, ensure_ascii=False, indent=1)
        self.path = path
        return path

    def load(self, path: Optional[str] = None) -> int:
        path = path or self.path
        if not path or not os.path.exists(path):
            return 0
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self._packs = {d["pack_id"]: SkillPack.from_dict(d) for d in data}
        self.path = path
        return len(self._packs)


@dataclass
class TeachSample:
    """一条手把手教的示范。"""

    task: str
    steps: List[str]
    answer: str
    domain: str = "general"


class TeachableCore:
    """可手把手教的小核心（≈ 前额叶 + 海马体）：

    - teach(task, answer, steps)  记一条示范
    - think(task)                 给出一条 thinking 链（拆题 → 找技能 → 决定）
    - plan(goal)                  自主规划：把目标拆成可执行步骤
    - solve(task)                 先查学的，再查蓄水池，最后交给专家席
    """

    def __init__(self, reservoir: Optional[ParamReservoir] = None):
        self.reservoir = reservoir if reservoir is not None else ParamReservoir()
        self.samples: List[TeachSample] = []
        self.rules: Dict[str, str] = {}

    # ---------- 手把手教 ----------
    @staticmethod
    def _key(task: str) -> str:
        return " ".join(str(task).lower().split())

    def teach(self, task: str, answer: str, steps: Optional[List[str]] = None,
              domain: str = "general") -> SkillPack:
        task = str(task)
        steps = list(steps or [])
        sample = TeachSample(task=task, steps=steps, answer=str(answer), domain=domain)
        self.samples.append(sample)
        key = self._key(task)
        self.rules[key] = str(answer)
        pack = SkillPack(
            pack_id="skill:" + key[:60],
            name="hand-" + task[:40],
            domain=domain,
            tags=sorted(self.reservoir._tokens(task)),
            params={"answer": str(answer), "steps": steps, "domain": domain},
            utility=0.6,
        )
        return self.reservoir.put(pack)

    # ---------- thinking 链 ----------
    def think(self, task: str) -> List[str]:
        task = str(task)
        chain = [f"① 拆题：{task[:60]}"]
        hits = self.reservoir.search(task, k=2)
        if hits:
            chain.append("② 找技能包：" + " / ".join(p.name for p in hits))
        else:
            chain.append("② 找技能包：蓄水池里没有 → 交给专家席")
        chain.append("③ 决定：先查手把手教过的映射，再查蓄水池，最后专家席兜底")
        return chain

    # ---------- 自主规划 ----------
    def plan(self, goal: str) -> List[str]:
        """自主规划：把目标拆成“看→查→做→验→记”五步，并挂上相关技能包。"""
        goal = str(goal)
        hits = self.reservoir.search(goal, k=2)
        steps = [
            f"目标：{goal}",
            "1. 理解 / 拆子问题",
            "2. 检索蓄水池（" + (", ".join(p.name for p in hits) if hits else "空") + "）",
            "3. 组合技能包并求解",
            "4. 验证答案",
            "5. 把结果写回蓄水池（自训练）",
        ]
        return steps

    # ---------- 求解 ----------
    def solve(self, task: str) -> Dict[str, Any]:
        task = str(task)
        key = self._key(task)
        chain = self.think(task)
        if key in self.rules:
            ans = self.rules[key]
            pack = self.reservoir.get("skill:" + key[:60])
            if pack is not None:
                self.reservoir.reinforce(pack.pack_id, 1.0)
            return {"answer": ans, "source": "taught", "steps": chain,
                    "pack_id": pack.pack_id if pack else None}
        # 蓄水池里按任务键直接命中（教过的/自训练写回的）
        direct = self.reservoir.get("skill:" + key[:60])
        if direct is not None and direct.params.get("answer"):
            self.reservoir.reinforce(direct.pack_id, 0.9)
            return {"answer": direct.params["answer"], "source": "taught",
                    "steps": chain, "pack_id": direct.pack_id}
        hits = self.reservoir.search(task, k=1)
        if hits:
            p = hits[0]
            if p.params.get("answer") and key in (" ".join(p.tags)):
                self.reservoir.reinforce(p.pack_id, 0.8)
                return {"answer": p.params["answer"], "source": "reservoir",
                        "steps": chain, "pack_id": p.pack_id}
        return {"answer": None, "source": "none", "steps": chain, "pack_id": None}


class AeroApsisV1:
    """Aero Apsis V1：可教小核心 + 蓄水池 + 专家席（TraceMoEMaster，可替换）。

    - teach(...)   手把手教（示范 → 规则 + 技能包）
    - plan(goal)   自主规划（输出步骤清单）
    - think(task)  thinking 链
    - solve(task)  先查学的，再交给专家席；命中后写回蓄水池（自训练闭环）
    """

    def __init__(self, reservoir_path: Optional[str] = None, master: Any = None):
        self.reservoir = ParamReservoir(path=reservoir_path)
        self.core = TeachableCore(reservoir=self.reservoir)
        self._master = master

    @property
    def master(self):
        if self._master is None:
            from .moe_master import TraceMoEMaster
            self._master = TraceMoEMaster()
        return self._master

    # 手把手教
    def teach(self, task: str, answer: str, steps: Optional[List[str]] = None,
              domain: str = "general") -> SkillPack:
        return self.core.teach(task, answer, steps=steps, domain=domain)

    # 自主规划 / thinking
    def plan(self, goal: str) -> List[str]:
        return self.core.plan(goal)

    def think(self, task: str) -> List[str]:
        return self.core.think(task)

    # 求解（教过的 → 专家席 → 写回）
    def solve(self, task: str) -> Dict[str, Any]:
        r = self.core.solve(task)
        if r["answer"] is not None:
            return r
        out = self.master.run(task)
        text = getattr(out, "text", str(out))
        experts = list(getattr(out, "experts", []) or [])
        r = {"answer": text, "source": "expert", "steps": r["steps"], "pack_id": None,
             "experts": experts, "blocked": bool(getattr(out, "blocked", False))}
        # 自训练闭环：这次解出来 → 当成一个技能包放进蓄水池（utility 初值 0.6）
        pack = SkillPack(pack_id="skill:" + self.core._key(task)[:60],
                         name="auto-" + str(task)[:40], domain=(experts[0] if experts else "general"),
                         tags=sorted(self.reservoir._tokens(task)),
                         params={"answer": text, "steps": [], "experts": experts},
                         utility=0.6)
        self.reservoir.put(pack)
        r["pack_id"] = pack.pack_id
        return r

    def update_master(self, master: Any) -> None:
        """模块化：专家席可换（换厂商/换模型都行）。"""
        self._master = master
