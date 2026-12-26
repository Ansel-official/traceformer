"""§6 网络层 / 版本化 + 全链路编排

手稿原文：
    6.1 风眼 V1.0 | ... 画面最多以 10FPS/帧计（最多 40W PX，2.0w tokens）
    6.2 风眼 V1.0.1 | 原生适配，兼容（最多 120S），解析后输出。

〔待确认〕§6 到底在讲"预算闸门"还是"前端渲染约束"（见 docs/00 问题 5）。
本文件采用**预算闸门**这一读法，并把它做成 Profile：
    V1.0   —— 只有 L1/L2，单点生成
    V1.0.1 —— 放开 L3/L4，支持多点并行，兼容 120 秒上下文窗口
同一个类、两个 profile 开关，不是两套代码。

编排顺序（对应 docs/01 的六段主线）：
    §1.1 ingest → §1.2/§2 policy → (§3 模型) → §4 guard → §5 archiver → §6 预算结算
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .bridge import DialogueBridge
from .archiver import ArchiveRecord, Archiver
from .config import TraceFormerConfig
from .guard import AtomicLock, GuardPipeline, Verdict
from .ingest import FeatureSet, RuleIngestor
from .modules.grid_memory import MemoryState
from .policy import CapacityLock, CapacityPlan, Intent, IntentRouter, TokenBudget


# --------------------------------------------------------------------------- #
# §6 版本 profile
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Profile:
    """把 V1.0 / V1.0.1 的差异做成行为开关。"""

    name: str
    allow_l3: bool = False
    allow_l4: bool = False
    multi_point_decode: bool = False
    max_context_seconds: float | None = None

    @property
    def allow_levels(self) -> tuple[str, ...]:
        lv = ["L1", "L2"]
        if self.allow_l3:
            lv.append("L3")
        if self.allow_l4:
            lv.append("L4")
        return tuple(lv)

    # ---- §6 风眼画面预算（手稿 6.1 / 6.2）----
    def vision_budget(self, seconds: float = 120.0, px_per_frame: int = 40_000,
                      tokens_per_frame: int = 160) -> dict:
        """§6 风眼：10FPS / 40W PX / 2.0w tokens；V1.0.1 再加 120S 上限。"""
        from .vision import FENGYAN
        sec = float(seconds)
        if self.max_context_seconds is not None:
            sec = min(sec, float(self.max_context_seconds))
        frames = int(min(sec * FENGYAN["fps"], FENGYAN["px"] // max(1, px_per_frame)))
        tokens = int(min(FENGYAN["tokens"], frames * tokens_per_frame))
        return {"fps": FENGYAN["fps"], "px_budget": FENGYAN["px"],
                "token_budget": FENGYAN["tokens"], "seconds": sec,
                "frames": frames, "tokens": tokens}


PROFILES = {
    "V1.0": Profile(name="V1.0", allow_l3=False, allow_l4=False,
                    multi_point_decode=False, max_context_seconds=None),
    "V1.0.1": Profile(name="V1.0.1", allow_l3=True, allow_l4=True,
                      multi_point_decode=True, max_context_seconds=120.0),
}


# --------------------------------------------------------------------------- #
# 一轮的结果
# --------------------------------------------------------------------------- #
@dataclass
class TurnResult:
    features: FeatureSet
    plan: CapacityPlan
    verdict: Verdict
    output: str = ""
    attempts: int = 1
    cost: dict = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.verdict.accepted


# --------------------------------------------------------------------------- #
# 运行时
# --------------------------------------------------------------------------- #
class TraceformerRuntime:
    """把六段串起来的总装线。不持有模型权重，只做策略与账本。"""

    def __init__(
        self,
        cfg: TraceFormerConfig,
        profile: str | Profile = "V1.0",
        ingestor: RuleIngestor | None = None,
        router: IntentRouter | None = None,
        guard: GuardPipeline | None = None,
        budget: TokenBudget | None = None,
        memory=None,
    ):
        self.cfg = cfg
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        # vocab_size 必须和模型对齐：ingest 生成的 id 会直接去查 GridMemory 的哈希表
        self.ingestor = ingestor or RuleIngestor(tag_dim=cfg.tag_dim, vocab_size=cfg.vocab_size)
        self.router = router or IntentRouter()
        self.guard = guard or GuardPipeline()
        self.budget = budget or TokenBudget(getattr(cfg, "token_budget", 8192))
        self.lock = CapacityLock(cfg, self.budget)
        self.memory = memory                 # 可选：GridMemory 实例
        self.archiver = Archiver(memory, cfg) if memory is not None else None
        # 子智能体（§5.1 智能体归档 / 专家介入）—— 走 AgentHub，便于以后换成真 Agent
        from .agents import default_hub
        self.hub = default_hub(self.archiver)
        self.turns = 0
        # 核心模块六：上下文接桥（对话跳转与状态快照）
        self.bridge = DialogueBridge()
        self.bridged = None

    # §6 风眼画面预算（profile 开关）
    def vision_budget(self, seconds: float = 120.0, px_per_frame: int = 40_000,
                      tokens_per_frame: int = 160) -> dict:
        return self.profile.vision_budget(seconds, px_per_frame, tokens_per_frame)

    # ------------------------------------------------------------------ #
    # 核心模块六：上下文接桥（快照 → JSON → L4 注入）
    # ------------------------------------------------------------------ #
    def should_snapshot(self, used_bytes: float, limit_bytes: float) -> bool:
        return self.bridge.should_snapshot(used_bytes, limit_bytes)

    def make_snapshot(self, turns, **kw):
        return self.bridge.build_snapshot(turns, **kw)

    def save_snapshot(self, path: str, turns, **kw):
        snap = self.make_snapshot(turns, **kw)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.bridge.to_json(snap))
        return snap

    def load_snapshot(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            snap = self.bridge.from_json(f.read())
        self.bridged = snap
        return snap

    def inject_snapshot(self, snapshot):
        snap = self.bridge.from_json(snapshot) if isinstance(snapshot, str) else snapshot
        self.bridged = snap
        return self.bridge.render_injection(snap)

    # ------------------------------------------------------------------ #
    # §1.1 + §1.2 + §2
    # ------------------------------------------------------------------ #
    def prepare(self, text: str, n_turns: int | None = None) -> tuple[FeatureSet, CapacityPlan]:
        self.turns = self.turns + 1 if n_turns is None else n_turns
        feats = self.ingestor.run_text(text, timestamp=self.turns)
        intent, reasons = self.router.classify(feats, self.turns)
        mode, mode_reasons = self.router.classify_mode(feats, intent, self.turns)

        plan = self.lock.decide(
            feats, intent, n_turns=self.turns, allow_levels=self.profile.allow_levels,
            mode=mode,
        )
        # §6 预算闸门做最后一道裁剪（D6：§6 给总量，§2 在总量内分配）
        used = sum(plan.quotas.values())
        levels, tag = self.budget.degrade(plan.levels, used)
        if levels != plan.levels:
            plan.levels = levels
            plan.quotas = self.budget.allocate(levels)
            plan.reasons["degraded"] = tag
        plan.reasons.update(reasons)
        plan.reasons.update(mode_reasons)
        # §3.2 的锚点（闭环 D1 预留位）
        plan.decode_anchors = [int(i) for i in feats.keyword_pos.nonzero().flatten()[:16]]
        return feats, plan

    # ------------------------------------------------------------------ #
    # §4
    # ------------------------------------------------------------------ #
    def check(self, output: str, features: FeatureSet, extra: dict | None = None) -> Verdict:
        ctx = {"required_keywords": features.keywords[:3], **(extra or {})}
        return self.guard.run(output, ctx)

    # ------------------------------------------------------------------ #
    # 全链路（§1 → §2 → §3(外部生成) → §4）
    # ------------------------------------------------------------------ #
    def run_turn(
        self,
        text: str,
        generate_fn,
        n_turns: int | None = None,
        max_repair: int = 2,
        extra_ctx: dict | None = None,
    ) -> TurnResult:
        """generate_fn(plan, ctx) -> str，由调用方注入（模型 / 桩函数都行）。

        repair 的回边（闭环 D3）：带上 patches 重新生成，最多 max_repair 次。
        block 不回边：直接落输出层，并且禁止入池。
        """
        feats, plan = self.prepare(text, n_turns)
        ctx = {"required_keywords": feats.keywords[:3], "plan": plan, **(extra_ctx or {})}

        output, verdict, attempts = "", Verdict(), 0
        for attempts in range(1, max_repair + 2):
            output = generate_fn(plan, ctx)
            verdict = self.check(output, feats, extra_ctx)
            if verdict.level != "repair":
                break
            ctx = {**ctx, "patches": verdict.patches}

        cost = {
            "budget": self.budget.total,
            "allocated": plan.quotas,
            "levels": list(plan.levels),
            "attempts": attempts,
            "intent": plan.intent.value,
            "mode": plan.mode.value,
        }
        return TurnResult(features=feats, plan=plan, verdict=verdict,
                          output=output, attempts=attempts, cost=cost)

    # ------------------------------------------------------------------ #
    # §5 + §4.2 原子锁
    # ------------------------------------------------------------------ #
    def commit(
        self,
        state: MemoryState,
        hidden: torch.Tensor,
        result: TurnResult,
        consolidate: bool = False,
        intent: Intent | None = None,
    ) -> ArchiveRecord | None:
        """把一轮的产物入池。整个过程在原子锁内（闭环 D4）。"""
        if self.archiver is None:
            raise RuntimeError("runtime 未绑定 memory，无法归档")
        if not result.accepted:
            return None  # block 的产物永不入池（D11）

        feats = result.features
        tag = feats.summary_tag(self.cfg.tag_dim, timestamp=self.turns)
        tag = tag.to(hidden.device)          # 模型在 CUDA 上时 tag 默认在 CPU，必须搬过去
        tag_hint = tag.unsqueeze(0).expand(hidden.shape[0], -1)

        with AtomicLock() as lock:
            res = self.hub.call("archiver", {
                "state": state, "hidden": hidden, "keywords": feats.keywords,
                "tag_hint": tag_hint, "verdict": result.verdict,
                "timestamp": self.turns,
            })
            rec = res.output if res.ok else None
            lock.result = result.verdict

        if consolidate and "L4" in getattr(result.plan, "write_levels", ("L4",)):
            # §2 分水岭：只有本轮允许写 L4 时才做 L4 沉淀（锁容时只写 L2）
            # 不传的话会退回冻住的压缩器（等于存了个随机投影）。
            ids = feats.ids.to(hidden.device).unsqueeze(0).expand(hidden.shape[0], -1)
            self.hub.call("consolidator", {
                "state": state, "hidden": hidden, "keywords": feats.keywords,
                "intent": (intent or result.plan.intent).value,
                "verdict": result.verdict, "n_turns": self.turns,
                "seg_ids": ids,
                "owner": torch.full((hidden.shape[0],), 100, device=hidden.device,
                                    dtype=torch.long),
            })
        return rec
