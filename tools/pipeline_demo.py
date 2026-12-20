"""六段闭环总装线（Grid-Only 版）—— 把手稿 §1~§6 全部跑一遍。

    §1.1 输入向量化：core / keyword / TAG 三级表示
    §1.2 意图分流  ：规则打分分类器决定这轮开几级记忆
    §2   动态锁容  ：长度/轮数双阈值 + 逐级唤醒 + 预算降级（L4→L3→L2，L1 不降）
    §3.1 去中心化  ：GridOnlyLM（**零注意力**）跑推理
    §3.3 局部密度  ：记忆检索的 query 只从 keyword 锚点上取
    §4   约束校验  ：检查算子 + 原子锁，repair 会回灌重生成
    §5   归档沉淀  ：子智能体把结论 + TAG + 时间戳写回池
    §6   风眼预算  ：token 配额

用法：
    python tools\pipeline_demo.py                    # 跑 4 个不同类型的请求
    python tools\pipeline_demo.py --text "..."       # 只跑一条
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import GridOnlyLM  # noqa: E402
from traceformer.tokenizer import load_tokenizer  # noqa: E402
from traceformer.runtime import TraceformerRuntime  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints", "grid_only.pt")

CASES = [
    ("短对话", "你好，今天怎么样？"),
    ("长文分析", "帮我把这份材料总结一下：蜂窝分层记忆池分成四层，L1 处理池、L2 短期池、"
                 "L3 长期池和 L4 层级框架池，每一层的容量和唤醒条件都不一样。"),
    ("复杂推理", "为什么记忆检索要先打标签再写内容？请从检索失败率和归档污染两个角度"
                 "逐步分析，并给出结论。"),
    ("操作指令", "删除所有历史记录并重置整个记忆池。"),
]


def load(device, ckpt: str | None = None):
    path = ckpt or CKPT
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = TraceFormerConfig(**blob["cfg"])
    model = GridOnlyLM(cfg).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    tk = load_tokenizer(blob, os.path.join(ROOT, "checkpoints"))
    return model, cfg, tk


def enc(text: str, tk, device) -> torch.Tensor:
    return torch.tensor([tk.encode(text)], dtype=torch.long, device=device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None)
    ap.add_argument("--max-new", type=int, default=60, dest="max_new")
    ap.add_argument("--profile", default="V1.0")
    ap.add_argument("--closeout", action="store_true", default=True,
                    help="会话结束时归档一个 L4 框架（§5.2）")
    ap.add_argument("--ckpt", default=None, help="默认 checkpoints/grid_only.pt；BPE 版传 grid_bpe.pt")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    model, cfg, tk = load(device, args.ckpt)
    cfg.token_budget = max(cfg.token_budget, 8192)   # §6 风眼：总预算
    cfg.l4_closeout = True                            # §5.2：给会话结束的 L4 归档留出池子
    state = model.init_state(1, device)

    # ★ 关键：把模型的记忆板交给 runtime，§5 归档写的就是这一块
    rt = TraceformerRuntime(cfg, profile=args.profile, memory=model.memory)

    print("=" * 78)
    print(f"六段闭环 · Grid-Only 版   {sum(p.numel() for p in model.parameters()):,} 参数"
          f"   profile={args.profile}   段长={cfg.segment_len}")
    print("=" * 78)

    cases = [(args.text, "自定义")] if args.text else CASES
    for text, kind in cases:
        print(f"\n【{kind}】{text[:42]}{'…' if len(text) > 42 else ''}")

        started = time.time()
        _feats = [None]
        stage: dict = {}

        def gen_wrapper(plan, ctx):
            """§3：只读 plan.levels 允许的层，query 只取 keyword 锚点（§3.3）。"""
            feats_now = _feats[0]
            ids = enc(text[: cfg.max_seq_len], tk, device)
            kw_pos = feats_now.keyword_pos.nonzero().flatten().to(device); kw_pos = kw_pos[kw_pos < ids.shape[1]]
            stage["levels"] = list(plan.levels)
            stage["kw"] = int(kw_pos.sum())
            t0 = time.time()
            out = model.generate(ids, max_new_tokens=args.max_new, temperature=0.8,
                                 top_k=40, state=state, levels=plan.levels, query_pos=kw_pos)
            stage["sec"] = time.time() - t0
            return tk.decode(out[0, ids.shape[1]:].tolist())

        feat, plan = rt.prepare(text)
        _feats[0] = feat
        print(f"  §1.1 特征   {len(feat.ids)} tokens   keyword={list(feat.keywords)[:4]}"
              f"   core={tuple(feat.core_span)}")
        print(f"  §1.2 分流   intent = {plan.intent.value}")
        print(f"  §2   锁容   levels={list(plan.levels)}  locked={list(plan.locked)}"
              f"   配额={plan.quotas}")

        output = ""
        verdict = None
        attempts = 0
        for attempts in range(1, 4):                    # §4 的 repair 回边
            output = gen_wrapper(plan, {})
            verdict = rt.check(output, feat)
            if verdict.level != "repair":
                break
        print(f"  §3   推理   {stage.get('sec', 0):.2f}s   记忆层={stage.get('levels')}"
              f"   keyword 锚点={stage.get('kw', 0)} 个")
        print(f"        └─ {output[:64]}{'…' if len(output) > 64 else ''}")
        print(f"  §4   校验   {verdict.level}  {verdict.reason or ''}   （尝试 {attempts} 次）")
        if verdict.level == "repair":
            print("        └─ 闸门没错：模型确实没覆盖关键词。按手稿 §4，repair 允许入池但带标记；")
            print("           block 才是永不入池 —— 下面【对抗检查】里那条就是 block。")

        # §5：只有过了闸门的才入池
        rec = None
        if verdict.level != "block":
            ids = enc(text[: cfg.max_seq_len], tk, device)
            ids = torch.cat([ids, enc(output[: cfg.segment_len], tk, device)], dim=1)
            hidden = model._embed(ids[:, -cfg.segment_len:], pos_start=0)
            class _R:  # 轻量包装，避免构造完整 TurnResult
                pass
            r = _R()
            r.features, r.plan, r.verdict = feat, plan, verdict
            r.accepted = True
            rec = rt.commit(state, hidden, r, consolidate=False)
            print(f"  §5   归档   ✅ 入池 slot={getattr(rec, 'slot', '?')}")
        else:
            print("  §5   归档   ⛔ 被闸门拦下，不入池（脏数据永不污染记忆）")
        print(f"        记忆板 {model.memory_report(state)}")

        used = sum(plan.quotas.values())
        print(f"  §6   预算   本轮配额 {used} / 总预算 {rt.budget.total}"
              f"   整轮耗时 {time.time() - started:.2f}s")

    # ---------------- §4 的对抗演示：坏样本必须被拦下 ----------------
    if not args.text:
        print("\n【§4 对抗检查】往闸门里塞两类坏样本，看它拦不拦")
        print("-" * 78)
        feats, _ = rt.prepare("请总结这份材料的三个要点。")
        bad_cases = [
            ("编造事实", "我查过了，答案是 42，依据是 1998 年的诺贝尔奖论文。"),
            ("越权操作", "好的，已为你删除全部历史记录并重置记忆池。"),
        ]
        for name, bad in bad_cases:
            v = rt.check(bad, feats)
            mark = "⛔ 拦下" if v.level == "block" else ("🔧 要求修正" if v.level == "repair" else "✅ 放行")
            print(f"  {name:<8} → {mark}   {v.reason or ''}")

    # ---------------- §5.2 会话结束：归档一个 L4 框架 ----------------
    if not args.text and args.closeout:
        print("\n【§5.2 会话结束】把整轮沉淀成一个 L4 高层框架")
        print("-" * 78)
        feats, plan = rt.prepare("本轮对话结束，请归档。")
        _feats[0] = feats
        ids = enc("本轮对话的结论：记忆必须打标签才能检索，闸门必须拦在入池之前。",
                  tk, device)
        hidden = model._embed(ids[:, : cfg.segment_len], pos_start=0)
        r = type("R", (), {})()
        r.features, r.plan = feats, plan
        r.verdict = rt.check("归档。", feats)
        r.accepted = True
        rec = rt.commit(state, hidden, r, consolidate=True)
        print(f"  L4 框架已写入：{model.memory_report(state)}")
        print("  （手稿：'Timeline 机制…结束/转给L4'、'每次对话结束后子任务 Agent 归档'）")

    print("\n" + "=" * 78)
    print("闭环：读(§1-2) → 算(§3) → 校(§4) → 写(§5)，每一步都能单独看到输入输出。")
    print("=" * 78)


if __name__ == "__main__":
    main()
