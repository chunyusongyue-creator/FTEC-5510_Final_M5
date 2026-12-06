"""
test_fusion.py — M4 v1.1 §8.2 融合决策表验收

只测 fuse()：Agent 的结论如何叠加到 REVIEW_AGENT 上。
核心断言（都是 M4 明文的禁止事项，违反就算验收失败）：
  · Agent 永远不能产生 DECLINE（原则二）
  · Agent = inconclusive 不得 PASS（§8.3）
  · supports_pass 必须有 E2/E3 + 结构化排除性证据（§8.2）
  · 失败 / 超时 -> REVIEW_HUMAN（原则三）
  · confidence 不参与判定（§8.3）

运行：python test_fusion.py
"""
from __future__ import annotations

import sys

from router import RouterConfig, State, fuse, route

CFG = RouterConfig(t_low=0.07, t_high=1.0)


def gray():
    """一笔稳定落在灰区的交易。"""
    d = route(dict(total_score=0, p=0.30), CFG)
    assert d.state is State.REVIEW_AGENT, d.state
    return d


def out(verdict, strength=None, excl=(), **kw):
    o = dict(verdict=verdict, strength=strength, exclusion_evidence=list(excl),
             evidence=kw.pop("evidence", [{"family": "payee", "field": "x", "value": 1}]),
             confidence=kw.pop("confidence", 0.5), tool_calls=kw.pop("tool_calls", ["beneficiary_history"]),
             early_exit_reason=kw.pop("early_exit_reason", "evidence_sufficient"))
    o.update(kw)
    return o


CASES = [
    ("F1  supports_pass + E2 + 有排除性证据 -> PASS",
     out("supports_pass", "E2", [{"type": "established_payee", "field": "beneficiary_age_days", "value": 400}]),
     State.PASS),
    ("F2  supports_pass + E3 + 有排除性证据 -> PASS",
     out("supports_pass", "E3", [{"type": "network_retry", "field": "retry_count", "value": 1}]),
     State.PASS),
    ("F3  supports_pass + E2 但无排除性证据 -> REVIEW_HUMAN（不得仅凭'认为正常'放行）",
     out("supports_pass", "E2", []), State.REVIEW_HUMAN),
    ("F4  supports_pass + E1（证据不足）-> REVIEW_HUMAN",
     out("supports_pass", "E1", [{"type": "x", "field": "y", "value": 1}]), State.REVIEW_HUMAN),
    ("F5  supports_decline + E3 -> REVIEW_HUMAN（绝不自动 DECLINE，原则二）",
     out("supports_decline", "E3"), State.REVIEW_HUMAN),
    ("F6  supports_decline + E2 -> REVIEW_HUMAN（证据不足以支撑升级）",
     out("supports_decline", "E2"), State.REVIEW_HUMAN),
    ("F7  inconclusive -> REVIEW_HUMAN（不得因'查不出'而 PASS）",
     out("inconclusive", "E0"), State.REVIEW_HUMAN),
    ("F8  failed（超时/工具失败）-> REVIEW_HUMAN",
     out("failed", None), State.REVIEW_HUMAN),
    ("F9  agent_output=None（未调用/超时）-> REVIEW_HUMAN", None, State.REVIEW_HUMAN),
    ("F10 confidence=0.99 但 verdict=inconclusive -> 仍 REVIEW_HUMAN（confidence 不当概率）",
     out("inconclusive", "E0", confidence=0.99), State.REVIEW_HUMAN),
]


def main():
    print("=" * 84)
    print("融合决策表验收（M4 v1.1 §8.2 / §8.3）")
    print("=" * 84)
    fails = 0

    # 非灰区状态不得被 agent 改写
    for tag, row in [("规则命中", dict(total_score=30, p=0.30)),
                     ("缺失", dict(missing_key_fields=True, p=0.30)),
                     ("快路径", dict(total_score=0, p=0.001)),
                     ("shadow 控制", dict(total_score=0, p=0.30, account_blocked=True))]:
        d0 = route(row, CFG)
        d1 = fuse(d0, out("supports_pass", "E3", [{"type": "x", "field": "y", "value": 1}]))
        ok = d0.state is d1.state
        fails += 0 if ok else 1
        print(f"  {'✅' if ok else '❌'} G  非灰区（{tag}）不被 Agent 改写{'':<32} -> {d1.state.value}")

    for name, agent_out, expect in CASES:
        d = fuse(gray(), agent_out)
        ok = d.state is expect
        fails += 0 if ok else 1
        print(f"  {'✅' if ok else '❌'} {name:70s} -> {d.state.value:13s} ({d.reason})")
        if not ok:
            print(f"      期望 {expect.value}，实际 {d.state.value}")

    print("-" * 84)
    if fails:
        print(f"验收失败 ❌  {fails} 条")
        sys.exit(1)
    print(f"全部通过 ✅  {len(CASES) + 4} 条用例")
    print("\n关键不变量：Agent 只能把灰区推向 PASS(需 E2/E3+排除性证据) 或 REVIEW_HUMAN；")
    print("它会**扩大**人工队列也可能**缩小**它，但永远不会产生 DECLINE。")


if __name__ == "__main__":
    main()
