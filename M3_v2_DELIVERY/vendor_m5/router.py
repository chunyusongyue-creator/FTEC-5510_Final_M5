"""
router.py — 路由与融合的**唯一实现**（M3 → M5 的交付契约）

逐字实现 M4《Decision & Governance Policy v1.1》：
  · §3.4.1  两态互斥路由（六步，命中即停）
  · §8.2    融合决策表
  · §6.3/§6.4  首轮固定 T_high = 1.0（不启用高风险政策路径）
  · §7.7    Agent 结构化输出契约
  · §6.5    审计字段

M5 请**直接 import 本模块**，不要另写一份路由逻辑；否则两份实现会漂移，
W7 冻结时无法解释"为什么同一笔交易在不同模块里结论不同"。

    from router import RouterConfig, route, fuse, State

约定：
  · 本模块不读标签、不读上下文快照之外的信息、不做任何概率加权。
  · Agent 的 confidence **不是概率**，只用于排序，不参与判定（§8.3）。
  · Agent 永远不能产生 DECLINE（§3.2 原则二）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence


class State(str, Enum):
    PASS = "PASS"
    REVIEW_AGENT = "REVIEW_AGENT"
    REVIEW_HUMAN = "REVIEW_HUMAN"
    DECLINE = "DECLINE"


class Verdict(str, Enum):
    SUPPORTS_PASS = "supports_pass"
    INCONCLUSIVE = "inconclusive"
    SUPPORTS_DECLINE = "supports_decline"
    FAILED = "failed"                     # 超时 / 工具失败 / 模型不可用


STRENGTH_RANK = {"E0": 0, "E1": 1, "E2": 2, "E3": 3}

CANDIDATE_CONTROLS: tuple[str, ...] = (
    "account_blocked",
    "confirmed_fraud_list_match",
    "sanctions_match",
)


# --------------------------------------------------------------------- 配置
@dataclass(frozen=True)
class RouterConfig:
    t_low: float
    t_high: float = 1.0                    # M4 v1.1 §6.3/§6.4：首轮固定
    rule_threshold: int = 30               # Rule Policy v1.2
    approved_controls: tuple[str, ...] = ()  # 首轮为空（§4.3）
    candidate_controls: tuple[str, ...] = CANDIDATE_CONTROLS

    def __post_init__(self):
        if not (0.0 <= self.t_low <= self.t_high <= 1.0):
            raise ValueError(f"阈值不合法: T_low={self.t_low}, T_high={self.t_high}")


# --------------------------------------------------------------------- 输出
@dataclass
class Decision:
    state: State
    step: str                              # 1a/1b/2/3/4/5/6
    reason: str                            # 机器可读
    audit: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        """按 M4 §6.5 审计字段输出。"""
        return dict(decision_state=self.state.value, route_step=self.step,
                    route_reason=self.reason, **self.audit)


# --------------------------------------------------------------------- 路由
def route(row: dict[str, Any], cfg: RouterConfig) -> Decision:
    """M4 §3.4.1 两态互斥路由。row 需要的键：
        p                    校准后概率
        total_score          规则总分（int）
        missing_key_fields   关键字段缺失（bool）
        cold_start           画像冷启动（bool）
        以及候选控制字段（bool，缺省视为 False）
    """
    p = float(row.get("p", 0.0))
    score = int(row.get("total_score", 0))

    # 1a 已批准 Hard Control -> DECLINE
    for c in cfg.approved_controls:
        if row.get(c) is True:
            return Decision(State.DECLINE, "1a", f"hard_control:{c}",
                            dict(control_id=c, matched_entity=row.get("matched_entity")))

    # 1b 候选但未批准 -> REVIEW_HUMAN（shadow，绝不 PASS、不得 DECLINE）
    for c in cfg.candidate_controls:
        if c not in cfg.approved_controls and row.get(c) is True:
            return Decision(State.REVIEW_HUMAN, "1b", f"shadow_control:{c}", dict(shadow_control=c))

    # 2 关键字段缺失 / 冷启动
    if row.get("missing_key_fields") or row.get("cold_start"):
        return Decision(State.REVIEW_HUMAN, "2", "missing_or_cold_start")

    # 3 规则命中
    if score >= cfg.rule_threshold:
        return Decision(State.REVIEW_HUMAN, "3", "rule_hit", dict(rule_score=score))

    # 4 灰区 -> Agent
    if cfg.t_low <= p <= cfg.t_high:
        return Decision(State.REVIEW_AGENT, "4", "gray_zone",
                        dict(ml_prob_calibrated=p, t_low=cfg.t_low, t_high=cfg.t_high))

    # 5 模型判高风险（首轮 T_high=1.0 时不触发）
    if p > cfg.t_high:
        return Decision(State.REVIEW_HUMAN, "5", "model_high", dict(ml_prob_calibrated=p))

    # 6 快路径
    return Decision(State.PASS, "6", "fast_path", dict(ml_prob_calibrated=p))


# --------------------------------------------------------------------- 融合
def _strength_ok(strength: str | None, minimum: str) -> bool:
    return STRENGTH_RANK.get(str(strength), -1) >= STRENGTH_RANK[minimum]


def fuse(dec: Decision, agent_output: dict[str, Any] | None) -> Decision:
    """M4 §8.2 融合决策表。只对 REVIEW_AGENT 生效，其余状态原样返回。

    agent_output 按 §7.7：verdict / evidence[] / strength / confidence /
    exclusion_evidence[] / steps_used / tool_calls / early_exit_reason / missing_fields[]
    """
    if dec.state is not State.REVIEW_AGENT:
        return dec                       # 规则命中/缺失/高风险路径不进入 Agent

    if agent_output is None:             # 超时 / 工具失败 / 未调用
        return Decision(State.REVIEW_HUMAN, dec.step, "agent_unavailable", dict(dec.audit))

    verdict = agent_output.get("verdict", Verdict.INCONCLUSIVE)
    strength = agent_output.get("strength")
    excl = agent_output.get("exclusion_evidence") or []
    audit = dict(dec.audit)
    audit.update(agent_conclusion=_v(verdict), agent_strength=strength,
                 agent_tools_called=agent_output.get("tool_calls"),
                 agent_early_exit_reason=agent_output.get("early_exit_reason"))

    # 失败 / 无法定论 -> 人工（不得因"查不出"而 PASS，§8.3）
    if _v(verdict) in (Verdict.FAILED.value, Verdict.INCONCLUSIVE.value):
        return Decision(State.REVIEW_HUMAN, dec.step, "agent_inconclusive_or_failed", audit)

    # supports_decline + E3 -> REVIEW_HUMAN（绝不自动 DECLINE，§3.2 原则二）
    if _v(verdict) == Verdict.SUPPORTS_DECLINE.value:
        if _strength_ok(strength, "E3"):
            return Decision(State.REVIEW_HUMAN, dec.step, "agent_supports_decline_E3", audit)
        return Decision(State.REVIEW_HUMAN, dec.step, "agent_supports_decline_insufficient", audit)

    # supports_pass：必须 E2/E3 且存在结构化排除性证据，否则维持人工
    if _v(verdict) == Verdict.SUPPORTS_PASS.value:
        if _strength_ok(strength, "E2") and len(excl) > 0:
            return Decision(State.PASS, dec.step, "agent_excludes", audit)
        return Decision(State.REVIEW_HUMAN, dec.step, "pass_without_exclusionary_evidence", audit)

    return Decision(State.REVIEW_HUMAN, dec.step, "agent_unknown_verdict", audit)


def _v(verdict: Any) -> str:
    return verdict.value if isinstance(verdict, Enum) else str(verdict)


# --------------------------------------------------------------------- 批量
def run_batch(rows: Iterable[dict[str, Any]], cfg: RouterConfig,
              agent: Any = None) -> list[Decision]:
    """对一批交易跑路由；agent 传入时（callable(row) -> output|None）对灰区调用。"""
    out = []
    for row in rows:
        d = route(row, cfg)
        if d.state is State.REVIEW_AGENT and agent is not None:
            d = fuse(d, agent(row))
        out.append(d)
    return out


def summarize(decisions: Sequence[Decision], y_true: Sequence[int]) -> dict[str, float]:
    """按 M4 §3.4.2 输出两态指标（Recall/FPR 以被拦截 = 非 PASS 计）。"""
    n = len(decisions)
    st = [d.state for d in decisions]
    agent = sum(1 for s in st if s is State.REVIEW_AGENT)
    human = sum(1 for s in st if s is State.REVIEW_HUMAN)
    decline = sum(1 for s in st if s is State.DECLINE)
    fast = sum(1 for s in st if s is State.PASS)
    flagged = [s is not State.PASS for s in st]
    pos = [i for i, t in enumerate(y_true) if t == 1]
    neg = [i for i, t in enumerate(y_true) if t == 0]
    recall = (sum(flagged[i] for i in pos) / len(pos)) if pos else 0.0
    fpr = (sum(flagged[i] for i in neg) / len(neg)) if neg else 0.0
    return dict(n=n, agent_rate=round(agent / n, 4), human_rate=round(human / n, 4),
                decline_rate=round(decline / n, 4), fast_rate=round(fast / n, 4),
                recall=round(recall, 4), fpr=round(fpr, 4))
