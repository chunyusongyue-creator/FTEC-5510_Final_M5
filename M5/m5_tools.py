"""M5 受限调查工具层。不得访问标签、未来数据或任意文件/网络。

正式环境通过 `ToolRegistry(handlers=...)` 注入成员 1 的只读快照查询；
本文件默认的 Snapshot handler 仅用于给定交易的已冻结上下文。
五个默认工具对应交接说明中的必需查询类别；额外 time/cross-border
可以由 M4 审核后再显式注入，默认不开启。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter_ns
from typing import Any, Callable, Mapping
import json
import math

DEFAULT_TOOLS = (
    'recent_transactions', 'beneficiary_history', 'device_history',
    'velocity', 'amount_deviation',
)
# Optional independent-verification tools. They are disabled in C1/E1-only mode.
VERIFICATION_TOOLS = (
    'get_device_auth_evidence', 'get_beneficiary_verification',
    'get_customer_confirmation',
)
ALL_TOOLS = DEFAULT_TOOLS + VERIFICATION_TOOLS
RANKS = {'E0': 0, 'E1': 1, 'E2': 2, 'E3': 3}
LABEL_KEYS = {'label', 'y_true', 'is_fraud', 'is_fraud_synthetic',
              'training_label', 'fraud_label', 'ground_truth', 'truth_for_audit_only',
              'truth_for_evaluation', 'scenario_for_audit_only',
              'target', 'split', 'scenario_source'}
# 未来时点/Enriched 字段也不得通过任何工具值泄漏给模型。
FORBIDDEN_VALUE_KEYS = LABEL_KEYS | {
    'p_bplus', 'customer_warning_response', 'customer_contact_context',
    'fraud_mechanism', 'enriched_context',
}
TOOL_DESCRIPTIONS = {
    'recent_transactions': 'Recent same-account events before the initial decision time; E1 history only.',
    'beneficiary_history': 'Beneficiary record and prior payee events as of the decision cutoff; E1 only.',
    'device_history': 'Device record and prior authentication events as of the decision cutoff; E1 only.',
    'velocity': 'Observed prior 1h/24h payment counts and sums; E1 only.',
    'amount_deviation': 'Current amount versus prior observed payments and account-opening reference; E1 only.',
    'get_device_auth_evidence': 'Synthetic independent device-authentication record at the decision cutoff; declared E2/E3 is a candidate only, not M4-approved.',
    'get_beneficiary_verification': 'Synthetic beneficiary/account-holder verification at the decision cutoff; expired/mismatched records are ineligible.',
    'get_customer_confirmation': 'Synthetic transaction-specific customer confirmation; account login is not a transaction confirmation and confirmation does not rule out coercion.',
}
# 交给 Agent/Pipeline 的输入白名单：标签、B+ 未来概率和其他评估字段不进入调查对象。
AGENT_INPUT_KEYS = (
    'transaction_id', 'amount', 'currency', 'transaction_type', 'device_id',
    'beneficiary_id', 'timestamp', 'country', 'p', 'total_score',
    'missing_key_fields', 'cold_start', 'evidence_context',
)


class ToolError(RuntimeError):
    pass


def _safe_value(value: Any) -> Any:
    """只允许 JSON 标量/集合；消除 numpy 标量等非确定性序列化问题。"""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _safe_value(v) for k, v in value.items()
                if str(k).lower() not in FORBIDDEN_VALUE_KEYS}
    if isinstance(value, (list, tuple)):
        return [_safe_value(v) for v in value[:100]]
    return str(value)


@dataclass
class ToolObservation:
    name: str
    data: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    exclusions: list[dict[str, Any]] = field(default_factory=list)
    high_priority: bool = False
    latency_ms: float = 0.0
    missing: bool = False
    # Optional independent-verification metadata; empty for the original five tools.
    verification_records: list[dict[str, Any]] = field(default_factory=list)
    verification_conflict: bool = False
    verification_policy: str = 'off'
    simulated_m4_approval: bool = False

    def to_prompt(self) -> dict[str, Any]:
        return {'tool': self.name, 'data': self.data, 'evidence': self.evidence,
                'exclusions': self.exclusions, 'high_priority': self.high_priority,
                'missing': self.missing,
                'verification_records': self.verification_records,
                'verification_conflict': self.verification_conflict,
                'verification_policy': self.verification_policy,
                'simulated_m4_approval': self.simulated_m4_approval}


Handler = Callable[[Mapping[str, Any]], Mapping[str, Any] | ToolObservation | None]


class ToolRegistry:
    """固定白名单、只读、记录每次调用。handlers 不得读取 Ground Truth。

    ``allowed_tools`` 默认是原有五个 E1 工具；C2 实验才显式加入三个核验工具。
    ``policy`` 只控制 M5 适配层如何解释核验记录，不改变 M4 fuse。
    """
    def __init__(self, handlers: Mapping[str, Handler] | None = None,
                 allowed_tools: tuple[str, ...] | None = None,
                 policy: str = 'off'):
        self.handlers = dict(handlers or {})
        self.allowed_tools = tuple(allowed_tools or DEFAULT_TOOLS)
        self.policy = policy
        unknown = set(self.handlers) - set(ALL_TOOLS)
        if unknown:
            raise ValueError(f'工具未在 M5 白名单内: {sorted(unknown)}')
        unknown_allowed = set(self.allowed_tools) - set(ALL_TOOLS)
        if unknown_allowed:
            raise ValueError(f'allowed_tools 未在 M5 白名单内: {sorted(unknown_allowed)}')
        if policy not in ('off', 'observe', 'simulated_m4_approved'):
            raise ValueError('verification policy must be off/observe/simulated_m4_approved')

    @property
    def names(self) -> tuple[str, ...]:
        return self.allowed_tools

    def run(self, tool: str, context: Mapping[str, Any]) -> ToolObservation:
        if tool not in self.allowed_tools:
            raise ToolError(f'未获授权的工具: {tool}')
        start = perf_counter_ns()
        try:
            raw = (self.handlers[tool](context) if tool in self.handlers
                   else self._snapshot(tool, context))
            if raw is None:
                raw = {}
            if isinstance(raw, ToolObservation):
                raw.latency_ms = round((perf_counter_ns() - start) / 1e6, 3)
                return raw
            if not isinstance(raw, Mapping):
                raise ToolError(f'{tool}: 工具返回不是对象')
            if raw.get('error'):
                raise ToolError(f'{tool}: {raw["error"]}')
            return self._normalize(tool, raw, (perf_counter_ns() - start) / 1e6)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f'{tool}: {type(exc).__name__}: {exc}') from exc

    @staticmethod
    def _snapshot(tool: str, context: Mapping[str, Any]) -> Mapping[str, Any]:
        snapshots = context.get('tools') or {}
        if not isinstance(snapshots, Mapping):
            raise ToolError('context.tools 必须为对象')
        return snapshots.get(tool, {})

    @staticmethod
    def _normalize(tool: str, raw: Mapping[str, Any], latency: float) -> ToolObservation:
        # 如果没有 provenance + verified 明确声明，只能视为 E1，不能将其升级为 E2/E3。
        # 不自动创建排除性证据：排除必须来自上游已核验快照。
        source = str(raw.get('source', 'snapshot_unverified'))
        observed_at = str(raw.get('observed_at', 'unknown'))
        try:
            datetime.fromisoformat(observed_at.replace('Z', '+00:00'))
            valid_observation_time = True
        except ValueError:
            valid_observation_time = False
        verified = (raw.get('verified') is True
                    and source not in ('', 'snapshot_unverified', 'unknown')
                    and valid_observation_time)
        strength = str(raw.get('strength', 'E1')) if verified else 'E1'
        if strength not in RANKS:
            strength = 'E1'
        values = raw.get('data', {})
        if not isinstance(values, Mapping):
            raise ToolError(f'{tool}: data 必须为对象')
        clean = _safe_value(dict(values))
        evidence = []
        for field_name, value in clean.items():
            if field_name.startswith('_'):
                continue
            evidence.append({
                'id': f'{tool}.{field_name}', 'family': tool, 'field': field_name,
                'value': value, 'source_tool': tool, 'source': source,
                'observed_at': observed_at, 'verified': verified,
                'strength': strength,
            })
        exclusion = []
        declared = raw.get('exclusions', [])
        if not isinstance(declared, list):
            raise ToolError(f'{tool}: exclusions 必须为列表')
        for item in declared:
            if not verified or not isinstance(item, Mapping):
                continue
            fld = item.get('field')
            typ = item.get('type')
            if (isinstance(fld, str) and fld in clean and
                isinstance(typ, str) and typ.strip() and
                clean[fld] == _safe_value(item.get('value'))):
                exclusion.append({
                    'id': f'{tool}.exclude.{len(exclusion)}', 'type': typ,
                    'field': fld, 'value': clean[fld], 'source_tool': tool,
                    'observed_at': observed_at, 'verified': True,
                })
        return ToolObservation(
            name=tool, data=clean, evidence=evidence, exclusions=exclusion,
            high_priority=(verified and raw.get('high_priority') is True),
            latency_ms=round(latency, 3), missing=not bool(clean),
        )


def parse_context(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if value is None or value == '':
        return {}
    if isinstance(value, str):
        result = json.loads(value)
        if isinstance(result, dict):
            return result
    raise ValueError('evidence_context 必须是 JSON 对象')


def public_transaction(row: Mapping[str, Any]) -> dict[str, Any]:
    """禁止标签和评估字段进入 LLM。其余仅使用显式允许的初始特征。"""
    permitted = tuple(k for k in AGENT_INPUT_KEYS if k != 'evidence_context')
    return {k: _safe_value(row[k]) for k in permitted if k in row}


def agent_input(row: Mapping[str, Any]) -> dict[str, Any]:
    """Agent 边界白名单：从 pipeline 的完整行中剔除标签、B+ 未来概率等字段。

    这不是提示词层面的“建议”，而是让 ``investigate()`` 实际收到的对象里
    从一开始就不存在 ``y_true``/``p_bplus``；真实标签只能在调查结束后用于评价。
    """
    return {k: row[k] for k in AGENT_INPUT_KEYS if k in row}
