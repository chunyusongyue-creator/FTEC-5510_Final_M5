"""M5 决策流水线：M3 calibrated p + M1 rule score -> M3 router -> M5 Agent -> M3 fuse.

本文件不重写路由/融合规则，不训练 LightGBM，不对真实交易执行任何行动。
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Mapping, Callable
import math

from router import Decision, RouterConfig, State, fuse, route
from m5_agent import InvestigationAgent
from m5_tools import agent_input


def _ms(ns: int) -> float:
    return round(ns / 1e6, 3)


def _as_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ('true', '1', 'yes'):
            return True
        if s in ('false', '0', 'no'):
            return False
    raise ValueError(f'{key} 需要显式 True/False')


def validate_input(raw: Mapping[str, Any]) -> dict[str, Any]:
    """路由前阻断缺少已校准概率等情况，避免上游缺数据导致 router.py 默认 p=0 放行。"""
    row = dict(raw)
    if 'p' not in row:
        raise ValueError('missing calibrated probability p')
    if 'total_score' not in row:
        raise ValueError('missing Rule v1.2 total_score')
    if 'missing_key_fields' not in row or 'cold_start' not in row:
        raise ValueError('missing missing_key_fields or cold_start gate')
    if 'is_calibrated' not in row or not _as_bool(row['is_calibrated'], 'is_calibrated'):
        raise ValueError('p must be explicitly marked calibrated')
    p = float(row['p'])
    if not math.isfinite(p) or not (0 <= p <= 1):
        raise ValueError('calibrated p must be finite and in [0,1]')
    score = float(row['total_score'])
    if not math.isfinite(score) or score < 0 or int(score) != score:
        raise ValueError('total_score must be a non-negative integer')
    row['p'] = p
    row['total_score'] = int(score)
    row['missing_key_fields'] = _as_bool(row['missing_key_fields'], 'missing_key_fields')
    row['cold_start'] = _as_bool(row['cold_start'], 'cold_start')
    for key in ('account_blocked', 'confirmed_fraud_list_match', 'sanctions_match'):
        if key in row:
            row[key] = _as_bool(row[key], key)
    return row


@dataclass
class Processed:
    decision: Decision
    trace: dict[str, Any]


class DecisionPipeline:
    def __init__(self, router_config: RouterConfig,
                 agent: InvestigationAgent | None = None,
                 upstream_provider: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None):
        self.router_config = router_config
        self.agent = agent
        self.upstream_provider = upstream_provider

    def process(self, raw: Mapping[str, Any], *, mode: str = 'C') -> Processed:
        if mode not in ('B', 'B+', 'C'):
            raise ValueError('mode must be B, B+ or C')
        start = perf_counter_ns()
        t_route = t_fuse = t_upstream = 0.0
        stage_timings: dict[str, float] = {}
        agent_output: dict[str, Any] | None = None
        failed_preflight = False
        initial: Decision | None = None
        row: dict[str, Any] = {}
        txid = str(raw.get('transaction_id', 'unknown'))
        try:
            incoming = dict(raw)
            if self.upstream_provider is not None:
                upstream_start = perf_counter_ns()
                result = self.upstream_provider(raw)
                t_upstream = _ms(perf_counter_ns() - upstream_start)
                if not isinstance(result, Mapping):
                    raise ValueError('upstream_provider must return a dict')
                stage_timings = result.get('stage_latencies_ms', {})
                incoming.update(result.get('row', result))
            try:
                row = validate_input(incoming)
            except (ValueError, TypeError, OverflowError) as exc:
                failed_preflight = True
                # 无法证明 p 已校准或数据足够完整，不能把错误输入默认当 p=0。
                final = Decision(State.REVIEW_HUMAN, 'preflight', 'invalid_input',
                                 {'preflight_error': f'{type(exc).__name__}: {str(exc)[:180]}'})
            else:
                before = perf_counter_ns()
                initial = route(row, self.router_config)
                t_route = _ms(perf_counter_ns() - before)
                if initial.state is State.REVIEW_AGENT:
                    if mode == 'C':
                        if self.agent is not None:
                            try:
                                # Agent 边界白名单：y_true/p_bplus 等不进入 investigate()。
                                agent_output = self.agent.investigate(agent_input(row))
                            except Exception as exc:
                                agent_output = {'verdict': 'failed', 'strength': 'E0',
                                                'tool_calls': [], 'early_exit_reason': 'forced_stop',
                                                'error': f'agent boundary error: {type(exc).__name__}'}
                        else:
                            agent_output = {'verdict': 'failed', 'strength': 'E0',
                                            'tool_calls': [], 'early_exit_reason': 'forced_stop',
                                            'error': 'Agent not configured'}
                    # 非 Agent baseline：通过 M3 fuse(None) 映射为 REVIEW_HUMAN，而不是引入第二套路由规则。
                    before = perf_counter_ns()
                    final = fuse(initial, agent_output if mode == 'C' else None)
                    t_fuse = _ms(perf_counter_ns() - before)
                else:
                    final = initial
        except Exception as exc:
            # 每笔隔离：异常不能影响整个交易批次；fail-closed 人工。
            failed_preflight = True
            final = Decision(State.REVIEW_HUMAN, 'pipeline_error', 'pipeline_failure',
                             {'pipeline_error': f'{type(exc).__name__}: {str(exc)[:180]}'})

        e2e = _ms(perf_counter_ns() - start)
        agent_invoked = initial is not None and initial.state is State.REVIEW_AGENT and mode == 'C'
        agent_ms = float((agent_output or {}).get('agent_latency_ms', 0.0) or 0)
        trace = {
            'transaction_id': txid, 'mode': mode,
            'initial_state': initial.state.value if initial else 'PRECHECK_FAILED',
            'decision_state': final.state.value, 'route_step': final.step,
            'route_reason': final.reason, 'router_audit': final.as_row(),
            'p_calibrated': row.get('p'), 'rule_total_score': row.get('total_score'),
            'missing_key_fields': row.get('missing_key_fields'),
            'cold_start': row.get('cold_start'),
            'calibration_provenance': row.get('calibration_provenance'),
            't_low': self.router_config.t_low, 't_high': self.router_config.t_high,
            'agent_invoked': agent_invoked,
            'agent_verdict': (agent_output or {}).get('verdict'),
            'agent_model_verdict': (agent_output or {}).get('model_verdict'),
            'agent_verdict_override_reason': (agent_output or {}).get('verdict_override_reason'),
            'agent_inconclusive_reason': (agent_output or {}).get('inconclusive_reason'),
            'agent_evidence_sufficient': (agent_output or {}).get('evidence_sufficient'),
            'agent_finalize_outcome': (agent_output or {}).get('finalize_outcome'),
            'agent_termination_reason': (agent_output or {}).get('termination_reason'),
            'agent_strength': (agent_output or {}).get('strength'),
            'agent_latency_ms': round(agent_ms, 3),
            'agent_tools_called': (agent_output or {}).get('tool_calls', []),
            'agent_tool_timing': (agent_output or {}).get('tool_timing', []),
            'agent_llm_turns': (agent_output or {}).get('llm_turns', []),
            'agent_model_confidence': (agent_output or {}).get('confidence'),
            'agent_cited_evidence_ids': (agent_output or {}).get('cited_evidence_ids', []),
            'agent_cited_exclusion_ids': (agent_output or {}).get('cited_exclusion_ids', []),
            'agent_evidence_count': (agent_output or {}).get('evidence_count', len((agent_output or {}).get('evidence', []))),
            'agent_exclusion_count': (agent_output or {}).get('exclusion_count', len((agent_output or {}).get('exclusion_evidence', []))),
            'agent_verification_policy': (agent_output or {}).get('verification_policy'),
            'agent_verification_tools_enabled': (agent_output or {}).get('verification_tools_enabled', []),
            'agent_verification_evidence_count': (agent_output or {}).get('verification_evidence_count', 0),
            'agent_verification_evidence_ids': (agent_output or {}).get('verification_evidence_ids', []),
            'agent_verification_sources': (agent_output or {}).get('verification_sources', []),
            'agent_verification_conflict': (agent_output or {}).get('verification_conflict', False),
            'agent_simulated_m4_approval': (agent_output or {}).get('simulated_m4_approval', False),
            'llm_latency_ms': (agent_output or {}).get('llm_latency_ms', 0),
            'tool_latency_ms': (agent_output or {}).get('tool_latency_ms', 0),
            'agent_model_calls': (agent_output or {}).get('model_calls', 0),
            'agent_llm_completed': (bool((agent_output or {}).get('model_calls', 0))
                                    and (agent_output or {}).get('verdict') not in ('failed', None)
                                    and not (agent_output or {}).get('error')),
            'agent_steps_used': (agent_output or {}).get('steps_used', 0),
            'early_exit_reason': (agent_output or {}).get('early_exit_reason'),
            'agent_error': (agent_output or {}).get('error'),
            'agent_evidence': (agent_output or {}).get('evidence', []),
            'agent_exclusion_evidence': (agent_output or {}).get('exclusion_evidence', []),
            'preflight_failed': failed_preflight,
            'fallback': (mode == 'C' and agent_invoked and (
                agent_output is None or (agent_output.get('verdict') == 'failed'))),
            'agent_fallback_reason': ((agent_output or {}).get('error')
                                      if (mode == 'C' and agent_invoked and
                                          (agent_output is None or (agent_output.get('verdict') == 'failed')))
                                      else None),
            'routing_latency_ms': t_route, 'fusion_latency_ms': t_fuse,
            'fast_path_latency_ms': e2e if initial is not None and initial.state is State.PASS else None,
            'investigation_path_latency_ms': e2e if agent_invoked else None,
            'e2e_latency_ms': e2e,
            'upstream_latency_ms': t_upstream if self.upstream_provider is not None else None,
            'feature_latency_ms': stage_timings.get('feature_latency_ms'),
            'rule_latency_ms': stage_timings.get('rule_latency_ms'),
            'ml_latency_ms': stage_timings.get('ml_latency_ms'),
            'latency_scope': ('FULL_FEATURE_RULE_ML_ROUTER_AGENT_FUSION'
                              if self.upstream_provider is not None
                              else 'M5_FROM_PRECOMPUTED_CALIBRATED_SCORE_ONLY'),
        }
        # y_true 仅用于离线评分。不得传递给 Agent（m5_agent.public_transaction 严格白名单）。
        if 'y_true' in raw and raw['y_true'] not in (None, ''):
            try:
                label = int(raw['y_true'])
                if label in (0, 1):
                    trace['y_true'] = label
            except (ValueError, TypeError):
                pass
        return Processed(final, trace)
