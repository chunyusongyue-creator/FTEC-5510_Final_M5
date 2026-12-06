"""M5 Selective Investigation Agent：受限规划→工具取证→结构化输出。

只返回 M4 §7.7 结构。所有 PASS 排除证据必须引用真实工具观测，
由外部的 router.fuse() 决定最终 PASS/REVIEW_HUMAN（绝不自己 DECLINE）。

本版本把两类结论显式分开：
  · ``model_verdict``：模型在 finish 中给出的原始风险判断（保留其含义）；
  · ``verdict``：经证据策略校验后的结构化 Agent Verdict，供 M4 fuse() 使用。
如果模型给出 supports_pass 但只有 E1/无排除性证据，``verdict`` 仍为
inconclusive（安全边界不变），但 ``model_verdict`` 与覆盖原因会完整保留在审计记录中。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter_ns
from typing import Any, Mapping
import math

from m5_llm import FINALIZATION_PROMPT, ModelError, Planner
from m5_tools import (
    RANKS, TOOL_DESCRIPTIONS, VERIFICATION_TOOLS, ToolError,
    ToolRegistry, parse_context, public_transaction,
)

# 调查预算用尽后最多再请求几次 finalize。工具预算不增加，只给模型一个
# 明确、无歧义的“必须给结论”回合；仍不服从则安全回退 inconclusive。
MAX_FINALIZE_ATTEMPTS = 2


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 3
    max_tool_calls: int = 5
    latency_budget_ms: float = 8000.0
    no_new_info_limit: int = 2

    def __post_init__(self):
        if not (1 <= self.max_steps <= 3):
            raise ValueError('M4 冻结：max_steps 必须在 1..3')
        if not (1 <= self.max_tool_calls <= 5):
            raise ValueError('M4 冻结：max_tool_calls 必须在 1..5')
        if self.latency_budget_ms <= 0 or not math.isfinite(self.latency_budget_ms):
            raise ValueError('latency_budget_ms 必须正且有限')
        if self.no_new_info_limit != 2:
            raise ValueError('M4 冻结：连续两次无新增信息退出')


class InvestigationAgent:
    def __init__(self, planner: Planner | None,
                 registry: ToolRegistry | None = None,
                 config: AgentConfig | None = None):
        self.planner = planner
        self.registry = registry or ToolRegistry()
        self.config = config or AgentConfig()

    @staticmethod
    def _require_point_in_time(observation: Any, event_time: Any) -> None:
        """有交易时间时，受信任证据不得来自未来；未知时间不能标 E2/E3。"""
        if not event_time:
            return

        def parse(value: Any) -> datetime:
            if not isinstance(value, str) or value in ('', 'unknown'):
                raise ToolError('verified evidence lacks observed_at')
            dt = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt

        transaction_at = parse(event_time)
        for evidence in observation.evidence:
            if evidence.get('verified') and parse(evidence.get('observed_at')) > transaction_at:
                raise ToolError('future-looking verified evidence blocked')

    def investigate(self, row: Mapping[str, Any]) -> dict[str, Any]:
        began = perf_counter_ns()
        deadline = began + int(self.config.latency_budget_ms * 1_000_000)
        tool_calls: list[str] = []
        tool_log: list[dict[str, Any]] = []
        evidence: dict[str, dict[str, Any]] = {}
        exclusions: dict[str, dict[str, Any]] = {}
        observations: list[dict[str, Any]] = []
        missing_fields: list[str] = []
        llm_ms = 0.0
        steps = 0
        no_new = 0
        early_exit = 'budget_exhausted'
        termination_reason = 'not_started'
        finalize_outcome = 'not_attempted'
        model_calls = 0
        model_turns: list[dict[str, Any]] = []
        verification_evidence_count = 0
        verification_evidence_ids: list[str] = []
        verification_sources: list[str] = []
        verification_conflict = False
        verification_positive = False
        verification_negative = False
        simulated_m4_approval = False

        def remain() -> float:
            return max(0.0, (deadline - perf_counter_ns()) / 1e9)

        def output(verdict: str, strength: str = 'E0', *,
                   evidence_ids: list[str] | None = None,
                   exclusion_ids: list[str] | None = None,
                   confidence: float = 0.0, error: str | None = None,
                   model_verdict: str | None = None,
                   verdict_override_reason: str | None = None,
                   evidence_sufficient: bool = False,
                   inconclusive_reason: str | None = None,
                   cited_evidence_ids: list[str] | None = None,
                   cited_exclusion_ids: list[str] | None = None) -> dict[str, Any]:
            chosen = [evidence[i] for i in (evidence_ids or []) if i in evidence]
            ex = [exclusions[i] for i in (exclusion_ids or []) if i in exclusions]
            # M4 fuse() requires type/field/value; extra provenance fields are harmless.
            safe_evidence = [{k: v for k, v in ev.items() if k != 'id'} for ev in chosen]
            safe_exclusion = [{k: v for k, v in ev.items() if k != 'id'} for ev in ex]
            return {
                'verdict': verdict, 'strength': strength,
                'evidence': safe_evidence, 'exclusion_evidence': safe_exclusion,
                'confidence': confidence, 'steps_used': steps,
                'tool_calls': list(tool_calls),
                'early_exit_reason': early_exit,
                'termination_reason': termination_reason,
                'finalize_outcome': finalize_outcome,
                'missing_fields': list(missing_fields),
                'agent_latency_ms': round((perf_counter_ns() - began) / 1e6, 3),
                'llm_latency_ms': round(llm_ms, 3),
                'tool_latency_ms': round(sum(t['latency_ms'] for t in tool_log), 3),
                'model_calls': model_calls,
                'tool_timing': tool_log,
                'llm_turns': list(model_turns),
                # A/B 分离：model_verdict 是模型原始风险判断；verdict 是策略校验后的结构。
                'model_verdict': model_verdict,
                'verdict_override_reason': verdict_override_reason,
                'evidence_sufficient': bool(evidence_sufficient),
                'inconclusive_reason': inconclusive_reason,
                'cited_evidence_ids': list(cited_evidence_ids or []),
                'cited_exclusion_ids': list(cited_exclusion_ids or []),
                'evidence_count': len(safe_evidence),
                'exclusion_count': len(safe_exclusion),
                # Independent simulated verification evidence is explicitly separated
                # from the original E1 history tools. The default policy never promotes it.
                'verification_policy': self.registry.policy,
                'verification_tools_enabled': [n for n in self.registry.names
                                               if n in VERIFICATION_TOOLS],
                'verification_evidence_count': verification_evidence_count,
                'verification_evidence_ids': list(verification_evidence_ids),
                'verification_sources': list(verification_sources),
                'verification_conflict': verification_conflict,
                'simulated_m4_approval': simulated_m4_approval,
                'error': error,
            }

        if self.planner is None:
            early_exit = 'forced_stop'
            termination_reason = 'model_unavailable'
            return output('failed', error='LLM not configured: M5_LLM_* env vars required')

        def ask(stage: str, *, must_finish: bool = False,
                attempt: int = 1) -> dict[str, Any]:
            nonlocal llm_ms, model_calls
            if remain() <= 0.05:
                raise TimeoutError('latency budget exhausted before model request')
            state: dict[str, Any] = {
                'task': ('investigate ambiguous transaction; produce an evidence-based risk '
                         'conclusion, not a payment action'),
                'transaction': task,
                'available_tools': list(self.registry.names),
                'tool_descriptions': dict(TOOL_DESCRIPTIONS),
                'verification_policy': self.registry.policy,
                'observations': observations,
                'steps_used': steps,
                'remaining_steps': max(0, self.config.max_steps - steps),
                'remaining_tool_calls': max(0, self.config.max_tool_calls - len(tool_calls)),
                'stage': stage,
            }
            if must_finish:
                state.update({
                    'must_finish': True,
                    'final_instruction': FINALIZATION_PROMPT,
                    'remaining_steps': 0,
                    'remaining_tool_calls': 0,
                    'finalize_attempt': attempt,
                })
            t = perf_counter_ns()
            try:
                response = self.planner.decide(state, remain())
            except Exception as exc:
                model_turns.append({
                    'turn': len(model_turns) + 1, 'stage': stage,
                    'action': None, 'verdict': None,
                    'latency_ms': round((perf_counter_ns() - t) / 1e6, 3),
                    'raw_content': str(getattr(exc, 'raw_content', '') or '')[:6000],
                    'error': f'{type(exc).__name__}: {str(exc)[:220]}',
                })
                raise
            finally:
                llm_ms += (perf_counter_ns() - t) / 1e6
                model_calls += 1
            if not isinstance(response, dict):
                model_turns.append({
                    'turn': len(model_turns) + 1, 'stage': stage,
                    'action': None, 'verdict': None,
                    'latency_ms': round((perf_counter_ns() - t) / 1e6, 3),
                    'raw_content': None, 'error': 'model output must be JSON object',
                })
                raise ModelError('model output must be JSON object')
            raw = response.pop('_m5_raw_content', None)
            finish_reason = response.pop('_m5_finish_reason', None)
            usage = response.pop('_m5_usage', None)
            response_model = response.pop('_m5_response_model', None)
            turn = {
                'turn': len(model_turns) + 1, 'stage': stage,
                'action': str(response.get('action', '')).strip() or None,
                'verdict': response.get('verdict'),
                'latency_ms': round((perf_counter_ns() - t) / 1e6, 3),
                'raw_content': (raw if isinstance(raw, str) else '')[:6000] or None,
                'finish_reason': finish_reason,
                'response_model': response_model,
                'usage': usage if isinstance(usage, dict) else None,
                'error': None,
            }
            model_turns.append(turn)
            if remain() <= 0:
                raise TimeoutError('latency budget exhausted during model call')
            return response

        try:
            ctx = parse_context(row.get('evidence_context', {}))
            # Transaction identity is supplied by the trusted M1/M3 adapter, not the LLM.
            ctx['transaction_id'] = str(row.get('transaction_id', ''))
            if not isinstance(ctx.get('tools', {}), dict):
                raise ValueError('evidence_context.tools must be a JSON object')
            task = public_transaction(row)

            while steps < self.config.max_steps and len(tool_calls) < self.config.max_tool_calls:
                plan = ask('plan_or_finish')
                action = str(plan.get('action', '')).strip()
                if action == 'finish':
                    early_exit = 'evidence_sufficient' if evidence else 'no_new_info'
                    termination_reason = 'model_finished'
                    finalize_outcome = 'finish'
                    return self._final(plan, evidence, exclusions, output,
                                       verification_conflict=verification_conflict)
                if action not in ('call_tool', 'call_tools'):
                    raise ModelError('model chose unknown action')
                names = plan.get('tools') if action == 'call_tools' else [plan.get('tool')]
                if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
                    raise ModelError('model did not provide tools[]')
                if len(set(names)) != len(names) or any(n not in self.registry.names for n in names):
                    raise ModelError('duplicate or unauthorized tool')
                if len(names) > self.config.max_tool_calls - len(tool_calls):
                    early_exit = 'budget_exhausted'
                    termination_reason = 'tool_budget_exhausted'
                    break
                steps += 1
                new_count = 0
                seen_priority = False
                for name in names:
                    if remain() <= 0:
                        raise TimeoutError('latency budget exhausted before tool call')
                    result = self.registry.run(name, ctx)
                    self._require_point_in_time(result, row.get('timestamp'))
                    if remain() <= 0:
                        raise TimeoutError('latency budget exhausted during tool call')
                    tool_calls.append(name)
                    tool_log.append({
                        'tool': name, 'latency_ms': result.latency_ms,
                        'new_evidence_count': len(result.evidence),
                        'evidence_count': len(result.evidence),
                        'exclusion_count': len(result.exclusions),
                        'verified_count': sum(1 for ev in result.evidence if ev.get('verified')),
                        'missing': result.missing,
                    })
                    observations.append(result.to_prompt())
                    verification_evidence_count += len(result.verification_records)
                    for rec in result.verification_records:
                        evidence_id = str(rec.get('evidence_id') or '')
                        if evidence_id and evidence_id not in verification_evidence_ids:
                            verification_evidence_ids.append(evidence_id)
                        source = str(rec.get('source_system') or '')
                        if source and source not in verification_sources:
                            verification_sources.append(source)
                        status = str(rec.get('verification_status') or '')
                        qualification = rec.get('qualification') if isinstance(
                            rec.get('qualification'), Mapping) else {}
                        qualified = bool(qualification.get('eligible'))
                        if name == 'get_device_auth_evidence':
                            verification_positive |= qualified and status == 'success'
                            verification_negative |= status in ('failed', 'challenge')
                        elif name == 'get_beneficiary_verification':
                            verification_positive |= qualified and status == 'verified'
                            verification_negative |= status in ('mismatch', 'pending')
                        else:
                            specific = int(rec.get('is_transaction_specific') or 0) == 1
                            verification_positive |= qualified and status == 'confirmed' and specific
                            # Account login is ineligible, not negative transaction evidence.
                            verification_negative |= status in ('declined', 'pending')
                    verification_conflict |= bool(result.verification_conflict)
                    verification_conflict |= bool(verification_positive and verification_negative)
                    simulated_m4_approval |= bool(result.simulated_m4_approval)
                    if result.missing:
                        missing_fields.append(f'{name}:no_data')
                    for ev in result.evidence:
                        if ev['id'] not in evidence:
                            evidence[ev['id']] = ev
                            new_count += 1
                    for ev in result.exclusions:
                        exclusions[ev['id']] = ev
                    seen_priority |= result.high_priority or any(
                        ev['strength'] == 'E3' for ev in result.evidence if ev['verified'])
                no_new = no_new + 1 if new_count == 0 else 0
                if seen_priority:
                    early_exit = 'evidence_sufficient'
                    termination_reason = 'priority_evidence'
                    break
                if no_new >= self.config.no_new_info_limit:
                    early_exit = 'no_new_info'
                    termination_reason = 'no_new_info'
                    break
            else:
                # 自然退出循环：步数预算用尽，或工具预算已满。
                if len(tool_calls) >= self.config.max_tool_calls:
                    termination_reason = 'tool_budget_exhausted'
                elif steps >= self.config.max_steps:
                    termination_reason = 'step_budget_exhausted'
                else:
                    termination_reason = 'budget_exhausted'

            # 调查深度/工具预算/提前退出后，给模型一个明确的 finalize 回合。
            # 若第一次仍返回工具调用（历史 20/20 的主要现象），最多再用一个
            # 明确的 FINALIZATION_PROMPT 请求；仍不服从则安全回退，不伪造结论。
            last_action = None
            for attempt in range(1, MAX_FINALIZE_ATTEMPTS + 1):
                final = ask('finalize_only', must_finish=True, attempt=attempt)
                action = str(final.get('action', '')).strip()
                if action == 'finish':
                    finalize_outcome = 'finish'
                    termination_reason = 'model_finalized_after_budget'
                    return self._final(final, evidence, exclusions, output,
                                       verification_conflict=verification_conflict)
                last_action = action or 'missing_action'
                if model_turns:
                    model_turns[-1]['rejected_action'] = last_action
                if attempt < MAX_FINALIZE_ATTEMPTS:
                    termination_reason = 'finalize_retry'
            finalize_outcome = f'rejected:{last_action or "unknown"}'
            termination_reason = 'finalize_not_finished'
            return output('inconclusive', model_verdict=None,
                          inconclusive_reason='finalize_not_finished')
        except (ToolError, ModelError, TimeoutError, ValueError, TypeError) as exc:
            early_exit = 'forced_stop'
            termination_reason = 'error'
            return output('failed', error=f'{type(exc).__name__}: {str(exc)[:220]}')
        except Exception as exc:  # 单笔隔离，未知错误也只能走 fuse() 的失败路径
            early_exit = 'forced_stop'
            termination_reason = 'error'
            return output('failed', error=f'unexpected {type(exc).__name__}: {str(exc)[:220]}')

    def _final(self, plan: dict[str, Any], evidence: dict[str, dict[str, Any]],
               exclusions: dict[str, dict[str, Any]], make_output: Any,
               *, verification_conflict: bool = False) -> dict[str, Any]:
        model_verdict = plan.get('verdict')
        if model_verdict not in ('supports_pass', 'supports_decline', 'inconclusive'):
            raise ModelError('unsupported final verdict')
        ids = plan.get('evidence_ids', [])
        ex_ids = plan.get('exclusion_ids', [])
        if not isinstance(ids, list) or not isinstance(ex_ids, list):
            raise ModelError('evidence references must be lists')
        # 强制拒绝捏造证据 ID，不允许 LLM 直接传自造 evidence 字典。
        if any(not isinstance(i, str) or i not in evidence for i in ids):
            raise ModelError('hallucinated evidence ID')
        if any(not isinstance(i, str) or i not in exclusions for i in ex_ids):
            raise ModelError('hallucinated exclusion ID')
        cited = [evidence[i] for i in ids]
        # E2/E3 仅来自源工具明确标记 verified 的记录；模型不能自封 strength。
        source_strength = max((RANKS[e['strength']] for e in cited if e['verified']),
                              default=1 if cited else 0)
        strength = next(k for k, v in RANKS.items() if v == source_strength)

        override = None
        verdict = model_verdict
        # 明确结论必须有被引用的观测证据；没有证据的“明确结论”不是可审计结论。
        if model_verdict in ('supports_pass', 'supports_decline') and not ids:
            verdict = 'inconclusive'
            override = 'decisive_without_cited_evidence'
        # 冲突证据必须保守处理：即使模型想 supports_pass，也不能忽略矛盾核验。
        elif model_verdict == 'supports_pass' and verification_conflict:
            verdict = 'inconclusive'
            override = 'verification_conflict'
        # M4 安全边界：supports_pass 必须 E2/E3 + 结构化排除性证据，否则只保留
        # 模型原始判断，不把它升级为可供 fuse() 放行的结构化结论。
        elif model_verdict == 'supports_pass' and (source_strength < 2 or not ex_ids):
            verdict = 'inconclusive'
            override = 'insufficient_verified_exclusionary_evidence'
        # Defense in depth: an E2/E3-looking record explicitly marked unapproved
        # (the default observe mapping) can never become a PASS.
        elif model_verdict == 'supports_pass' and (
                any(e.get('m4_approved') is False and e.get('strength') in ('E2', 'E3')
                    for e in cited) or
                any(exclusions[i].get('m4_approved') is False for i in ex_ids)):
            verdict = 'inconclusive'
            override = 'unapproved_simulated_evidence'

        evidence_sufficient = False
        if verdict == 'supports_pass':
            evidence_sufficient = source_strength >= 2 and bool(ex_ids)
        elif verdict == 'supports_decline':
            evidence_sufficient = bool(ids)

        inconclusive_reason = None
        if verdict == 'inconclusive':
            if override:
                inconclusive_reason = ('supports_pass_blocked_by_evidence_policy'
                                       if override == 'insufficient_verified_exclusionary_evidence'
                                       else override)
            elif model_verdict == 'inconclusive':
                inconclusive_reason = ('model_requested_inconclusive' if evidence
                                       else 'model_requested_inconclusive_no_evidence')

        try:
            conf = float(plan.get('confidence', 0.0))
            if not math.isfinite(conf):
                conf = 0.0
            conf = max(0.0, min(1.0, conf))
        except (TypeError, ValueError):
            conf = 0.0
        return make_output(verdict, strength, evidence_ids=ids, exclusion_ids=ex_ids,
                           confidence=conf, model_verdict=model_verdict,
                           verdict_override_reason=override,
                           evidence_sufficient=evidence_sufficient,
                           inconclusive_reason=inconclusive_reason,
                           cited_evidence_ids=ids, cited_exclusion_ids=ex_ids)
