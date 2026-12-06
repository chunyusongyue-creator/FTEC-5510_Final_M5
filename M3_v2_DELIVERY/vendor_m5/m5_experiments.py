"""M5 实验框架：Model A/B/B+/C 的公平运行、分阶段 latency、原始 JSONL/CSV。

严禁把 demo/mock 的统计值写成正式结果。A/B+ 没有上游正式输出时直接跳过。
A：只消费 Member1 的正式 rule_based_decision；B/B+：消费成员3的 calibrated p；
C：使用初始时点 B 的校准分数 p_b + 按需 Agent；不得提前使用 B+ 的未来上下文。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter_ns
from typing import Any, Iterable, Mapping
import csv
import hashlib
import json
import math
import os
import platform

from router import Decision, RouterConfig, State
from m5_pipeline import DecisionPipeline, Processed
from m5_agent import InvestigationAgent


def quantile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    vals = sorted(xs)
    k = (len(vals) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 3)


def _metric_div(a: int, b: int) -> float | None:
    return round(a / b, 6) if b else None


def summarize_traces(traces: list[dict[str, Any]], wall_s: float,
                     *, estimated_cost_per_llm_call_usd: float | None = None,
                     estimated_cost_per_tool_call_usd: float | None = None) -> dict[str, Any]:
    n = len(traces)
    labels = [x for x in traces if x.get('y_true') in (0, 1)]
    tp = fp = tn = fn = 0
    for tr in labels:
        pred = tr['decision_state'] != 'PASS'  # 沿用 M3 summarize: 非 PASS 视为拦截
        truth = tr['y_true'] == 1
        if pred and truth: tp += 1
        elif pred: fp += 1
        elif truth: fn += 1
        else: tn += 1
    def series(key: str) -> dict[str, Any]:
        values = [float(t[key]) for t in traces if isinstance(t.get(key), (int, float))]
        return {'count': len(values), 'mean_ms': round(mean(values), 3) if values else None,
                'p50_ms': quantile(values, .50), 'p95_ms': quantile(values, .95),
                'p99_ms': quantile(values, .99)}
    rates = {'review_rate': _metric_div(sum(t['decision_state'] == 'REVIEW_HUMAN' for t in traces), n),
             'pass_rate': _metric_div(sum(t['decision_state'] == 'PASS' for t in traces), n),
             'decline_rate': _metric_div(sum(t['decision_state'] == 'DECLINE' for t in traces), n),
             'agent_invocation_rate': _metric_div(sum(bool(t['agent_invoked']) for t in traces), n),
             'fallback_rate': _metric_div(sum(bool(t['fallback']) for t in traces), n)}
    gray = [t for t in traces if t.get('agent_invoked')]
    escalation = _metric_div(sum(t['decision_state'] == 'REVIEW_HUMAN' for t in gray), len(gray))
    calls = sum(int(t.get('agent_model_calls') or 0) for t in traces)
    tools = sum(len(t.get('agent_tools_called') or []) for t in traces)
    verdicts = Counter(t.get('agent_verdict') or 'missing' for t in gray)
    model_verdicts = Counter(t.get('agent_model_verdict') or 'missing' for t in gray)
    inconclusive_reasons = Counter(
        t.get('agent_inconclusive_reason') or 'missing'
        for t in gray if t.get('agent_verdict') == 'inconclusive')
    override_reasons = Counter(
        t.get('agent_verdict_override_reason') for t in gray
        if t.get('agent_verdict_override_reason'))
    finalize_outcomes = Counter(t.get('agent_finalize_outcome') or 'missing' for t in gray)
    review_reasons = Counter(
        t.get('route_reason') for t in gray if t.get('decision_state') == 'REVIEW_HUMAN')
    verification_policies = Counter(
        t.get('agent_verification_policy') or 'off' for t in gray)
    verification_tools = ('get_device_auth_evidence', 'get_beneficiary_verification',
                          'get_customer_confirmation')
    verification_tool_calls = sum(
        1 for t in gray for tool in (t.get('agent_tools_called') or [])
        if tool in verification_tools)
    if estimated_cost_per_llm_call_usd is None or estimated_cost_per_tool_call_usd is None:
        cost = None  # 不伪造真实 Token/金额
    else:
        cost = round((calls * estimated_cost_per_llm_call_usd +
                      tools * estimated_cost_per_tool_call_usd) / n * 1000, 6) if n else None
    return {
        'n': n, 'n_labeled': len(labels), 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'recall': _metric_div(tp, tp + fn), 'fpr': _metric_div(fp, fp + tn),
        'precision': _metric_div(tp, tp + fp), 'f1': _metric_div(2*tp, 2*tp + fp + fn),
        'accuracy': _metric_div(tp + tn, len(labels)),
        **rates, 'gray_zone_escalation_rate': escalation,
        'llm_calls': calls,
        'llm_completed_transactions': sum(bool(t.get('agent_llm_completed')) for t in traces),
        'tool_calls': tools,
        # 审计分布：区分“模型原始判断”和“策略校验后的结构 Verdict”，避免把
        # E1 安全降级误读成模型没有给出方向。
        'agent_verdict_counts': dict(verdicts),
        'agent_model_verdict_counts': dict(model_verdicts),
        'agent_decisive_n': sum(t.get('agent_verdict') in ('supports_pass', 'supports_decline')
                                for t in gray),
        'agent_model_decisive_n': sum(t.get('agent_model_verdict') in ('supports_pass', 'supports_decline')
                                      for t in gray),
        'agent_inconclusive_reason_counts': dict(inconclusive_reasons),
        'agent_verdict_override_reason_counts': dict(override_reasons),
        'agent_finalize_outcome_counts': dict(finalize_outcomes),
        'agent_evidence_sufficient_n': sum(bool(t.get('agent_evidence_sufficient')) for t in gray),
        'agent_verification_policy_counts': dict(verification_policies),
        'agent_verification_evidence_n': sum(int(t.get('agent_verification_evidence_count') or 0)
                                             for t in gray),
        'agent_verification_conflict_n': sum(bool(t.get('agent_verification_conflict')) for t in gray),
        'agent_simulated_m4_approval_n': sum(bool(t.get('agent_simulated_m4_approval')) for t in gray),
        'verification_tool_calls': verification_tool_calls,
        'gray_review_reason_counts': dict(review_reasons),
        'wall_time_s': round(wall_s, 5),
        'throughput_tps': round(n / wall_s, 3) if wall_s > 0 else None,
        'estimated_cost_per_1000_transactions_usd': cost,
        'latency': {name: series(name) for name in (
            'e2e_latency_ms', 'fast_path_latency_ms',
            'investigation_path_latency_ms', 'routing_latency_ms',
            'agent_latency_ms', 'llm_latency_ms', 'tool_latency_ms',
            'fusion_latency_ms')},
        'route_reasons': dict(Counter(t['route_reason'] for t in traces)),
    }


def _row_for_mode(raw: Mapping[str, Any], mode: str) -> dict[str, Any]:
    row = dict(raw)
    # Model C 必须用 Initial 的 p_b，不能用可能包含后续客户回应的 p_bplus。
    col = {'B': 'p_b', 'B+': 'p_bplus', 'C': 'p_b'}[mode]
    if col in raw and raw[col] not in ('', None):
        row['p'] = raw[col]
    return row


def run_mode(records: list[dict[str, Any]], mode: str, agent: InvestigationAgent | None,
             *, t_low_b: float = 0.129458, t_low_bplus: float = 0.126206,
             t_high: float = 1.0, warmup: int = 0,
             cost_llm: float | None = None, cost_tool: float | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if mode not in ('A', 'B', 'B+', 'C'):
        raise ValueError('unknown model mode')
    if mode == 'A' and any('rule_based_decision' not in r for r in records):
        raise ValueError('A needs Member1 rule_based_decision on every row; no invented baseline')
    if mode == 'B+' and any('p_bplus' not in r or r['p_bplus'] in ('', None) for r in records):
        raise ValueError('B+ needs calibrated p_bplus on every row')
    t_low = t_low_b if mode in ('B', 'C') else t_low_bplus
    pipeline = DecisionPipeline(RouterConfig(t_low=t_low, t_high=t_high), agent)
    # 预热只在不调用 Agent 的固定路径发生，避免对同一外部 LLM 发额外请求。
    warm_row = {'transaction_id': '__warmup__', 'p': .001, 'total_score': 0,
                'missing_key_fields': False, 'cold_start': False, 'is_calibrated': True}
    for _ in range(warmup):
        pipeline.process(warm_row, mode='B')
    start = perf_counter_ns()
    traces: list[dict[str, Any]] = []
    for raw in records:
        if mode == 'A':
            v = str(raw['rule_based_decision']).upper().strip()
            if v == 'REVIEW':
                v = 'REVIEW_HUMAN'  # M1 可能使用展示名 REVIEW
            if v not in ('PASS', 'REVIEW_HUMAN', 'DECLINE'):
                raise ValueError('rule_based_decision must be PASS / REVIEW_HUMAN / DECLINE')
            tr = {'transaction_id': str(raw.get('transaction_id', 'unknown')), 'mode': 'A',
                  'decision_state': v, 'route_reason': 'm1_rule_baseline',
                  'agent_invoked': False, 'fallback': False,
                  'e2e_latency_ms': None, 'fast_path_latency_ms': None,
                  'investigation_path_latency_ms': None, 'routing_latency_ms': None,
                  'agent_latency_ms': None, 'llm_latency_ms': None, 'tool_latency_ms': None,
                  'fusion_latency_ms': None, 'agent_model_calls': 0, 'agent_tools_called': []}
            if raw.get('y_true') not in ('', None):
                try:
                    tr['y_true'] = int(raw['y_true'])
                except (TypeError, ValueError):
                    pass
            # A 的真实耗时不是本模块执行产生的；必须显式标注 unavailable。
            tr['upstream_latency_unavailable'] = True
        else:
            row = _row_for_mode(raw, mode)
            tr = pipeline.process(row, mode=mode).trace
        traces.append(tr)
    elapsed = (perf_counter_ns() - start) / 1e9
    report = summarize_traces(traces, elapsed, estimated_cost_per_llm_call_usd=cost_llm,
                              estimated_cost_per_tool_call_usd=cost_tool)
    report.update({'mode': mode, 't_low': t_low if mode != 'A' else None,
                   't_high': t_high if mode != 'A' else None,
                   'probability_source': {'A': None, 'B': 'p_b', 'B+': 'p_bplus', 'C': 'p_b'}[mode],
                   'baseline_a_latency_unavailable': mode == 'A',
                   'latency_scope': ('UNAVAILABLE_M1_UPSTREAM_BASELINE' if mode == 'A'
                                     else 'M5_DECISION_PIPELINE_ONLY_EXCLUDES_PRECOMPUTED_M1_M3_SCORING')})
    if mode == 'A':
        report['throughput_tps'] = None  # 不把读取旧判定的速度冒充 M1 推理吞吐
    return traces, report


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_run(outdir: Path, traces: list[dict[str, Any]], report: dict[str, Any],
              metadata: dict[str, Any] | None = None) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / 'transactions.jsonl').open('w', encoding='utf-8') as f:
        for row in traces:
            f.write(json.dumps(row, ensure_ascii=False, default=str, allow_nan=False) + '\n')
    with (outdir / 'metrics.json').open('w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    keys = ['transaction_id', 'mode', 'initial_state', 'decision_state',
            'route_step', 'route_reason', 'p_calibrated', 't_low',
            'agent_invoked', 'agent_verdict', 'agent_model_verdict',
            'agent_verdict_override_reason', 'agent_inconclusive_reason',
            'agent_finalize_outcome', 'agent_evidence_sufficient',
            'agent_verification_policy', 'agent_verification_evidence_count',
            'agent_verification_conflict', 'agent_simulated_m4_approval',
            'agent_model_calls', 'agent_llm_completed',
            'missing_key_fields', 'cold_start', 'calibration_provenance', 'agent_latency_ms',
            'llm_latency_ms', 'tool_latency_ms', 'fusion_latency_ms',
            'e2e_latency_ms', 'fallback', 'early_exit_reason', 'y_true']
    with (outdir / 'transactions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader(); w.writerows(traces)
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'platform': platform.platform(),
        'source_hashes': {fn: _sha256(Path(__file__).parent / fn) for fn in
                          ('router.py', 'models.py', 'm5_pipeline.py', 'm5_tools.py',
                           'm5_llm.py', 'm5_agent.py', 'm5_experiments.py',
                           'm5_integration.py', 'm5_adapters.py', 'm5_run.py',
                           'm5_demo.py', 'm5_mcp_client.py')},
        'metadata': metadata or {},
        'metrics_sha256': _sha256(outdir / 'metrics.json'),
        'transactions_sha256': _sha256(outdir / 'transactions.jsonl'),
    }
    with (outdir / 'M5_RUN_MANIFEST.json').open('w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
