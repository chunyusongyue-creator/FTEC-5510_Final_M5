"""M5 historical trace evaluation, extracted from the original agent_quality.py.
Only the model-independent report functions are retained. The old M3 comparison
and sample launcher are intentionally excluded. No network or model loading.
"""
from __future__ import annotations
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

def pct(n: float, d: float) -> float | None:
    return 100*n/d if d else None


def fmt(v: float | None, digits: int=2) -> str:
    return '未能计算' if v is None else f'{v:.{digits}f}%'


def wilson(s: int, n: int, z: float=1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p=s/n; zz=z*z; den=1+zz/n
    center=(p+zz/(2*n))/den
    delta=z*math.sqrt((p*(1-p)+zz/(4*n))/n)/den
    return (max(0,center-delta),min(1,center+delta))


def report_from_trace(trace_path: Path) -> dict[str, Any]:
    if not trace_path.is_file(): raise FileNotFoundError(trace_path)
    events=[json.loads(s) for s in trace_path.read_text(encoding='utf-8').splitlines() if s.strip()]
    if not events: raise ValueError('无交易追踪数据')
    gray=[r for r in events if r.get('agent_invoked') or r.get('initial_state')=='REVIEW_AGENT']
    if not gray: raise ValueError('未发现 Agent 灰区交易，不能评估 Agent 调查')
    if any(r.get('y_true') not in (0,1) for r in gray): raise ValueError('离线指标缺少合成标签，不能估计正确率')
    if any(r.get('mode')!='C' for r in gray): raise ValueError('Agent 正确率只允许使用 Model C 的 trace')
    n=len(gray); fraud=sum(r['y_true']==1 for r in gray); normal=n-fraud
    completed=[r for r in gray if r.get('agent_llm_completed')]
    failed_n=n-len(completed)

    def model_verdict_of(r: dict[str, Any]) -> str:
        value=r.get('agent_model_verdict')
        if value in ('supports_pass','supports_decline','inconclusive'):
            return value
        if value:
            return str(value)
        if 'agent_model_verdict' in r:
            return 'not_reported'
        # 兼容修复前的旧 trace：只有模型自己已经给出的明确结论才可回填；
        # 旧 trace 的 inconclusive 没有原始结论字段，不能臆测为 supports_pass。
        if r.get('agent_verdict') in ('supports_pass','supports_decline'):
            return r['agent_verdict']
        return 'legacy_unknown'

    def inconclusive_reason_of(r: dict[str, Any]) -> str:
        value=r.get('agent_inconclusive_reason')
        if value: return str(value)
        if r.get('agent_verdict')=='failed': return 'agent_failed'
        if r.get('agent_verdict')!='inconclusive': return 'not_inconclusive'
        if r.get('agent_verdict_override_reason'):
            return str(r['agent_verdict_override_reason'])
        finalize=str(r.get('agent_finalize_outcome') or '')
        if finalize.startswith('rejected'): return 'finalize_not_finished'
        return 'legacy_trace_no_reason'

    verdicts=Counter((r.get('agent_verdict') or 'missing') for r in gray)
    model_verdicts=Counter(model_verdict_of(r) for r in gray)
    decisive=[r for r in completed if r.get('agent_verdict') in ('supports_pass','supports_decline')]
    model_decisive=[r for r in completed if model_verdict_of(r) in ('supports_pass','supports_decline')]
    right_verdict=sum((r['agent_verdict']=='supports_pass' and r['y_true']==0) or
                      (r['agent_verdict']=='supports_decline' and r['y_true']==1) for r in decisive)
    wrong_verdict=len(decisive)-right_verdict
    model_right=sum((model_verdict_of(r)=='supports_pass' and r['y_true']==0) or
                    (model_verdict_of(r)=='supports_decline' and r['y_true']==1) for r in model_decisive)
    model_wrong=len(model_decisive)-model_right
    inconclusive=[r for r in completed if r.get('agent_verdict')=='inconclusive']
    inconclusive_reasons=Counter(inconclusive_reason_of(r) for r in inconclusive)
    override_reasons=Counter(str(r.get('agent_verdict_override_reason'))
                             for r in gray if r.get('agent_verdict_override_reason'))
    finalize_outcomes=Counter(str(r.get('agent_finalize_outcome') or 'missing') for r in gray)

    nf_pass=sum(r['y_true']==0 and r['decision_state']=='PASS' for r in gray)
    ff_pass=sum(r['y_true']==1 and r['decision_state']=='PASS' for r in gray)
    f_review=sum(r['y_true']==1 and r['decision_state']=='REVIEW_HUMAN' for r in gray)
    n_review=sum(r['y_true']==0 and r['decision_state']=='REVIEW_HUMAN' for r in gray)
    f_decline=sum(r['y_true']==1 and r['decision_state']=='DECLINE' for r in gray)
    n_decline=sum(r['y_true']==0 and r['decision_state']=='DECLINE' for r in gray)
    f_not_pass=fraud-ff_pass
    n_not_pass=normal-nf_pass
    unexpected=sum(r['decision_state'] not in ('PASS','REVIEW_HUMAN','DECLINE') for r in gray)
    review_n=sum(r['decision_state']=='REVIEW_HUMAN' for r in gray)
    pass_n=sum(r['decision_state']=='PASS' for r in gray)
    review_reasons=Counter(r.get('route_reason') for r in gray
                           if r.get('decision_state')=='REVIEW_HUMAN')
    llmcalls=sum(int(r.get('agent_model_calls') or 0) for r in gray)
    toolcalls=sum(len(r.get('agent_tools_called') or []) for r in gray)
    forbidden_pass=[r['transaction_id'] for r in gray if r.get('decision_state')=='PASS' and
                    (r.get('agent_strength') not in ('E2','E3') or not r.get('agent_exclusion_evidence'))]
    ci=wilson(right_verdict,len(decisive))
    model_ci=wilson(model_right,len(model_decisive))
    evidence_sufficient_n=sum(bool(r.get('agent_evidence_sufficient')) for r in completed)
    strength_counts=Counter(str(r.get('agent_strength') or 'missing') for r in gray)
    evidence_source_counts=Counter(
        str(ev.get('source') or 'missing') for r in gray
        for ev in (r.get('agent_evidence') or []))
    verification_policy_counts=Counter(
        str(r.get('agent_verification_policy') or 'off') for r in gray)
    verification_evidence_n=sum(int(r.get('agent_verification_evidence_count') or 0)
                                for r in gray)
    verification_conflict_n=sum(bool(r.get('agent_verification_conflict')) for r in gray)
    simulated_m4_approval_n=sum(bool(r.get('agent_simulated_m4_approval')) for r in gray)
    verification_tool_calls=sum(
        1 for r in gray for tool in (r.get('agent_tools_called') or [])
        if tool in ('get_device_auth_evidence','get_beneficiary_verification',
                    'get_customer_confirmation'))

    def avg(key: str) -> float | None:
        values=[float(r[key]) for r in gray if isinstance(r.get(key),(int,float))]
        return round(sum(values)/len(values),3) if values else None

    res={
        'source_trace':str(trace_path),'sample_n':n,'synthetic_fraud_n':fraud,'synthetic_normal_n':normal,
        'llm_completed_transactions':len(completed),'llm_completion_rate':len(completed)/n,
        'llm_failed_or_missing_n':failed_n,
        'llm_model_calls':llmcalls,'tool_calls':toolcalls,
        # A. Agent 判断能力：原始模型结论 vs 结构化 Agent Verdict
        'agent_verdict_counts':dict(verdicts),
        'agent_model_verdict_counts':dict(model_verdicts),
        'decisive_verdict_n':len(decisive),
        'decisive_coverage':len(decisive)/n,
        'decisive_coverage_of_completed':len(decisive)/len(completed) if completed else None,
        'correct_decisive_verdict_n':right_verdict,
        'incorrect_decisive_verdict_n':wrong_verdict,
        'accuracy_among_decisive_verdicts':right_verdict/len(decisive) if decisive else None,
        'accuracy_among_decisive_verdicts_wilson95':ci,
        'model_decisive_verdict_n':len(model_decisive),
        'model_decisive_coverage':len(model_decisive)/n,
        'model_decisive_coverage_of_completed':len(model_decisive)/len(completed) if completed else None,
        'model_correct_decisive_verdict_n':model_right,
        'model_incorrect_decisive_verdict_n':model_wrong,
        'model_accuracy_among_decisive_verdicts':model_right/len(model_decisive) if model_decisive else None,
        'model_accuracy_among_decisive_verdicts_wilson95':model_ci,
        'model_supports_pass_n':sum(model_verdict_of(r)=='supports_pass' for r in completed),
        'model_supports_decline_n':sum(model_verdict_of(r)=='supports_decline' for r in completed),
        'structured_supports_pass_n':sum(r.get('agent_verdict')=='supports_pass' for r in completed),
        'structured_supports_decline_n':sum(r.get('agent_verdict')=='supports_decline' for r in completed),
        'agent_inconclusive_n':len(inconclusive),
        'agent_inconclusive_reason_counts':dict(inconclusive_reasons),
        'agent_verdict_override_reason_counts':dict(override_reasons),
        'agent_policy_override_n':sum(override_reasons.values()),
        'agent_evidence_sufficient_n':evidence_sufficient_n,
        'agent_strength_counts':dict(strength_counts),
        'agent_evidence_source_counts':dict(evidence_source_counts),
        'agent_verification_policy_counts':dict(verification_policy_counts),
        'agent_verification_evidence_n':verification_evidence_n,
        'agent_verification_conflict_n':verification_conflict_n,
        'agent_simulated_m4_approval_n':simulated_m4_approval_n,
        'verification_tool_calls':verification_tool_calls,
        'agent_finalize_outcome_counts':dict(finalize_outcomes),
        'agent_model_verdict_unknown_n':sum(model_verdict_of(r)=='legacy_unknown' for r in gray),
        # B. M4/M5 最终系统处置能力（灰区子集）
        'final_recall':f_not_pass/fraud if fraud else None,
        'final_fpr':n_not_pass/normal if normal else None,
        'final_precision':(f_not_pass/(f_not_pass+n_not_pass)
                           if (f_not_pass+n_not_pass) else None),
        'review_rate':review_n/n,
        'pass_rate':pass_n/n,
        'decline_rate':(f_decline+n_decline)/n,
        'fraud_interception_rate':f_not_pass/fraud if fraud else None,
        'normal_release_rate':nf_pass/normal if normal else None,
        'normal_pass_n':nf_pass,'fraud_pass_n_DANGEROUS':ff_pass,
        'fraud_review_n':f_review,'normal_review_n':n_review,
        'fraud_decline_n':f_decline,'normal_decline_n':n_decline,
        'final_binary_correct_disposition_rate':(nf_pass+f_not_pass)/n,
        'other_final_states_n':unexpected,
        'review_reason_counts':dict(review_reasons),
        'pass_without_verified_E2E3_exclusionary_evidence':forbidden_pass,
        'mean_agent_latency_ms':avg('agent_latency_ms'),
        'mean_llm_latency_ms':avg('llm_latency_ms'),
        'mean_tool_latency_ms':avg('tool_latency_ms'),
        'interpretation':('conditional accuracy ignores inconclusive/failed; final binary correctness '
                          'penalizes conservative reviews of legitimate transactions. Neither is a '
                          'calibrated model confidence. Raw model verdicts are reported separately from '
                          'the policy-validated Agent verdict and never grant PASS by themselves.')}
    name='AGENT_QUALITY_'+trace_path.resolve().parent.parent.name+'.json'
    out=trace_path.resolve().parent.parent/name
    out.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
    def fmt_counter(counter: Counter) -> str:
        if not counter: return '无'
        return '；'.join(f'{k}={v}' for k,v in sorted(counter.items(), key=lambda kv:(-kv[1],str(kv[0]))))
    md=['# M5 Agent 灰区交易调查结果','',f'- 输入：`{trace_path}`',
        f'- Agent 候选：{n} 笔，合成欺诈 {fraud}、正常 {normal}',
        f'- 真实 LLM 成功完成：{len(completed)}/{n} = {fmt(pct(len(completed),n))}',
        f'- 模型调用次数：{llmcalls}；工具调用次数：{toolcalls}',
        '', '## A. Agent 判断能力（原始判断与结构化结论分开）',
        f'- 原始模型结论分布：{fmt_counter(model_verdicts)}',
        f'- 结构化 Agent Verdict 分布：{fmt_counter(verdicts)}',
        f'- 结构化明确结论：{len(decisive)} 笔；覆盖率 {fmt(pct(len(decisive),n))}'
        f'（完成调查中 {fmt(pct(len(decisive),len(completed)))}）',
        f'- 结构化明确结论准确率：{fmt(pct(right_verdict,len(decisive)))}'
        + (f'；Wilson 95%区间 {ci[0]*100:.2f}%–{ci[1]*100:.2f}%' if ci else '（不可计算）'),
        f'- 原始模型明确结论：{len(model_decisive)} 笔；覆盖率 {fmt(pct(len(model_decisive),n))}'
        f'；准确率 {fmt(pct(model_right,len(model_decisive)))}'
        + (f'（Wilson 95% {model_ci[0]*100:.2f}%–{model_ci[1]*100:.2f}%）' if model_ci else '（不可计算）'),
        f'- 原始 supports_pass 被安全策略挡住：{override_reasons.get("insufficient_verified_exclusionary_evidence",0)} 笔；'
        f'无引用证据的明确结论：{override_reasons.get("decisive_without_cited_evidence",0)} 笔',
        f'- 有充分证据标记的结论：{evidence_sufficient_n}/{len(completed)}',
        f'- 不明确结论原因分布：{fmt_counter(inconclusive_reasons)}',
        f'- 最终化回合结果：{fmt_counter(finalize_outcomes)}',
        f'- Agent 证据等级分布：{fmt_counter(strength_counts)}',
        f'- Agent 证据来源分布：{fmt_counter(evidence_source_counts)}',
        f'- 核验策略分布：{fmt_counter(verification_policy_counts)}；'
        f'核验证据条数 {verification_evidence_n}；核验工具调用 {verification_tool_calls} 次',
        f'- 核验冲突：{verification_conflict_n} 笔；模拟 M4 审批标记：{simulated_m4_approval_n} 笔',
        '', '## B. M4/M5 最终系统处置能力（灰区子集）',
        f'- Recall（欺诈未 PASS）：{fmt(pct(f_not_pass,fraud))}；FPR（正常被拦）：{fmt(pct(n_not_pass,normal))}'
        f'；Precision：{fmt(pct(f_not_pass,f_not_pass+n_not_pass) if (f_not_pass+n_not_pass) else None)}',
        f'- Review Rate：{fmt(pct(review_n,n))}；PASS Rate：{fmt(pct(pass_n,n))}'
        f'；DECLINE Rate：{fmt(pct(f_decline+n_decline,n))}',
        f'- 灰区欺诈最终被拦截：{f_not_pass}/{fraud} = {fmt(pct(f_not_pass,fraud))}',
        f'- 灰区正常交易最终 PASS：{nf_pass}/{normal} = {fmt(pct(nf_pass,normal))}',
        f'- 错误放行欺诈：{ff_pass} 笔（安全关键）',
        f'- 灰区最终二分类正确处置率：{fmt(pct(nf_pass+f_not_pass,n))}'
        '（正常交易被保守审核不计为正确区分）',
        f'- 人工审核触发原因：{fmt_counter(review_reasons)}',
        f'- 无 E2/E3 排除证据却 PASS 的交易：{len(forbidden_pass)} 笔',
        f'- 平均耗时：Agent {res["mean_agent_latency_ms"]} ms；LLM {res["mean_llm_latency_ms"]} ms；'
        f'Tool {res["mean_tool_latency_ms"]} ms', '',
        '**注意：**“明确结论中的准确率”排除 inconclusive/failed，必须同时看覆盖率。',
        '`inconclusive` 不是模型判断错误；信息不足时它是合法结论。',
        '全部转人工也不能解释为 Agent 判断正确：正常交易被审核是治理成本，不是 Agent 功劳。',
        '若 `llm_completed_transactions = 0`，以上不是大模型测试成绩，不可用于声称 Agent 正确率。',
        '默认 E1 证据不允许直接 PASS，因此正常交易放行率可能是 0；这反映治理限制而非单纯 LLM 能力。',
        '原始模型结论只用于评价模型判断；最终 PASS 仍由 M4 fuse 的 E2/E3 + 排除性证据门槛决定。', '']
    if res['agent_model_verdict_unknown_n']:
        md.insert(4, f'- 旧 trace 缺少 agent_model_verdict：{res["agent_model_verdict_unknown_n"]} 笔，'
                      '原始模型结论无法恢复，相关原始指标仅作“未知”统计。')
    out.with_suffix('.md').write_text('\n'.join(md),encoding='utf-8')
    print('\n=== AGENT QUALITY ===')
    for v in md[2:]:print(v)
    print('报告:',out)
    return res

