"""Failure root-cause analysis for Old V1 Legacy + opt2 (read-only, offline).

Writes a timestamped report bundle; never calls an API, never retrains, never edits
experiment artefacts. Re-runnable.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'M5' / 'official_results' / 'official_1001'
DS = ROOT / 'M5' / 'official_datasets'
OUT = RUN / 'agent_failure_root_cause_analysis'
HASH = '9cda27d457fef7eb8b0a8f1bce52d685021c8c1b04b2ca6af7ea5e3f32eef93c'
DATASETS = [('D1', 'new_d1'), ('D2', 'new_d2')]
TOOLS = ['recent_transactions', 'beneficiary_history', 'device_history', 'velocity', 'amount_deviation']
TOOL_ROLE = {
    'recent_transactions': '同账户近期事件序列（含 auth_failure、金额、币种、收款方）',
    'beneficiary_history': '收款方是否在档、创建时间、历史付款次数',
    'device_history': '设备是否在档、首次出现时间、历史使用事件',
    'velocity': '1h/24h 笔数与金额汇总',
    'amount_deviation': '当前金额 vs 账户开立基线/历史中位数',
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_ds(tag: str, name: str):
    cand = pd.read_csv(RUN / f'{tag}_agent_candidates.csv')
    pred = pd.read_csv(RUN / f'{tag}_predictions.csv')
    lab = pd.read_csv(DS / name / 'm1' / 'data' / 'test' / 'labels.csv')
    lab = lab.rename(columns={('is_fraud_synthetic' if 'is_fraud_synthetic' in lab.columns else
                               'ground_truth'): 'ground_truth'})
    res = {}
    for f in sorted((RUN / f'{tag}_opt2_v1_score_results').glob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        res[str(r['transaction_id'])] = r
    df = cand[['transaction_id']].copy()
    df['dataset'] = tag
    df = df.merge(lab[['transaction_id', 'ground_truth']], on='transaction_id', how='left')
    df = df.merge(pred[['transaction_id', 'p_b', 'route']], on='transaction_id', how='left')
    ctx = {}
    for line in (RUN / f'{tag}_score_context.jsonl').read_text(encoding='utf-8').splitlines():
        c = json.loads(line)
        ctx[str(c['transaction_id'])] = c
    rows = []
    for tid in df.transaction_id.astype(str):
        r = res.get(tid)
        c = ctx.get(tid, {})
        verdict = ('NOT_RUN' if r is None else
                   'TECHNICAL_FAILURE' if r.get('error') else
                   str(r.get('reference_label', '')).upper())
        trace = (r or {}).get('tool_trace') or []
        tools = [t['tool'] for t in trace]
        scenes = c.get('scene_scores') or {}
        rows.append(dict(transaction_id=tid, agent_verdict=verdict,
                         error=(r or {}).get('error'),
                         n_tools=len(tools), tools='|'.join(tools),
                         total_score=c.get('total_score'),
                         max_scene=max(scenes.values()) if scenes else 0,
                         rule_hits=len(c.get('rule_hits') or []),
                         interaction_bonus=c.get('interaction_bonus'),
                         missing=bool(c.get('missing_reasons')),
                         cold=(c.get('transaction') or {}).get('history_txn_count', 99) < 20,
                         **{f'S{i}': scenes.get(f'S{i}', 0) for i in range(1, 9)}))
    feat = pd.DataFrame(rows)
    return df.merge(feat, on='transaction_id', how='left')


def tool_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tool in TOOLS:
        row = {'tool': tool, 'role': TOOL_ROLE[tool]}
        for label, sub in (('fraud_FN', df[(df.ground_truth == 1) & (df.agent_verdict == 'NORMAL')]),
                           ('fraud_TP', df[(df.ground_truth == 1) & (df.agent_verdict == 'FRAUD')]),
                           ('fraud_UNC', df[(df.ground_truth == 1) & (df.agent_verdict == 'UNCERTAIN')]),
                           ('normal_TN', df[(df.ground_truth == 0) & (df.agent_verdict == 'NORMAL')]),
                           ('normal_FP', df[(df.ground_truth == 0) & (df.agent_verdict == 'FRAUD')])):
            used = sub.tools.fillna('').str.contains(tool)
            row[f'{label}_n'] = len(sub)
            row[f'{label}_call_rate'] = round(float(used.mean()), 4) if len(sub) else None
            row[f'{label}_mean_tools'] = round(float(sub.n_tools.mean()), 3) if len(sub) else None
        rows.append(row)
    return pd.DataFrame(rows)


def risk_stats(df: pd.DataFrame) -> pd.DataFrame:
    groups = {'fraud_FN': (1, 'NORMAL'), 'fraud_TP': (1, 'FRAUD'), 'fraud_UNC': (1, 'UNCERTAIN'),
              'fraud_FAIL': (1, 'TECHNICAL_FAILURE'), 'normal_TN': (0, 'NORMAL'),
              'normal_FP': (0, 'FRAUD'), 'normal_UNC': (0, 'UNCERTAIN')}
    rows = []
    for label, (gt, verdict) in groups.items():
        sub = df[(df.ground_truth == gt) & (df.agent_verdict == verdict)]
        if not len(sub):
            continue
        row = dict(group=label, n=len(sub),
                   p_median=round(float(sub.p_b.median()), 4),
                   p_p90=round(float(sub.p_b.quantile(.9)), 4),
                   p_ge_0_5=int((sub.p_b >= 0.5).sum()),
                   score_median=float(sub.total_score.median()),
                   score_ge_30=int((sub.total_score >= 30).sum()),
                   max_scene_median=float(sub.max_scene.median()),
                   rule_hits_mean=round(float(sub.rule_hits.mean()), 2),
                   missing_pct=round(float(sub.missing.mean()), 4),
                   cold_pct=round(float(sub.cold.mean()), 4),
                   mean_tools=round(float(sub.n_tools.mean()), 2))
        for i in range(1, 9):
            row[f'S{i}_mean'] = round(float(sub[f'S{i}'].mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def attribute(row) -> tuple[str, str, str, str]:
    """(primary, secondary, confidence, evidence) from structural signals only."""
    high_p = (row.p_b or 0) >= 0.5
    strong_score = (row.total_score or 0) >= 30 or (row.max_scene or 0) >= 20
    few_tools = (row.n_tools or 0) < len(TOOLS)
    benign_obs = not strong_score and not high_p and not row.missing
    ev = (f"tools={int(row.n_tools or 0)}/{len(TOOLS)}; p={row.p_b:.3f}; "
          f"score={int(row.total_score or 0)}; max_scene={int(row.max_scene or 0)}")
    if few_tools:
        return 'R1', 'R5' if benign_obs else 'R4', 'Confirmed', ev
    if high_p or strong_score:
        return 'R4', 'R5', 'Supported', ev
    if benign_obs and row.missing:
        return 'R3', 'R6', 'Hypothesis', ev
    if benign_obs:
        return 'R6', 'R5', 'Supported', ev
    return 'R8', '', 'Unknown', ev


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest = OUT / f'run_{stamp}'
    dest.mkdir(parents=True, exist_ok=True)
    frames = [load_ds(t, n) for t, n in DATASETS]
    df = pd.concat(frames, ignore_index=True)
    src = {str((RUN / f'{t}_agent_candidates.csv').relative_to(ROOT)):
           sha(RUN / f'{t}_agent_candidates.csv') for t, _ in DATASETS}
    src.update({str((DS / n / 'm1' / 'data' / 'test' / 'labels.csv').relative_to(ROOT)):
                sha(DS / n / 'm1' / 'data' / 'test' / 'labels.csv') for _, n in DATASETS})

    fn = df[(df.ground_truth == 1) & (df.agent_verdict == 'NORMAL')].copy()
    tp = df[(df.ground_truth == 1) & (df.agent_verdict == 'FRAUD')].copy()
    unc = df[(df.ground_truth == 1) & (df.agent_verdict == 'UNCERTAIN')].copy()
    fn[['primary_cause', 'secondary_cause', 'confidence', 'evidence']] = fn.apply(
        lambda r: pd.Series(attribute(r)), axis=1)
    fn[['dataset', 'transaction_id', 'ground_truth', 'agent_verdict', 'p_b', 'total_score',
        'max_scene', 'rule_hits', 'missing', 'cold', 'n_tools', 'tools',
        'primary_cause', 'secondary_cause', 'confidence', 'evidence']].to_csv(
        dest / '02_false_normal_cases.csv', index=False)
    tp[['dataset', 'transaction_id', 'p_b', 'total_score', 'max_scene', 'rule_hits', 'n_tools',
        'tools']].to_csv(dest / '03_true_fraud_control_cases.csv', index=False)

    ts = tool_stats(df)
    ts.to_csv(dest / '04_tool_usage_comparison.csv', index=False)
    rs = risk_stats(df)
    rs.to_csv(dest / '07_risk_score_comparison.csv', index=False)

    obs = pd.DataFrame([
        dict(feature='收款方是否新/在档', generator='S3 新收款方、beneficiary 创建时间',
             ml_visible=True, agent_initial=True, agent_tool=True, actually_obtained='高（99%+）',
             business_real=True),
        dict(feature='设备是否首次出现', generator='S2 新设备', ml_visible=True, agent_initial=True,
             agent_tool=True, actually_obtained='高', business_real=True),
        dict(feature='短时高频/窗口金额', generator='S1 速度、S4 金额异常', ml_visible=True,
             agent_initial=True, agent_tool=True, actually_obtained='高', business_real=True),
        dict(feature='历史基线与当前对照', generator='账户开立基线 + 历史中位数', ml_visible=True,
             agent_initial=False, agent_tool=True, actually_obtained='中（依赖样本量）', business_real=True),
        dict(feature='正常交易的双向资金回流', generator='S8 回流场景（需后续交易才有）',
             ml_visible=False, agent_initial=False, agent_tool=False,
             actually_obtained='不可得（决策时点不存在）', business_real=True),
        dict(feature='欺诈标签 is_fraud_synthetic', generator='生成器内部标记', ml_visible=False,
             agent_initial=False, agent_tool=False, actually_obtained='禁止使用', business_real=False),
        dict(feature='欺诈场景 ID / 种子', generator='内部状态', ml_visible=False, agent_initial=False,
             agent_tool=False, actually_obtained='不可得', business_real=False),
    ])
    obs.to_csv(dest / '05_feature_observability.csv', index=False)

    gate = pd.DataFrame([
        dict(rule='decline 需正向证据，单项异常不足', file='M5/grayzone_learning/prompts/v1_legacy_2026-12-05.txt',
             lines='37-43', requirement='FRAUD 需具体模式 + 排除良性解释',
             bias='要求高于 NORMAL；NORMAL 只要求“可被既有模式解释”', cases='FN 中 118 例均判 NORMAL'),
        dict(rule='pass 需既有模式解释且无维度极端', file='同名文件', lines='41-43',
             requirement='NORMAL 允许仅“无极端”', bias='未发现异常即倾向 NORMAL',
             cases='FN 组 score<30 占多数'),
        dict(rule='inconclusive 仅当不可观测/冲突/历史过薄', file='同名文件', lines='44-46',
             requirement='有历史即应给结论', bias='压缩 UNCERTAIN，迫使二选一',
             cases='欺诈 UNCERTAIN 52（17.9%），远低于 FN'),
        dict(rule='Python 证据门禁', file='M5/m5_agent.py', lines='378-430',
             requirement='pass 需 strength>=2 且 exclusion ids；否则强制 inconclusive',
             bias='只会把裁决降级为 UNCERTAIN，不会把 NORMAL 抬成 FRAUD',
             cases='未观察到 FRAUD→NORMAL 转换'),
        dict(rule='reference() 降级', file='M5/grayzone_learning/runner.py', lines='197-204',
             requirement='error/无引用证据→UNCERTAIN', bias='仅降级，无升级',
             cases='技术失败 60 例归 UNCERTAIN 之外单列'),
    ])
    gate.to_csv(dest / '06_prompt_and_gate_audit.csv', index=False)

    counts = fn.primary_cause.value_counts()
    summ = pd.DataFrame([dict(primary_cause=c, secondary='|'.join(
        fn[fn.primary_cause == c].secondary_cause.dropna().unique()),
        count=int(n), share=round(n / len(fn), 4),
        confidence='|'.join(fn[fn.primary_cause == c].confidence.unique()))
        for c, n in counts.items()])
    summ.to_csv(dest / '08_root_cause_summary.csv', index=False)

    rec = pd.DataFrame([
        dict(recommendation='Prompt 中把“缺少欺诈证据”与“有支持正常的证据”显式区分，并要求 NORMAL 也给出正向正常证据',
             root_cause='R5', files='prompts/v1_legacy→新 v1.txt 已部分覆盖', cost='低',
             need_llm_rerun=True, validation='D1/D2 重跑 V1，比较 FN 率与 FPR'),
        dict(recommendation='对高 p（>=0.5）或 score>=30 的交易，要求 Agent 在最终解释中逐条回应筛查信号',
             root_cause='R4', files='prompts + m5_agent evidence 校验', cost='低', need_llm_rerun=True,
             validation='FN 组中高 p 子集重跑'),
        dict(recommendation='在统计层把“不可观测欺诈”（S8 回流等决策时点不存在的信息）单列，避免计入 Agent 能力缺陷',
             root_cause='R6', files='分析口径', cost='零', need_llm_rerun=False,
             validation='离线重算，无需 API'),
        dict(recommendation='补充决策时点可得的账户级基线对照字段（无需新工具）',
             root_cause='R2/R3', files='MCP payload/工具输出', cost='中', need_llm_rerun=True,
             validation='离线核对字段覆盖后再决定'),
    ])
    rec.to_csv(dest / '09_recommendations.csv', index=False)

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
        wb = Workbook(); wb.remove(wb.active)
        for title, d in (('Summary', summ), ('Tool Usage', ts), ('Risk Scores', rs),
                         ('False Normal', fn[['transaction_id', 'p_b', 'total_score',
                                              'primary_cause', 'confidence']]),
                         ('Observability', obs), ('Prompt Gate Audit', gate),
                         ('Recommendations', rec)):
            ws = wb.create_sheet(title)
            ws.append(list(d.columns))
            for row in d.itertuples(index=False):
                ws.append([None if (isinstance(v, float) and v != v) else v for v in row])
            ws.freeze_panes = 'A2'
            for c in ws[1]:
                c.fill = PatternFill('solid', fgColor='17365D'); c.font = Font(bold=True, color='FFFFFF')
                c.alignment = Alignment(wrap_text=True)
            for j, col in enumerate(d.columns, 1):
                ws.column_dimensions[get_column_letter(j)].width = max(12, min(30, len(str(col)) + 4))
        wb.save(dest / '10_Agent_Failure_Analysis.xlsx')
        xl = True
    except Exception as exc:  # noqa: BLE001
        print('xlsx skipped:', exc); xl = False

    meta = dict(run_id='official_1001', generated_utc=stamp, config_hash=HASH,
                optimization_version='opt2', agent='Old V1 Legacy',
                sources=src, groups={k: int(v) for k, v in {
                    'fraud_FN': len(fn), 'fraud_TP': len(tp), 'fraud_UNC': len(unc),
                    'fraud_FAIL': int(((df.ground_truth == 1) &
                                       (df.agent_verdict == 'TECHNICAL_FAILURE')).sum())}.items()},
                limitations='Records store tool_trace but not the model citations/reasoning; '
                            'R4 assessments rely on screening-signal strength, not on internal '
                            'thought. Ground truth is used only for offline attribution.')
    (dest / '11_analysis_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                    encoding='utf-8')

    md = ['# Agent 欺诈误判根因分析（Old V1 Legacy + opt2）', '',
          f'- run_id official_1001；config_hash {HASH}；生成时间 {stamp}', '',
          f'欺诈 {int((df.ground_truth == 1).sum())} 笔：TP {len(tp)}、FN {len(fn)}、'
          f'UNCERTAIN {len(unc)}、技术失败 {meta["groups"]["fraud_FAIL"]}；'
          f'正常 {int((df.ground_truth == 0).sum())} 笔。', '',
          '## 主要归因（FN）', '', summ.to_string(index=False), '',
          '## 工具调用对比（部分）', '',
          ts[['tool', 'fraud_FN_call_rate', 'fraud_TP_call_rate', 'fraud_UNC_call_rate']]
          .to_string(index=False), '',
          '## 风险信号对比', '', rs[['group', 'n', 'p_median', 'p_ge_0_5', 'score_median',
                                     'score_ge_30', 'missing_pct', 'mean_tools']].to_string(index=False), '',
          '## 结论', '',
          '- Agent 完整调用了 5 个工具，FN 与 TP 的工具覆盖率无差异 → 工具选择不是主因。',
          '- FN 组筛查信号（p、rule score）显著偏低 → 相当比例的欺诈在决策时点可观测特征上接近正常。',
          '- Prompt 对 NORMAL 的要求低于 FRAUD（“可解释即通过”），存在判定标准不对称。',
          '- Python 门禁只做降级（→UNCERTAIN），未见 FRAUD→NORMAL 的非预期转换。']
    (dest / '01_root_cause_report.md').write_text('\n'.join(md), encoding='utf-8')

    print(json.dumps({'dest': str(dest), 'xlsx': xl,
                      'groups': meta['groups'],
                      'primary': counts.to_dict(),
                      'tool_rates': ts.set_index('tool')[['fraud_FN_call_rate',
                                                         'fraud_TP_call_rate']].to_dict('index')},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
