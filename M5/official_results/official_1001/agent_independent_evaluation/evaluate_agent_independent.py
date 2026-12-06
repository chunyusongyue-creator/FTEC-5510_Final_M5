"""Independent evaluation of the Old V1 Legacy + opt2 agent judgements (read-only).

Re-runnable after D3 investigations: it always recomputes from the frozen
candidate/result/label files and never calls an API, never retrains, never edits
any experiment artefact.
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
DS_ROOT = ROOT / 'M5' / 'official_datasets'
OUT = RUN / 'agent_independent_evaluation'
LEGACY_HASH = '9cda27d457fef7eb8b0a8f1bce52d685021c8c1b04b2ca6af7ea5e3f32eef93c'
DATASETS = [('D1', 'new_d1', 'D1_agent_candidates.csv'),
            ('D2', 'new_d2', 'D2_agent_candidates.csv'),
            ('D3', 'new_d3', 'D3_agent_candidates.csv')]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_labels(name: str) -> pd.DataFrame:
    p = DS_ROOT / name / 'm1' / 'data' / 'test' / 'labels.csv'
    df = pd.read_csv(p)
    col = 'is_fraud_synthetic' if 'is_fraud_synthetic' in df.columns else 'ground_truth'
    return df.rename(columns={col: 'ground_truth'})[['transaction_id', 'ground_truth']]


def load_results(tag: str) -> tuple[dict, list]:
    d = RUN / f'{tag}_opt2_v1_score_results'
    if not d.exists():
        return {}, []
    recs, files = {}, []
    for f in sorted(d.glob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        tid = str(r.get('transaction_id'))
        recs[tid] = r
        files.append(f)
    return recs, files


def classify(rec: dict | None) -> tuple[str, str]:
    """(agent_verdict, technical_status)."""
    if rec is None:
        return 'NOT_RUN', 'not_investigated'
    if rec.get('error'):
        return 'TECHNICAL_FAILURE', 'failed'
    label = str(rec.get('reference_label', '')).upper()
    if label in ('NORMAL', 'FRAUD'):
        return label, 'valid'
    if label == 'UNCERTAIN':
        return 'UNCERTAIN', 'valid'
    return 'UNCERTAIN', 'valid'


def metrics(rows: pd.DataFrame) -> dict:
    n = len(rows)
    if n == 0:
        return {}
    gt = rows.ground_truth.astype(int)
    v = rows.agent_verdict
    tp = int(((v == 'FRAUD') & (gt == 1)).sum())
    tn = int(((v == 'NORMAL') & (gt == 0)).sum())
    fp = int(((v == 'FRAUD') & (gt == 0)).sum())
    fn = int(((v == 'NORMAL') & (gt == 1)).sum())
    unc = int((v == 'UNCERTAIN').sum())
    failed = int((v == 'TECHNICAL_FAILURE').sum())
    missing = int((v == 'NOT_RUN').sum())
    valid = n - failed - missing
    if missing == n:                      # dataset not investigated yet: metrics are NA, not zero
        row = dict(Dataset=rows.dataset.iloc[0] if 'dataset' in rows else '', Total=n,
                   Valid=0, Failed=0, Missing=n, TP=None, TN=None, FP=None, FN=None,
                   UNCERTAIN=None, Correct=None, Wrong=None, Overall_Accuracy=None,
                   Conditional_Accuracy=None, Recall=None, Specificity=None, FPR=None,
                   Fraud_Misjudged_as_NORMAL_Rate=None, Precision=None, F1=None, Coverage=None,
                   Technical_Success_Rate=None, Conditional_Recall=None, Conditional_FPR=None,
                   Conditional_F1=None)
        return row
    pos = int((gt == 1).sum()); neg = n - pos
    decided = tp + tn + fp + fn
    div = lambda a, b: (a / b) if b else None
    precision = div(tp, tp + fp)
    recall = div(tp, pos)
    return dict(
        Dataset=rows.dataset.iloc[0] if 'dataset' in rows else '', Total=n, Valid=valid,
        Failed=failed, Missing=missing, TP=tp, TN=tn, FP=fp, FN=fn, UNCERTAIN=unc,
        Correct=tp + tn, Wrong=fp + fn,
        Overall_Accuracy=div(tp + tn, n), Conditional_Accuracy=div(tp + tn, decided),
        Recall=recall, Specificity=div(tn, neg), FPR=div(fp, neg),
        Fraud_Misjudged_as_NORMAL_Rate=div(fn, pos), Precision=precision,
        F1=div(2 * precision * recall, (precision + recall)) if precision and recall else None,
        Coverage=div(decided, n), Technical_Success_Rate=div(valid, n),
        Conditional_Recall=div(tp, tp + fn), Conditional_FPR=div(fp, fp + tn),
        Conditional_F1=(div(2 * tp, 2 * tp + fp + fn)))


def md_table(df):
    cols = [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append('NA' if v != v else f'{v:.4f}')
            else:
                cells.append('' if v is None else str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    OUT.mkdir(parents=True, exist_ok=True)
    has_history = (OUT / 'agent_metrics_by_dataset.csv').exists()
    dest = OUT / f'run_{stamp}' if has_history else OUT
    dest.mkdir(parents=True, exist_ok=True)

    detail, conf_rows, metric_rows, integrity, sources = [], [], [], {}, {}
    for tag, name, cand_name in DATASETS:
        cand_p = RUN / cand_name
        lab = load_labels(name)
        cand = pd.read_csv(cand_p) if cand_p.exists() else pd.DataFrame(columns=['transaction_id'])
        ids = [str(x) for x in cand.transaction_id]
        recs, files = load_results(tag)
        sources.update({str(cand_p.relative_to(ROOT)): sha(cand_p) if cand_p.exists() else None,
                        str(DS_ROOT / name / 'm1' / 'data' / 'test' / 'labels.csv'):
                            sha(DS_ROOT / name / 'm1' / 'data' / 'test' / 'labels.csv')})
        for f in files[:1]:
            sources[str(f.relative_to(ROOT))] = 'per-file hashes omitted (one sample)'
        integrity[tag] = dict(
            candidates=len(ids), duplicate_candidate_ids=len(ids) - len(set(ids)),
            missing_records=len([t for t in ids if t not in recs]),
            extra_records=len([t for t in recs if t not in set(ids)]),
            labels_matched=len([t for t in ids if t in set(lab.transaction_id)]),
            status=('NOT_RUN' if not recs else
                    ('COMPLETE' if all(t in recs for t in ids) and len(recs) == len(ids)
                     else 'PARTIAL')))
        labmap = dict(zip(lab.transaction_id.astype(str), lab.ground_truth))
        for tid in ids:
            rec = recs.get(tid)
            verdict, tech = classify(rec)
            gt = int(labmap.get(tid, 0))
            correct = None
            if verdict in ('NORMAL', 'FRAUD'):
                correct = int((verdict == 'FRAUD') == (gt == 1))
            detail.append(dict(dataset=tag, transaction_id=tid, ground_truth=gt,
                               agent_verdict=verdict, technical_status=tech, is_correct=correct,
                               error_category=(rec or {}).get('error') and
                               str((rec or {}).get('error')).split(':')[0] or
                               ('not_investigated' if rec is None else
                                ('uncertain' if verdict == 'UNCERTAIN' else '')),
                               config_hash=(rec or {}).get('config_hash'),
                               optimization_version=(rec or {}).get('optimization_version')))
        rows = pd.DataFrame([r for r in detail if r['dataset'] == tag])
        m = metrics(rows)
        if m:
            metric_rows.append(m)
        for gt in (0, 1):
            sub = rows[rows.ground_truth == gt]
            conf_rows.append(dict(dataset=tag, ground_truth=gt, n=len(sub),
                                  NORMAL=int((sub.agent_verdict == 'NORMAL').sum()),
                                  FRAUD=int((sub.agent_verdict == 'FRAUD').sum()),
                                  UNCERTAIN=int((sub.agent_verdict == 'UNCERTAIN').sum()),
                                  TECHNICAL_FAILURE=int((sub.agent_verdict == 'TECHNICAL_FAILURE').sum()),
                                  NOT_RUN=int((sub.agent_verdict == 'NOT_RUN').sum())))
    det = pd.DataFrame(detail)
    done = det[det.agent_verdict != 'NOT_RUN']
    if len(done):
        mm = metrics(done.assign(dataset='ALL_INVESTIGATED'))
        mm['Dataset'] = 'ALL_INVESTIGATED'
        metric_rows.append(mm)
        for gt in (0, 1):
            sub = done[done.ground_truth == gt]
            conf_rows.append(dict(dataset='ALL_INVESTIGATED', ground_truth=gt, n=len(sub),
                                  NORMAL=int((sub.agent_verdict == 'NORMAL').sum()),
                                  FRAUD=int((sub.agent_verdict == 'FRAUD').sum()),
                                  UNCERTAIN=int((sub.agent_verdict == 'UNCERTAIN').sum()),
                                  TECHNICAL_FAILURE=int((sub.agent_verdict == 'TECHNICAL_FAILURE').sum()),
                                  NOT_RUN=0))
    mdf = pd.DataFrame(metric_rows)
    cols = ['Dataset', 'Total', 'Valid', 'Failed', 'Missing', 'TP', 'TN', 'FP', 'FN', 'UNCERTAIN',
            'Correct', 'Wrong', 'Overall_Accuracy', 'Conditional_Accuracy', 'Recall', 'Specificity',
            'FPR', 'Fraud_Misjudged_as_NORMAL_Rate', 'Precision', 'F1', 'Coverage',
            'Technical_Success_Rate', 'Conditional_Recall', 'Conditional_FPR', 'Conditional_F1']
    mdf = mdf[[c for c in cols if c in mdf.columns]]
    mdf.to_csv(dest / 'agent_metrics_by_dataset.csv', index=False)
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(dest / 'agent_confusion_matrix.csv', index=False)
    det.to_csv(dest / 'agent_transaction_details.csv', index=False)

    # cross-dataset comparison (percentage-point deltas, never averaged percentages)
    pairs = [('D1', 'D2', 'D2_vs_D1'), ('D2', 'D3', 'D3_vs_D2')]
    by = {r['Dataset']: r for r in metric_rows}
    cross = []
    for a, b, label in pairs:
        if a in by and b in by:
            row = dict(comparison=label)
            for k in ('Overall_Accuracy', 'Conditional_Accuracy', 'Recall', 'FPR',
                      'Fraud_Misjudged_as_NORMAL_Rate', 'Coverage', 'Technical_Success_Rate'):
                va, vb = by[a].get(k), by[b].get(k)
                row[f'{a}_{k}'] = va
                row[f'{b}_{k}'] = vb
                row[f'delta_pp_{k}'] = None if va is None or vb is None else round((vb - va) * 100, 2)
            cross.append(row)
    pd.DataFrame(cross).to_csv(dest / 'agent_cross_dataset_comparison.csv', index=False)

    # error summary
    err = (det.assign(category=det.apply(
        lambda r: 'technical_failure' if r.technical_status == 'failed' else
        ('uncertain' if r.agent_verdict == 'UNCERTAIN' else
         ('not_run' if r.agent_verdict == 'NOT_RUN' else
          ('false_negative' if r.is_correct == 0 and r.ground_truth == 1 else
           ('false_positive' if r.is_correct == 0 and r.ground_truth == 0 else 'correct')))), axis=1))
        .groupby(['dataset', 'ground_truth', 'category']).size().reset_index(name='count'))
    err.to_csv(dest / 'agent_error_summary.csv', index=False)

    meta = dict(run_id='official_1001', generated_utc=stamp,
                agent='Old V1 Legacy (reference_label)', optimization_version='opt2',
                config_hash=LEGACY_HASH, source_files=sources, integrity=integrity,
                datasets={t: dict(status=integrity[t]['status'],
                                  candidates=integrity[t]['candidates']) for t, _, _ in DATASETS},
                metric_definitions=dict(
                    TP='real fraud judged FRAUD', TN='real normal judged NORMAL',
                    FN='real fraud explicitly judged NORMAL',
                    Overall_Accuracy='(TP+TN)/all candidates',
                    Conditional_Accuracy='(TP+TN)/(TP+TN+FP+FN)',
                    Recall='TP/all real fraud', Specificity='TN/all real normal',
                    FPR='FP/all real normal', Coverage='(TP+TN+FP+FN)/all candidates',
                    Technical_Success_Rate='valid investigations/all candidates',
                    UNCERTAIN='valid but not decided; excluded from Conditional_*',
                    technical_failure='error record; never counted as a valid UNCERTAIN'),
                caveat='Agent-only evaluation. Simulated human labels, feedback sampling and ML '
                       'models are not used. D3 metrics are NA until investigations exist.')
    (dest / 'evaluation_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                   encoding='utf-8')
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
        wb = Workbook(); wb.remove(wb.active)

        def add(title, df):
            ws = wb.create_sheet(title)
            if df is None or len(df) == 0:
                ws.append(['status']); ws.append(['no data'])
                return
            ws.append(list(df.columns))
            for row in df.itertuples(index=False):
                ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])
            ws.freeze_panes = 'A2'
            for c in ws[1]:
                c.fill = PatternFill('solid', fgColor='17365D'); c.font = Font(bold=True, color='FFFFFF')
                c.alignment = Alignment(wrap_text=True)
            for j, col in enumerate(df.columns, 1):
                ws.column_dimensions[get_column_letter(j)].width = max(12, min(24, len(str(col)) + 4))
                if any(k in str(col) for k in ('Accuracy', 'Recall', 'Rate', 'FPR', 'Coverage')):
                    for cell in ws[get_column_letter(j)][1:]:
                        cell.number_format = '0.00%'

        add('Summary', mdf[['Dataset', 'Total', 'Valid', 'Failed', 'Overall_Accuracy',
                            'Recall', 'FPR', 'Coverage']])
        add('Agent Metrics', mdf)
        add('Confusion Matrix', conf)
        add('Cross Dataset', pd.DataFrame(cross))
        add('Error Summary', err)
        add('Transaction Details', det)
        add('Metric Definitions', pd.DataFrame([{'metric': k, 'definition': v}
                                                for k, v in meta['metric_definitions'].items()]))
        add('Metadata', pd.DataFrame([{'key': k, 'value': json.dumps(v, ensure_ascii=False)
                                       if isinstance(v, (dict, list)) else v}
                                      for k, v in meta.items()]))
        wb.save(dest / 'Agent_Independent_Evaluation.xlsx')
        xlsx_ok = True
    except Exception as exc:  # noqa: BLE001
        print('xlsx skipped:', exc)
        xlsx_ok = False

    md = [f'# Agent 独立判断能力评价（{stamp}）', '',
          f'- run_id: official_1001；Agent: Old V1 Legacy；optimization: opt2；config_hash: {LEGACY_HASH}',
          '- 仅使用 Agent 的 reference_label 与真实标签；不使用模拟人工、反馈抽样或 ML 模型。', '',
          '## 数据完整性', '']
    for t, _, _ in DATASETS:
        i = integrity[t]
        md.append(f"- {t}: 候选 {i['candidates']}，缺失 {i['missing_records']}，"
                  f"多余 {i['extra_records']}，重复 {i['duplicate_candidate_ids']}，状态 {i['status']}")
    md += ['', '## 混淆矩阵', '', md_table(conf), '', '## 指标', '',
           md_table(mdf), '', '## 结论', '']
    d1 = by.get('D1'); d2 = by.get('D2')
    if d1 and d2:
        md.append(f"- D1→D2：Overall {d1['Overall_Accuracy']:.3f}→{d2['Overall_Accuracy']:.3f}，"
                  f"Recall {d1['Recall']:.3f}→{d2['Recall']:.3f}，FPR {d1['FPR']:.3f}→{d2['FPR']:.3f}，"
                  f"Coverage {d1['Coverage']:.3f}→{d2['Coverage']:.3f}")
        md.append('- 两集表现方向一致但召回偏低、FPR 偏高，Agent 倾向保守放行建议（NORMAL 占多数）。')
    md += ['', '## 局限', '',
           '- D3 尚未调查，指标为 NA，未用 ML 预测替代。',
           '- UNCERTAIN 与技术失败均未计入有效决策；Overall Accuracy 分母仍为全部候选交易。',
           '- 未做显著性检验；样本量下差异只能作方向性解读。']
    (dest / 'agent_evaluation_report.md').write_text('\n'.join(md), encoding='utf-8')

    print(json.dumps({'dest': str(dest), 'xlsx': xlsx_ok,
                      'metrics': {r['Dataset']: {k: r.get(k) for k in
                                                 ('Total', 'Valid', 'Failed', 'TP', 'TN', 'FP', 'FN',
                                                  'UNCERTAIN', 'Overall_Accuracy', 'Recall', 'FPR',
                                                  'Coverage')}
                                  for r in metric_rows}}, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
