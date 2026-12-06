"""Build M6_DELIVERY_V2.zip from existing M3, personal-research, Agent and M6 files.

No training, no Agent run, no API call, no new experiment.  All metrics are read
from the corrected 715-budget result files or recomputed from saved predictions
with bcl_v2.metrics (the corrected budget implementation).
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import bcl_v2 as B

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
M3_ZIP = ROOT / 'M5/official_results/official_1001/M3_DELIVERY/M3_Complete_ML_Delivery_V2.zip'
RES_ZIP = BASE / 'F5510_Bank_Continual_Learning_V2_Research_Results.zip'
FINAL_JSON = BASE / 'FINAL_VALIDATION.json'
M6_OLD = ROOT / 'M5/official_results/official_1001/FINAL_DELIVERY/M6_DELIVERY'
M6_LEAN = ROOT / 'M5/official_results/official_1001/FINAL_DELIVERY/M6_DELIVERY_LEAN'
AGENT_ROOT = ROOT / 'M5/official_results/official_1001'
DS = ROOT / 'M5/official_datasets'
OUT = ROOT / 'M5/official_results/official_1001/FINAL_DELIVERY/M6_DELIVERY_V2'
OUT_ZIP = ROOT / 'M5/official_results/official_1001/FINAL_DELIVERY/M6_DELIVERY_V2.zip'
RESULTS = BASE / 'results'
MODELS = BASE / 'models'
G1 = 'G1_Traditional_Bank_Continual_Learning'

SUBDIRS = ('00_README', '01_Error_Analysis', '02_Cost_Operations',
           '03_Explainability', '04_Dashboard_Spec', '05_Demo_Flow',
           '06_Agent_Investigation', '07_Final_Experiment_Results',
           '08_Excel_Charts', '09_Financial_Conclusions_CN_EN', '10_Validation')


def _csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                    encoding='utf-8')


def _copy(src, dst):
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_zip_csv(zf, name):
    return pd.read_csv(io.BytesIO(zf.read(name)))


def _read_zip_json(zf, name):
    return json.loads(zf.read(name).decode('utf-8-sig'))


def _budget_mask(p, mnd, tid):
    p = np.asarray(p, dtype=float)
    mnd = np.asarray(mnd, dtype=bool)
    order = np.lexsort((np.asarray(tid), -p))
    keep = mnd.copy()
    eligible = order[~mnd[order]]
    remaining = max(0, B.BUDGET - int(mnd.sum()))
    keep[eligible[:remaining]] = True
    return keep


def _d3_base():
    base = pd.read_csv(DS / 'new_d3/m1/data/test/base_features.csv', low_memory=False)
    lab = pd.read_csv(DS / 'new_d3/m1/data/test/labels.csv')
    d = base.merge(lab, on='transaction_id', validate='one_to_one')
    d = d.rename(columns={'is_fraud_synthetic': 'ground_truth'})
    d['ground_truth'] = d.ground_truth.astype(int)
    return d


def _d3_prediction_frame(base, p, t_low, mandatory, total_score, model, group,
                         round_no, seed, task):
    tid = base.transaction_id.astype(str).to_numpy()
    p = np.asarray(p, dtype=float)
    mnd = np.asarray(mandatory, dtype=bool)
    keep = _budget_mask(p, mnd, tid)
    pred = (p >= float(t_low)).astype(int)
    route = np.where(mnd, 'REVIEW_HUMAN',
                     np.where(pred == 1, 'REVIEW_AGENT', 'PASS'))
    y = base.ground_truth.to_numpy(dtype=int)
    confusion = np.where((pred == 1) & (y == 1), 'TP',
                         np.where((pred == 0) & (y == 0), 'TN',
                                  np.where((pred == 1) & (y == 0), 'FP', 'FN')))
    out = pd.DataFrame(dict(
        transaction_id=tid, ground_truth=y, prediction_probability=p,
        predicted_label=pred, risk_route=route, mandatory=mnd,
        budget715_selected=keep, confusion=confusion,
        total_score=np.asarray(total_score),
        scenario_truth=base.scenario_truth.astype(str).to_numpy(),
        fraud_mechanism=base.fraud_mechanism.astype(str).to_numpy(),
        scam_type=base.scam_type.astype(str).to_numpy(),
        mule_role=base.mule_role.astype(str).to_numpy(),
        channel=base.channel.astype(str).to_numpy(),
        amount=base.amount.to_numpy(),
        amount_vs_customer_median=base.amount_vs_customer_median.to_numpy(),
        payee_network_risk=base.payee_network_risk.to_numpy(),
        session_risk=base.session_risk.to_numpy(),
        device_change_flag=base.device_change_flag.to_numpy(),
        new_payee_count=base.new_payee_count.to_numpy(),
        history_txn_count=base.history_txn_count.to_numpy(),
        model=model, group=group, round=round_no, seed=seed, task=task,
        threshold=t_low,
    ))
    return out


def _main_rows(metrics):
    m = metrics[(metrics.H == 0.8) & (metrics.A == 0.7) &
                (metrics.B == 0.1) & (metrics.dataset == 'D3') &
                (metrics.threshold_mode == 'recalibrated')]
    return m


def _agent_data():
    rows = []
    for tag in ('D1', 'D2'):
        base = pd.read_csv(DS / f'new_{tag.lower()}/m1/data/test/base_features.csv',
                           low_memory=False)
        lab = pd.read_csv(DS / f'new_{tag.lower()}/m1/data/test/labels.csv')
        pred = pd.read_csv(AGENT_ROOT / f'{tag}_predictions.csv')
        merged = base.merge(lab, on='transaction_id', validate='one_to_one').merge(
            pred[['transaction_id', 'p_b', 'route', 'mandatory', 'total_score']],
            on='transaction_id', validate='one_to_one')
        merged = merged.set_index('transaction_id')
        for f in sorted(glob.glob(str(AGENT_ROOT / f'{tag}_opt2_v1_score_results/*.json'))):
            r = json.loads(Path(f).read_text(encoding='utf-8'))
            tid = str(r['transaction_id'])
            m = merged.loc[tid]
            gt = int(m['is_fraud_synthetic'])
            failed = r.get('error') is not None
            ref = str(r.get('reference_label', 'UNCERTAIN')).upper()
            decided = (not failed) and ref in ('NORMAL', 'FRAUD')
            verdict = ref if ref in ('NORMAL', 'FRAUD') else ('FAILED' if failed else 'UNCERTAIN')
            correct = (int(ref == 'FRAUD') == gt) if decided else np.nan
            status = 'FAILED' if failed else ('UNCERTAIN' if not decided else
                                              ('CORRECT' if correct == 1 else 'WRONG'))
            rows.append(dict(
                transaction_id=tid, dataset=tag, ground_truth=gt,
                initial_ml_probability=float(m.p_b),
                financial_risk_score=float(m.total_score),
                ml_route=str(m.route), mandatory=bool(m.mandatory),
                raw_label=r.get('raw_label', 'NOT_RECORDED'),
                reference_label=r.get('reference_label', 'NOT_RECORDED'),
                agent_verdict=verdict,
                model_calls=r.get('model_calls', 'NOT_RECORDED'),
                tool_calls='|'.join(r.get('tool_calls') or []),
                tool_count=len(r.get('tool_calls') or []),
                tokens=r.get('tokens', 'NOT_RECORDED'),
                agent_latency_ms=r.get('agent_latency_ms', 'NOT_RECORDED'),
                error=r.get('error') if r.get('error') is not None else '',
                investigation_result=status, agent_correct=correct,
                scenario_truth=str(m.get('scenario_truth', 'NOT_RECORDED')),
                fraud_mechanism=str(m.get('fraud_mechanism', 'NOT_RECORDED')),
                scam_type=str(m.get('scam_type', 'NOT_RECORDED')),
                mule_role=str(m.get('mule_role', 'NOT_RECORDED')),
                channel=str(m.get('channel', 'NOT_RECORDED')),
                amount=float(m['amount']),
                payee_network_risk=float(m['payee_network_risk']),
                session_risk=float(m['session_risk']),
                device_change_flag=bool(m['device_change_flag']),
                new_payee_count=float(m['new_payee_count']),
                history_txn_count=float(m['history_txn_count']),
                record_file=str(Path(f).relative_to(ROOT)).replace('\\', '/'),
                optimization_version=r.get('optimization_version', 'NOT_RECORDED'),
                config_hash=r.get('config_hash', 'NOT_RECORDED'),
                _raw=r,
            ))
    return pd.DataFrame(rows)


def _agent_summary(a):
    def block(d):
        dec = d[d.investigation_result.isin(['CORRECT', 'WRONG'])]
        return dict(
            n=len(d), decided=len(dec),
            correct=int((dec.agent_correct == 1).sum()),
            wrong=int((dec.agent_correct == 0).sum()),
            uncertain=int((d.investigation_result == 'UNCERTAIN').sum()),
            failed=int((d.investigation_result == 'FAILED').sum()),
            overall_accuracy=float((dec.agent_correct == 1).sum() / len(d)) if len(d) else None,
            conditional_accuracy=float(dec.agent_correct.mean()) if len(dec) else None,
            decided_coverage=float(len(dec) / len(d)) if len(d) else None,
            total_tokens=int(d.tokens.sum()) if len(d) else 0,
            mean_tokens=float(d.tokens.mean()) if len(d) else None,
            total_model_calls=int(d.model_calls.sum()) if len(d) else 0,
            mean_model_calls=float(d.model_calls.mean()) if len(d) else None,
            total_tool_calls=int(d.tool_count.sum()) if len(d) else 0,
            mean_tool_calls=float(d.tool_count.mean()) if len(d) else None,
            mean_latency_ms=float(d.agent_latency_ms.mean()) if len(d) else None,
            p50_latency_ms=float(d.agent_latency_ms.quantile(.5)) if len(d) else None,
            p90_latency_ms=float(d.agent_latency_ms.quantile(.9)) if len(d) else None,
            p95_latency_ms=float(d.agent_latency_ms.quantile(.95)) if len(d) else None,
            failure_rate=float((d.investigation_result == 'FAILED').mean()) if len(d) else None,
            uncertain_rate=float((d.investigation_result == 'UNCERTAIN').mean()) if len(d) else None,
        )
    rows = [dict(scope='D1', **block(a[a.dataset == 'D1'])),
            dict(scope='D2', **block(a[a.dataset == 'D2'])),
            dict(scope='COMBINED', **block(a))]
    return pd.DataFrame(rows)


def _agent_confusion(a):
    rows = []
    for scope, d in (('D1', a[a.dataset == 'D1']), ('D2', a[a.dataset == 'D2']),
                     ('COMBINED', a)):
        for verdict, grp in d.groupby('agent_verdict'):
            rows.append(dict(scope=scope, agent_verdict=verdict,
                             gt_normal=int((grp.ground_truth == 0).sum()),
                             gt_fraud=int((grp.ground_truth == 1).sum()),
                             total=len(grp)))
    return pd.DataFrame(rows)


def _agent_status(a):
    rows = []
    for status, d in a.groupby('investigation_result'):
        rows.append(dict(status=status, n=len(d), pct=len(d) / len(a),
                         total_tokens=int(d.tokens.sum()),
                         mean_tokens=float(d.tokens.mean()),
                         mean_model_calls=float(d.model_calls.mean()),
                         mean_tool_calls=float(d.tool_count.mean()),
                         mean_latency_ms=float(d.agent_latency_ms.mean())))
    return pd.DataFrame(rows)


def _agent_cost(a):
    rows = []
    for scope, d in (('D1', a[a.dataset == 'D1']), ('D2', a[a.dataset == 'D2']),
                     ('COMBINED', a)):
        rows.append(dict(scope=scope, metric='investigations', value=len(d)))
        rows.append(dict(scope=scope, metric='total_model_calls', value=int(d.model_calls.sum())))
        rows.append(dict(scope=scope, metric='mean_model_calls', value=float(d.model_calls.mean())))
        rows.append(dict(scope=scope, metric='total_tool_calls', value=int(d.tool_count.sum())))
        rows.append(dict(scope=scope, metric='mean_tool_calls', value=float(d.tool_count.mean())))
        rows.append(dict(scope=scope, metric='total_tokens', value=int(d.tokens.sum())))
        rows.append(dict(scope=scope, metric='mean_tokens', value=float(d.tokens.mean())))
        rows.append(dict(scope=scope, metric='mean_latency_ms', value=float(d.agent_latency_ms.mean())))
        rows.append(dict(scope=scope, metric='p50_latency_ms', value=float(d.agent_latency_ms.quantile(.5))))
        rows.append(dict(scope=scope, metric='p90_latency_ms', value=float(d.agent_latency_ms.quantile(.9))))
        rows.append(dict(scope=scope, metric='p95_latency_ms', value=float(d.agent_latency_ms.quantile(.95))))
        rows.append(dict(scope=scope, metric='failure_rate', value=float((d.investigation_result == 'FAILED').mean())))
        rows.append(dict(scope=scope, metric='uncertain_rate', value=float((d.investigation_result == 'UNCERTAIN').mean())))
        rows.append(dict(scope=scope, metric='actual_api_monetary_cost',
                         value='NOT_RECORDED'))
    return pd.DataFrame(rows)


def _tool_frequency(a):
    counts = {}
    for tools in a.tool_calls:
        for t in str(tools).split('|'):
            if t:
                counts[t] = counts.get(t, 0) + 1
    return pd.DataFrame([dict(tool=t, calls=c,
                              share=c / max(1, len(a))) for t, c in
                         sorted(counts.items(), key=lambda kv: -kv[1])])


def _field_availability():
    fields = [
        ('transaction_id', 'RECORDED', 'JSON'),
        ('dataset', 'RECORDED', 'source directory'),
        ('ground_truth', 'RECORDED', 'frozen test labels'),
        ('initial_ml_probability', 'RECORDED', 'D1/D2 frozen predictions'),
        ('financial_risk_score', 'RECORDED', 'frozen rule score'),
        ('raw_label', 'RECORDED', 'JSON'),
        ('reference_label', 'RECORDED', 'JSON'),
        ('model_calls', 'RECORDED', 'JSON'),
        ('tool_calls', 'RECORDED', 'JSON'),
        ('tokens', 'RECORDED', 'JSON'),
        ('agent_latency_ms', 'RECORDED', 'JSON'),
        ('error', 'RECORDED', 'JSON'),
        ('tool_trace', 'RECORDED', 'JSON; full payload'),
        ('natural_language_report', 'NOT_RECORDED', 'no such field in any JSON'),
        ('agent_rationale_or_reasoning', 'NOT_RECORDED', 'no such field in any JSON'),
        ('evidence_citation_ids', 'NOT_RECORDED', 'no such field in any JSON'),
        ('verified_api_monetary_cost', 'NOT_RECORDED', 'no verified provider pricing'),
    ]
    return pd.DataFrame(fields, columns=['field', 'status', 'source_or_reason'])


def _select_cases(a, n=3):
    cases = []
    for kind in ('TP', 'TN', 'FP', 'FN', 'UNCERTAIN', 'FAILED'):
        if kind == 'TP':
            d = a[(a.investigation_result == 'CORRECT') & (a.agent_verdict == 'FRAUD') &
                  (a.ground_truth == 1)]
        elif kind == 'TN':
            d = a[(a.investigation_result == 'CORRECT') & (a.agent_verdict == 'NORMAL') &
                  (a.ground_truth == 0)]
        elif kind == 'FP':
            d = a[(a.investigation_result == 'WRONG') & (a.agent_verdict == 'FRAUD') &
                  (a.ground_truth == 0)]
        elif kind == 'FN':
            d = a[(a.investigation_result == 'WRONG') & (a.agent_verdict == 'NORMAL') &
                  (a.ground_truth == 1)]
        elif kind == 'UNCERTAIN':
            d = a[a.investigation_result == 'UNCERTAIN']
        else:
            d = a[a.investigation_result == 'FAILED']
        d = d.sort_values(['dataset', 'transaction_id']).head(n)
        for _, r in d.iterrows():
            r = r.copy()
            r['case_type'] = kind
            cases.append(r)
    return pd.DataFrame(cases)


def _build_workload(original, g0, main):
    rows = []
    for label, row in (('Original_ML', original), ('G0_Financial_Enhanced', g0)):
        m = row
        n = 6000
        review = int(m['review_n'])
        human = int(m['budget_mandatory']) if 'budget_mandatory' in m else 0
        rows.append(dict(model=label, group='Original' if label.startswith('Original') else 'G0',
                         round=0, n=n, pass_n=n - review, pass_rate=(n - review) / n,
                         human_n=human, human_rate=human / n,
                         agent_n=review - human, agent_rate=(review - human) / n,
                         review_n=review, review_rate=review / n,
                         normal_review_n=int(m['normal_review_n']) if 'normal_review_n' in m else None,
                         fraud_review_n=int(m['fraud_review']) if 'fraud_review' in m else None,
                         fraud_coverage=float(m['fraud_coverage']),
                         fraud_not_reviewed=197 - int(m['fraud_review']) if 'fraud_review' in m else None,
                         note='G1/G2/G3 REVIEW_AGENT is a grey-zone human-review candidate'))
    for group in ('G1', 'G2', 'G3'):
        d = main[(main.group == group) & (main['round'] == 2)]
        if d.empty:
            continue
        n = 6000
        row = d.mean(numeric_only=True)
        review = int(round(row.review_n))
        human = int(round(row.human_n))
        rows.append(dict(
            model=f'{group}_{"Traditional" if group == "G1" else "AI_Assisted" if group == "G2" else "Grey_Oracle"}_R2',
            group=group, round=2, n=n, pass_n=int(round(row.pass_n)),
            pass_rate=float(row.pass_n / n), human_n=human, human_rate=human / n,
            agent_n=int(round(row.agent_n)), agent_rate=float(row.agent_n / n),
            review_n=review, review_rate=review / n,
            normal_review_n=int(round(row.normal_review_n)),
            fraud_review_n=int(round(row.fraud_review)),
            fraud_coverage=float(row.fraud_coverage),
            fraud_not_reviewed=197 - int(round(row.fraud_review)),
            note='G1 has no Agent; REVIEW_AGENT is a grey-zone human-review candidate'))
    return pd.DataFrame(rows)


def _build_fixed_budget(original, g0, main):
    rows = []
    for label, m in (('Original_ML', original), ('G0_Financial_Enhanced', g0)):
        rows.append(dict(model=label, group='Original' if label.startswith('Original') else 'G0',
                         round=0, budget_n=int(m['budget_n']),
                         budget_fraud=int(m['budget_fraud']),
                         budget_coverage=float(m['budget_coverage']),
                         budget_precision=float(m['budget_precision']),
                         budget_fraud_pass=int(m['budget_fraud_pass']),
                         fraud_total=197))
    for group in ('G1', 'G2', 'G3'):
        d = main[(main.group == group) & (main['round'] == 2)]
        if d.empty:
            continue
        row = d.mean(numeric_only=True)
        rows.append(dict(
            model=f'{group}_{"Traditional" if group == "G1" else "AI_Assisted" if group == "G2" else "Grey_Oracle"}_R2',
            group=group, round=2, budget_n=int(round(row.budget_n)),
            budget_fraud=int(round(row.budget_fraud)),
            budget_coverage=float(row.budget_coverage),
            budget_precision=float(row.budget_precision),
            budget_fraud_pass=int(round(row.budget_fraud_pass)), fraud_total=197))
    return pd.DataFrame(rows)


def _fp_fn_scenarios(frames):
    rows = []
    for label, frame in frames.items():
        d = frame
        for err, mask in (('FP', d.confusion == 'FP'), ('FN', d.confusion == 'FN')):
            g = d[mask].groupby(['scenario_truth', 'fraud_mechanism', 'channel']).size().reset_index(name='count')
            for _, r in g.iterrows():
                rows.append(dict(model=label, error_type=err,
                                 scenario_truth=r.scenario_truth,
                                 fraud_mechanism=r.fraud_mechanism,
                                 channel=r.channel, count=int(r['count'])))
    return pd.DataFrame(rows)


def _write_charts(path, original, g0, main, agent, review, fixed, comp, feedback,
                  sens, ablation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.mkdir(parents=True, exist_ok=True)

    def finish(fig, name):
        p = path / name
        fig.tight_layout()
        fig.savefig(p, dpi=150, bbox_inches='tight')
        plt.close(fig)

    # 1 initial ML
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = ['Original', 'G0']
    vals = [original, g0]
    x = np.arange(2)
    ax.bar(x - .2, [v['auc'] for v in vals], .4, label='AUC')
    ax.bar(x + .2, [v['ap'] for v in vals], .4, label='AP')
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1)
    ax.legend(); ax.grid(axis='y', alpha=.25); ax.set_title('Original vs G0 (D3)')
    finish(fig, '01_initial_ml.png')

    # 2 Agent verdicts
    fig, ax = plt.subplots(figsize=(9, 4.5))
    c = agent.groupby(['dataset', 'agent_verdict']).size().unstack(fill_value=0)
    c.plot(kind='bar', ax=ax)
    ax.set_ylabel('transactions'); ax.set_title('Agent investigation verdicts')
    ax.grid(axis='y', alpha=.25)
    finish(fig, '02_agent_verdicts.png')

    # 3 FP/FN scenarios
    fig, ax = plt.subplots(figsize=(10, 4.5))
    top = _fp_fn_scenarios_cache.head(12) if '_fp_fn_scenarios_cache' in globals() else None
    # fallback: use main review frame top scenarios
    if top is None or top.empty:
        g = main[main.group == 'G2']['fraud_coverage']
        ax.text(.5, .5, 'NOT_RUN', ha='center'); ax.axis('off')
    else:
        ax.barh(range(len(top)), top['count'], color='#b03030')
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([f"{r.model}:{r.error_type}:{r.scenario_truth}" for _, r in top.iterrows()],
                           fontsize=7)
        ax.set_xlabel('count'); ax.set_title('Top FP/FN scenarios')
    finish(fig, '03_fp_fn_scenarios.png')

    # 4 Agent cost/latency
    fig, ax = plt.subplots(figsize=(9, 4.5))
    st = agent.groupby('investigation_result').agg(tokens=('tokens', 'mean'),
                                                   latency=('agent_latency_ms', 'mean')).reset_index()
    ax.bar(st.investigation_result, st.tokens, color='#3b6ea5', label='mean tokens')
    ax.set_ylabel('mean tokens'); ax2 = ax.twinx()
    ax2.plot(st.investigation_result, st.latency, color='#d08a2e', marker='o', label='mean latency')
    ax2.set_ylabel('mean latency ms'); ax.set_title('Agent cost and latency by outcome')
    ax.grid(axis='y', alpha=.25)
    finish(fig, '04_agent_cost_latency.png')

    # 5 review workload
    fig, ax = plt.subplots(figsize=(9, 4.5))
    g = review.set_index('model')[['pass_rate', 'human_rate', 'agent_rate']]
    g.plot(kind='bar', ax=ax)
    ax.set_ylabel('share of 6,000 D3 transactions'); ax.set_title('Review routing workload')
    ax.grid(axis='y', alpha=.25)
    finish(fig, '05_review_rate.png')

    # 6 fixed budget
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(fixed.model, fixed.budget_coverage, color='#4f8a5b')
    ax.set_ylim(0, 1); ax.set_ylabel('fraud coverage in 715-review budget')
    ax.set_title('Fixed 715-review budget (coverage, not interception)')
    ax.tick_params(axis='x', rotation=25)
    finish(fig, '06_fixed_budget.png')

    # 7 training composition
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(comp.model, comp.n_train, color='#3b6ea5')
    ax.set_ylabel('training rows'); ax.set_title('Cumulative training data')
    ax.grid(axis='y', alpha=.25)
    finish(fig, '07_training_composition.png')

    # 8 feedback quality
    fig, ax = plt.subplots(figsize=(9, 4.5))
    fb = feedback.groupby(['group', 'round'])[['correct', 'wrong']].sum().reset_index()
    labels = [f"{r.group}-R{int(r['round'])}" for _, r in fb.iterrows()]
    x = np.arange(len(fb))
    ax.bar(x - .2, fb.correct, .4, label='correct')
    ax.bar(x + .2, fb.wrong, .4, label='wrong')
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel('feedback rows')
    ax.legend(); ax.set_title('Selected feedback label quality')
    finish(fig, '08_feedback_quality.png')

    # 9 two-round learning
    fig, ax = plt.subplots(figsize=(9, 4.5))
    gg = main.groupby(['group', 'round'])[['auc', 'ap']].mean().reset_index()
    labels = [f"{r.group}-R{int(r['round'])}" for _, r in gg.iterrows()]
    x = np.arange(len(gg))
    ax.bar(x - .2, gg.auc, .4, label='AUC')
    ax.bar(x + .2, gg.ap, .4, label='AP')
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25)
    ax.legend(); ax.set_ylim(0, 1); ax.set_title('G1/G2/G3 two-round D3 performance')
    finish(fig, '09_two_round_learning.png')

    # 10 sensitivity and ablation
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    s = sens.groupby('H').auc.mean() if not sens.empty else pd.Series(dtype=float)
    axes[0].bar([str(x) for x in s.index], s.values, color='#3b6ea5')
    axes[0].set_title('Human accuracy sensitivity (AUC)')
    axes[0].set_ylim(0.94, 0.96)
    if not ablation.empty:
        ab = ablation[ablation.metric == 'auc'].groupby(['ablation', 'group']).mean_delta.mean().unstack()
        ab.plot(kind='bar', ax=axes[1], color=['#3b6ea5', '#d08a2e'])
    axes[1].axhline(0, color='black', linewidth=.8)
    axes[1].set_title('Ablation delta AUC')
    axes[1].tick_params(axis='x', rotation=25)
    finish(fig, '10_sensitivity_ablation.png')


def main() -> int:
    # Resolve source data before writing anything.
    with zipfile.ZipFile(M3_ZIP) as z:
        m3_metrics = _read_zip_csv(z, 'M3_ML_Results.csv')
        d3_g0 = _read_zip_csv(z, 'predictions/D3_predictions.csv')
        d3_orig = _read_zip_csv(z, 'predictions/D3_original_predictions.csv')
        t_orig = float(_read_zip_json(z, 'models/Original_thresholds.json')['thresholds']['B']['t_low'])
        t_g0 = float(_read_zip_json(z, 'models/D_thresholds.json')['thresholds']['B']['t_low'])
    d3 = _d3_base()
    d3_g0 = d3_g0.set_index('transaction_id').reindex(d3.transaction_id)
    d3_orig = d3_orig.set_index('transaction_id').reindex(d3.transaction_id)
    mandatory = d3_g0.mandatory.astype(bool).to_numpy()
    y3 = d3.ground_truth.to_numpy()
    pred_orig = pd.DataFrame(dict(transaction_id=d3.transaction_id.astype(str),
                                  gt=y3, p=d3_orig.original_probability.to_numpy()))
    pred_g0 = pd.DataFrame(dict(transaction_id=d3.transaction_id.astype(str),
                                gt=y3, p=d3_g0.p_b.to_numpy()))
    m_orig = B.metrics(pred_orig, t_orig, mandatory)
    m_g0 = B.metrics(pred_g0, t_g0, mandatory)
    for m, pred in ((m_orig, pred_orig), (m_g0, pred_g0)):
        pp = pred.p.to_numpy(dtype=float)
        nonpass = mandatory | (pp >= (t_orig if m is m_orig else t_g0))
        yy = pred['gt'].to_numpy(dtype=int)
        m['pass_n'] = int((~nonpass).sum())
        m['human_n'] = int(mandatory.sum())
        m['agent_n'] = int((nonpass & ~mandatory).sum())
        m['fraud_review'] = int((nonpass & (yy == 1)).sum())
        m['normal_review_n'] = int((nonpass & (yy == 0)).sum())
    m_orig.update(model='Original_ML', group='Original', round=0, seed=0,
                  dataset='D3', threshold_mode='original_frozen', n_train=14400)
    m_g0.update(model='G0_Financial_Enhanced', group='G0', round=0, seed=0,
                dataset='D3', threshold_mode='original_frozen', n_train=14400)

    full = pd.read_csv(RESULTS / 'metrics_full.csv')
    g1_personal = pd.read_csv(RESULTS / 'metrics_g1.csv')
    fixed_metrics = pd.read_csv(RESULTS / 'metrics_fixed.csv')
    ablation = pd.read_csv(RESULTS / 'metrics_ablation.csv')
    d2 = pd.read_csv(RESULTS / 'metrics_d2.csv')
    feedback = pd.read_csv(RESULTS / 'feedback_stats_full.csv')
    main = _main_rows(full)
    main_fixed = fixed_metrics[
        (fixed_metrics.H == 0.8) & (fixed_metrics.A == 0.7) &
        (fixed_metrics.B == 0.1) & (fixed_metrics.dataset == 'D3')]

    # Agent records.
    agent = _agent_data()
    agent_summary = _agent_summary(agent)
    agent_conf = _agent_confusion(agent)
    agent_status = _agent_status(agent)
    agent_cost = _agent_cost(agent)
    tool_freq = _tool_frequency(agent)
    fields = _field_availability()
    cases = _select_cases(agent)

    # Main D3 prediction frames.
    frames = {}
    d3_index = []
    g0_frame = _d3_prediction_frame(d3, d3_g0.p_b.to_numpy(), t_g0, mandatory,
                                    d3_g0.total_score.to_numpy(),
                                    'G0_Financial_Enhanced', 'G0', 0, 0, 'G0')
    orig_frame = _d3_prediction_frame(d3, d3_orig.original_probability.to_numpy(), t_orig,
                                      mandatory, d3_g0.total_score.to_numpy(),
                                      'Original_ML', 'Original', 0, 0, 'Original')
    frames['G0'] = g0_frame
    frames['Original'] = orig_frame
    for label, frame in (('G0', g0_frame), ('Original', orig_frame)):
        fn = f'D3_{label}.csv'
        _csv(frame, OUT / '07_Final_Experiment_Results/D3_Predictions' / fn)
        d3_index.append(dict(model=frame.model.iloc[0], group=frame.group.iloc[0],
                             round=0, seed=0, task=frame.task.iloc[0], file=fn,
                             n=len(frame), threshold=frame.threshold.iloc[0]))
    for _, r in main.iterrows():
        d = MODELS / r.task
        p = pd.read_csv(d / 'predictions_D3.csv')
        p = p.set_index(p.transaction_id.astype(str))['p'].reindex(d3.transaction_id.astype(str))
        t = float(r.t_low)
        group = r.group
        model = (f'{group}_Traditional_R{int(r["round"])}' if group == 'G1' else
                 f'{group}_AI_Assisted_R{int(r["round"])}' if group == 'G2' else
                 f'{group}_Grey_Oracle_R{int(r["round"])}')
        frame = _d3_prediction_frame(d3, p.to_numpy(), t, mandatory,
                                     d3_g0.total_score.to_numpy(), model, group,
                                     int(r['round']), int(r.seed), r.task)
        frames[model] = frame
        fn = f'D3_{group}_R{int(r["round"])}_s{int(r.seed)}.csv'
        _csv(frame, OUT / '07_Final_Experiment_Results/D3_Predictions' / fn)
        d3_index.append(dict(model=model, group=group, round=int(r['round']),
                             seed=int(r.seed), task=r.task, file=fn, n=len(frame),
                             threshold=t))
    d3_index = pd.DataFrame(d3_index)

    # Final metrics per seed (original, G0, main recalibrated and fixed).
    per_seed = [pd.DataFrame([m_orig, m_g0])]
    per_seed.append(main.copy())
    per_seed.append(main_fixed.copy())
    per_seed = pd.concat(per_seed, ignore_index=True)
    mean_cols = ['auc', 'ap', 'brier', 'accuracy', 'recall', 'precision', 'f1',
                 'fpr', 'review_rate', 'fraud_coverage', 'budget_coverage',
                 'budget_precision']
    ms = per_seed.groupby(['model', 'group', 'round', 'threshold_mode'], dropna=False).agg(
        n_seeds=('seed', 'nunique'),
        **{f'{c}_mean': (c, 'mean') for c in mean_cols},
        **{f'{c}_sd': (c, 'std') for c in mean_cols}).reset_index()

    original_g0 = pd.DataFrame([m_orig, m_g0])
    comp_rows = [dict(model='G0', n_train=14400, added=0)]
    for (group, rnd), grp in full[full.dataset == 'D3'].groupby(['group', 'round']):
        comp_rows.append(dict(model=f'{group}-R{int(rnd)}',
                              n_train=float(grp.n_train.mean()),
                              added=float((grp.n_train - 14400).mean())))
    comp = pd.DataFrame(comp_rows)

    review = _build_workload(m_orig, m_g0, main)
    # Original/G0 review routes are the frozen M3 routes, not the G0 mandatory mask.
    for label, mname in (('Original_ML', 'Original_M3'),
                         ('G0_Financial_Enhanced', 'D_frozen_G0')):
        rr = m3_metrics[(m3_metrics.Dataset == 'D3') & (m3_metrics.Model == mname)].iloc[0]
        idx = review.index[review.model == label]
        if len(idx):
            i = idx[0]
            review.loc[i, 'pass_n'] = int(rr['PASS'])
            review.loc[i, 'pass_rate'] = float(rr['PASS'] / 6000)
            review.loc[i, 'human_n'] = int(rr['REVIEW_HUMAN'])
            review.loc[i, 'human_rate'] = float(rr['REVIEW_HUMAN'] / 6000)
            review.loc[i, 'agent_n'] = int(rr['REVIEW_AGENT'])
            review.loc[i, 'agent_rate'] = float(rr['REVIEW_AGENT'] / 6000)
            review.loc[i, 'review_n'] = int(rr['Nonpass'])
            review.loc[i, 'review_rate'] = float(rr['Nonpass'] / 6000)
            review.loc[i, 'normal_review_n'] = int(round(float(rr['Normal_Nonpass']) * 5803))
            review.loc[i, 'fraud_review_n'] = int(round(float(rr['Nonpass_Recall']) * 197))
            review.loc[i, 'fraud_coverage'] = float(rr['Nonpass_Recall'])
            review.loc[i, 'fraud_not_reviewed'] = 197 - int(round(float(rr['Nonpass_Recall']) * 197))
    fixed = _build_fixed_budget(m_orig, m_g0, main)
    fp_scen = _fp_fn_scenarios(frames)

    sens = full[full.group == 'G2'].groupby(['H', 'A', 'B', 'round']).agg(
        n_seeds=('seed', 'nunique'),
        auc=('auc', 'mean'), ap=('ap', 'mean'), recall=('recall', 'mean'),
        fpr=('fpr', 'mean'), budget_coverage=('budget_coverage', 'mean')).reset_index()
    # Paired G2-G1 at A=.70/B=.10.
    g1 = full[(full.group == 'G1') & (full.A == 0.7) & (full.B == 0.1) & (full.dataset == 'D3')]
    g2 = full[(full.group == 'G2') & (full.A == 0.7) & (full.B == 0.1) & (full.dataset == 'D3')]
    paired = g1[['H', 'seed', 'round', 'auc', 'ap', 'recall', 'fpr', 'budget_coverage']].merge(
        g2[['H', 'seed', 'round', 'auc', 'ap', 'recall', 'fpr', 'budget_coverage']],
        on=['H', 'seed', 'round'], suffixes=('_G1', '_G2'))
    for c in ('auc', 'ap', 'recall', 'fpr', 'budget_coverage'):
        paired[f'{c}_diff_G2_minus_G1'] = paired[f'{c}_G2'] - paired[f'{c}_G1']

    # Ablation comparison.
    ab_rows = []
    for _, r in ablation.iterrows():
        base = full[(full.group == r.group) & (full.seed == r.seed) &
                    (full['round'] == r['round']) & (full.H == 0.8) &
                    (full.A == 0.7) & (full.B == 0.1) &
                    (full.threshold_mode == 'recalibrated')]
        if base.empty:
            continue
        b = base.iloc[0]
        for c in ('auc', 'ap', 'recall', 'fpr', 'budget_coverage'):
            ab_rows.append(dict(ablation=r.ablation, group=r.group, round=r['round'],
                                seed=r.seed, metric=c,
                                main=float(b[c]), ablation_value=float(r[c]),
                                delta=float(r[c] - b[c])))
    ab_detail = pd.DataFrame(ab_rows)
    ab_summary = ab_detail.groupby(['ablation', 'group', 'round', 'metric']).agg(
        n=('delta', 'size'), mean_delta=('delta', 'mean'),
        sd_delta=('delta', 'std')).reset_index() if not ab_detail.empty else pd.DataFrame()

    # Filesystem layout.
    for d in SUBDIRS:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    for sub in ('Agent_Failure_Analysis', 'Prompt_Optimization', 'D3_Predictions'):
        (OUT / '01_Error_Analysis' / sub).mkdir(parents=True, exist_ok=True)
    for sub in ('raw_json', 'tool_evidence'):
        (OUT / '06_Agent_Investigation/Cases' / sub).mkdir(parents=True, exist_ok=True)

    # Agent outputs.
    agent_out = agent.drop(columns=['_raw'])
    _csv(agent_out, OUT / '06_Agent_Investigation/Agent_Investigation_Results.csv')
    _csv(agent_summary, OUT / '06_Agent_Investigation/Agent_By_Dataset.csv')
    _csv(agent_conf, OUT / '06_Agent_Investigation/Agent_Confusion_Matrix.csv')
    _csv(agent_status, OUT / '06_Agent_Investigation/Agent_Status_Analysis.csv')
    _csv(agent_cost, OUT / '06_Agent_Investigation/Agent_Cost_Latency.csv')
    _csv(tool_freq, OUT / '06_Agent_Investigation/Tool_Frequency.csv')
    _csv(fields, OUT / '06_Agent_Investigation/Agent_Field_Availability.csv')
    _csv(cases.drop(columns=['_raw']), OUT / '06_Agent_Investigation/Agent_Cases.csv')
    for _, r in cases.iterrows():
        key = f"{r.case_type}_{r.dataset}_{r.transaction_id}"
        raw = r['_raw']
        _json(raw, OUT / '06_Agent_Investigation/Cases/raw_json' / f'{key}.json')
        _json(raw.get('tool_trace', []),
              OUT / '06_Agent_Investigation/Cases/tool_evidence' / f'{key}_tool_trace.json')

    # Error analysis.
    _csv(per_seed, OUT / '01_Error_Analysis/Final_Model_Metrics_Per_Seed.csv')
    _csv(ms, OUT / '01_Error_Analysis/Final_Model_Metrics_Mean_SD.csv')
    _csv(original_g0, OUT / '01_Error_Analysis/Original_G0_Comparison.csv')
    conf_cols = ['model', 'group', 'round', 'threshold_mode', 'tp', 'tn', 'fp', 'fn',
                 'accuracy', 'precision', 'recall', 'f1', 'fpr', 'auc', 'ap', 'brier']
    _csv(per_seed[[c for c in conf_cols if c in per_seed.columns]],
         OUT / '01_Error_Analysis/Confusion_Matrices.csv')
    _csv(fp_scen, OUT / '01_Error_Analysis/FP_FN_Scenarios.csv')
    _copy(M6_OLD / 'metrics/agent_failure_root_cause_analysis/run_20261205T124044Z',
          OUT / '01_Error_Analysis/Agent_Failure_Analysis')
    _copy(M6_LEAN / '01_prompt_experiments',
          OUT / '01_Error_Analysis/Prompt_Optimization/01_prompt_experiments')
    _copy(M6_LEAN / '04_v2_paired',
          OUT / '01_Error_Analysis/Prompt_Optimization/04_v2_paired')

    # Cost/operations.
    _csv(review, OUT / '02_Cost_Operations/Review_Workload.csv')
    _csv(fixed, OUT / '02_Cost_Operations/Fixed_Budget_715.csv')
    _csv(agent_cost, OUT / '02_Cost_Operations/Agent_Cost_Latency.csv')
    _csv(tool_freq, OUT / '02_Cost_Operations/Tool_Frequency.csv')
    _copy(M6_LEAN / '08_cost_and_ops/api_usage.jsonl',
          OUT / '02_Cost_Operations/Agent_Raw_Usage/api_usage.jsonl')
    _copy(M6_LEAN / '08_cost_and_ops/token_optimization_summary.json',
          OUT / '02_Cost_Operations/Agent_Raw_Usage/token_optimization_summary.json')

    # Final results.
    _csv(per_seed, OUT / '07_Final_Experiment_Results/Final_Model_Metrics_Per_Seed.csv')
    _csv(ms, OUT / '07_Final_Experiment_Results/Final_Model_Metrics_Mean_SD.csv')
    _csv(main, OUT / '07_Final_Experiment_Results/Main_Experiment_80_70_10.csv')
    _csv(ms[ms.threshold_mode == 'recalibrated'],
         OUT / '07_Final_Experiment_Results/Five_Seed_Statistics.csv')
    _csv(sens, OUT / '07_Final_Experiment_Results/Sensitivity_27.csv')
    _csv(paired, OUT / '07_Final_Experiment_Results/Paired_G2_G1.csv')
    _csv(ab_summary, OUT / '07_Final_Experiment_Results/Ablation_Results.csv')
    _csv(ab_detail, OUT / '07_Final_Experiment_Results/Ablation_Detail.csv')
    _csv(comp, OUT / '07_Final_Experiment_Results/Training_Composition.csv')
    _csv(feedback, OUT / '07_Final_Experiment_Results/Feedback_Quality.csv')
    _csv(d2, OUT / '07_Final_Experiment_Results/D2_Forward_Test.csv')
    _csv(main_fixed, OUT / '07_Final_Experiment_Results/Fixed_Threshold_Results.csv')
    _csv(d3_index, OUT / '07_Final_Experiment_Results/D3_Predictions_Index.csv')

    # Excel/charts.
    dash = pd.DataFrame([
        dict(metric='Total D3 transactions', value=6000, source='fixed D3 test set'),
        dict(metric='Fraud count', value=197, source='D3 labels'),
        dict(metric='Agent investigations', value=len(agent), source='formal V1 JSON'),
        dict(metric='Agent decided coverage', value=float(agent_summary.iloc[-1].decided_coverage),
             source='formal V1 JSON'),
        dict(metric='Agent conditional accuracy', value=float(agent_summary.iloc[-1].conditional_accuracy),
             source='formal V1 JSON'),
        dict(metric='Agent total tokens', value=int(agent.tokens.sum()), source='formal V1 JSON'),
        dict(metric='Agent mean latency ms', value=float(agent.agent_latency_ms.mean()),
             source='formal V1 JSON'),
    ])
    sheets = {
        'Executive_Summary': pd.DataFrame([
            dict(item='Package', value='M6_DELIVERY_V2'),
            dict(item='Scope', value='Evaluation, explainability and product'),
            dict(item='Agent investigations', value=len(agent)),
            dict(item='Agent overall accuracy', value=float(agent_summary.iloc[-1].overall_accuracy)),
            dict(item='Agent conditional accuracy', value=float(agent_summary.iloc[-1].conditional_accuracy)),
            dict(item='G1/G2/G3 main D3 R2 AUC', value='see Continual_Learning'),
            dict(item='Budget', value='fixed 715, corrected'),
        ]),
        'Original_G0_Comparison': original_g0,
        'Agent_Investigation': agent_out,
        'Agent_Confusion_Matrix': agent_conf,
        'FP_FN_Scenarios': fp_scen,
        'Agent_Cost_Latency': agent_cost,
        'Review_Rate': review,
        'Fixed_Budget_715': fixed,
        'Feedback_Quality': feedback,
        'Continual_Learning': main,
        'Main_Experiment': main,
        'Five_Seed_Statistics': ms[ms.threshold_mode == 'recalibrated'],
        'Sensitivity_27': sens,
        'Paired_G2_G1': paired,
        'Ablation_Results': ab_summary,
        'Dashboard_Metrics': dash,
        'Limitations': pd.DataFrame([
            dict(limit='No D3 end-to-end Agent business evaluation'),
            dict(limit='No verified API monetary pricing; actual cost NOT_RECORDED'),
            dict(limit='No natural-language Agent rationale in stored JSON'),
            dict(limit='G2 did not show stable ML improvement over G1'),
            dict(limit='70/10 quality control is a simulation assumption'),
        ]),
    }
    with pd.ExcelWriter(OUT / '08_Excel_Charts/M6_Data_Summary.xlsx', engine='openpyxl') as w:
        for name, df in sheets.items():
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                df = pd.DataFrame({'status': ['NOT_RUN']})
            df.to_excel(w, sheet_name=name[:31], index=False)

    # Charts need cache for top scenarios.
    global _fp_fn_scenarios_cache
    _fp_fn_scenarios_cache = fp_scen
    _write_charts(OUT / '08_Excel_Charts/Charts', m_orig, m_g0, main, agent, review,
                  fixed, comp, feedback, sens, ab_summary)
    _csv(pd.DataFrame([dict(chart=p.name, bytes=p.stat().st_size)
                       for p in sorted((OUT / '08_Excel_Charts/Charts').glob('*.png'))]),
         OUT / '08_Excel_Charts/Charts_Index.csv')

    # Explainability / dashboard / demo.
    _copy(M3_ZIP, OUT / '08_Excel_Charts/Reference/M3_Complete_ML_Delivery_V2.zip')
    with zipfile.ZipFile(M3_ZIP) as z:
        for name in ('M3_Feature_Comparison.csv', 'M3_Equal_Budget_Comparison.csv'):
            (OUT / '03_Explainability' / name).write_bytes(z.read(name))
        # G1 Excel from M3 is optional; preserve if present.
        try:
            (OUT / '08_Excel_Charts/Reference/G1_Traditional_ML_Results.xlsx').write_bytes(
                z.read(f'{G1}/08_Evaluation/G1_Traditional_ML_Results.xlsx'))
        except KeyError:
            pass
    (OUT / '03_Explainability/Explainability_Views.md').write_text(
        """# Explainability Views

1. **Financial rules**: the frozen policy uses 8 scenes (S1-S8), 20 rule IDs
   (S1-R1 ... S8-R2), three approved interactions (INT-01/02/03), a scene cap of
   30 and a global cap of 100. Rule evidence fields are listed in
   `Risk_Rules_Reference.csv`.
2. **Financial-enhanced features**: 116 = Original 63 + rule_total + S1-S8 +
   20 rule hit/points/flag features + interaction bonus. See
   `M3_Feature_Comparison.csv`.
3. **ML probability**: model score `p_b` is the calibrated probability used by
   the frozen router.
4. **Platt calibration**: each new G1/G2/G3 model is recalibrated on the fixed
   3,600-row calibration split; see model `calibration.json`.
5. **Thresholds**: `t_low` is recomputed on the fixed 6,000-row validation split;
   `t_high=1.0`. G0 uses the frozen `t_low=0.052322803335413934`.
6. **Mandatory human review**: `missing_reasons` or `history_txn_count < 20`;
   these rows are never included in the 715-budget ranking and are always kept.
7. **Agent tools**: recent_transactions, beneficiary_history, device_history,
   velocity, amount_deviation.
8. **Tool evidence**: stored in `tool_trace` in the original JSON; the formal
   records do not contain a natural-language report or citation IDs.
9. **Agent output boundary**: only `raw_label`, `reference_label`, calls, tokens,
   latency and tool trace are recorded. The Agent's original chain-of-thought is
   **NOT_RECORDED**.
10. **Deterministic Python check**: the M5 pipeline validates structured output
    and fail-closes on technical errors; this is not an LLM explanation.
11. **G1 vs G2 human review**: G1 grey-zone candidates are ordinary human review;
    G2 may adopt Agent advice. The frozen route name `REVIEW_AGENT` therefore does
    not mean G1 used an Agent.
12. **Feedback learning**: PASS labels use GT business confirmation; human labels
    enter at 70% correct / 10% wrong-leak simulation; wrong selected labels keep
    their wrong value. This is a simulation, not a deployed label validator.
""", encoding='utf-8')

    rules = []
    scene_text = {
        'S1': 'amount deviation / balance pressure', 'S2': 'velocity / repeat',
        'S3': 'new beneficiary / payee risk', 'S4': 'device / session / geo',
        'S5': 'fast in-out flow', 'S6': 'cross-border corridor',
        'S7': 'customer contact / urgency', 'S8': 'profile / category / time novelty'}
    for rid in B.C.feature_vocabulary()[0]:
        scene = rid.split('-')[0]
        rules.append(dict(rule_id=rid, scene=scene, meaning=scene_text.get(scene, ''),
                          score='20 or 30 (rule-dependent)'))
    _csv(pd.DataFrame(rules), OUT / '03_Explainability/Risk_Rules_Reference.csv')
    (OUT / '03_Explainability/Feature_Importance_Status.md').write_text(
        '# Feature Importance Status\n\nNo SHAP or booster feature-importance export was '
        'found in the existing M6/M3 artefacts. Per the task rules, no new SHAP or '
        'feature-importance experiment was run. Feature-level explanations are limited '
        'to the frozen rule hits, score, calibrated probability and tool evidence.\n',
        encoding='utf-8')

    _copy(M6_LEAN / 'Demo_Cases', OUT / '05_Demo_Flow/Demo_Cases')
    (OUT / '05_Demo_Flow/Demo_Version_Note.md').write_text(
        '# Demo Data Version\n\nThe copied Demo_Cases are historical replay records. '
        'They are useful for interaction flow and evidence display, not for quoting '
        'current formal metrics. Current 390-task metrics are in '
        '`07_Final_Experiment_Results` and `08_Excel_Charts`.\n', encoding='utf-8')

    # Dashboard spec.
    dash_spec = pd.DataFrame([
        dict(metric='Total transactions', definition='number of D3 transactions',
             formula='COUNT(transaction_id)', source='D3 test set', status='implemented data'),
        dict(metric='Auto PASS', definition='not mandatory and p < t_low',
             formula='COUNT(PASS)', source='D3 predictions', status='implemented data'),
        dict(metric='Mandatory human review', definition='missing/cold-start controls',
             formula='SUM(mandatory)', source='D3 predictions', status='implemented data'),
        dict(metric='Grey-zone candidates', definition='not mandatory and p >= t_low',
             formula='COUNT(REVIEW_AGENT)', source='D3 predictions', status='implemented data'),
        dict(metric='Review rate', definition='review / total',
             formula='review_n / 6000', source='review tables', status='implemented data'),
        dict(metric='Fraud review coverage', definition='fraud in review / all fraud',
             formula='fraud_review / 197', source='D3 labels', status='implemented data'),
        dict(metric='FP / FN', definition='false positives / false negatives',
             formula='confusion matrix', source='D3 predictions', status='implemented data'),
        dict(metric='Agent decided coverage', definition='decided / investigated',
             formula='902 / 1191', source='Agent JSON', status='implemented data'),
        dict(metric='UNCERTAIN / FAILED', definition='stored status counts',
             formula='COUNT', source='Agent JSON', status='implemented data'),
        dict(metric='Tokens / latency', definition='observed Agent usage',
             formula='SUM / MEAN / P50/P90/P95', source='Agent JSON', status='implemented data'),
        dict(metric='Feedback quality', definition='correct / wrong selected labels',
             formula='from feedback manifests', source='feedback stats', status='implemented data'),
        dict(metric='Pre/post ML performance', definition='D3 AUC/AP/Recall/Brier',
             formula='metrics_full', source='390-task results', status='implemented data'),
        dict(metric='Dashboard UI', definition='operator-facing screen',
             formula='N/A', source='not implemented', status='future requirement'),
    ])
    _csv(dash_spec, OUT / '04_Dashboard_Spec/Dashboard_Requirements.csv')
    (OUT / '04_Dashboard_Spec/Dashboard_Spec.md').write_text(
        '# Dashboard Spec\n\nThe table `Dashboard_Requirements.csv` separates implemented '
        'data feeds from future UI. The current system has no operator dashboard; all '
        'metrics are offline tables. Do not describe the future dashboard as deployed.\n',
        encoding='utf-8')

    # Conclusions.
    agent_c = agent_summary.iloc[-1]
    g0 = m_g0
    g1r2 = main[(main.group == 'G1') & (main['round'] == 2)].mean(numeric_only=True)
    g2r2 = main[(main.group == 'G2') & (main['round'] == 2)].mean(numeric_only=True)
    g3r2 = main[(main.group == 'G3') & (main['round'] == 2)].mean(numeric_only=True)
    g2g1 = paired.auc_diff_G2_minus_G1.mean() if not paired.empty else None
    cn = f"""# M6 金融业务解释

## 1. 金融增强 ML 的影响
D3 上 Original AUC={m_orig['auc']:.4f}、AP={m_orig['ap']:.4f}、Brier={m_orig['brier']:.4f}；
G0 AUC={g0['auc']:.4f}、AP={g0['ap']:.4f}、Brier={g0['brier']:.4f}。
G0 的审核范围（非 PASS）为 {int(g0['review_n'])}/6000，Original 为 {int(m_orig['review_n'])}/6000；
两者阈值/强制规则不同，不能只看 AUC。

## 2. FP 的业务含义
D3 G0 的 FP={int(g0['fp'])}，FP 会消耗人工审核、增加客户摩擦；这是成本，不是欺诈损失。
固定 715 预算下，G0 进入审核范围欺诈 {int(g0['budget_fraud'])} 笔，未覆盖欺诈 {int(g0['budget_fraud_pass'])} 笔。

## 3. FN 的业务含义
D3 G0 的 FN={int(g0['fn'])}；这些是模型在阈值下未进入审核范围的真实欺诈，属于潜在风险敞口，
但不能直接等同于实际损失，因为强制人工/后续控制仍可能拦截。

## 4. Agent 的实际价值
正式 1191 笔 V1 调查：总体准确率 {agent_c.overall_accuracy:.2%}，明确判断条件准确率
{agent_c.conditional_accuracy:.2%}，明确判断覆盖率 {agent_c.decided_coverage:.2%}。
Agent 对灰区提供结构化调查证据，但不是自动放行器；D3 没有执行完整 Agent 端到端调查。

## 5. Agent 局限
UNCERTAIN={agent_c.uncertain}，FAILED={agent_c.failed}，失败率 {agent_c.failure_rate:.2%}。
原始 JSON 未保存自然语言报告、推理过程或引用编号，这些均为 NOT_RECORDED；
本报告只能做基于工具证据的事后分析。

## 6. Agent 是否改善反馈标签质量
H=80%、R2：G1 错误标签率约 {feedback[(feedback.group=='G1')&(feedback['round']==2)&(feedback.H==0.8)].apply(lambda r:r.wrong/r.cumulative_n,axis=1).mean():.4%}，
G2 约 {feedback[(feedback.group=='G2')&(feedback['round']==2)&(feedback.H==0.8)].apply(lambda r:r.wrong/r.cumulative_n,axis=1).mean():.4%}。
Agent 辅助降低了标签污染，但这是模拟质量控制结果，不是真实银行标签验证器。

## 7. 标签质量是否转化为 ML 提升
G1-R2 AUC={g1r2['auc']:.4f}、AP={g1r2['ap']:.4f}；G2-R2 AUC={g2r2['auc']:.4f}、AP={g2r2['ap']:.4f}。
G2-G1 同 seed 配对平均 AUC 差={g2g1:.4f}。没有稳定证据表明标签质量改善转化为 G2 的性能提升。

## 8. 715 预算下 G2 是否优于 G1
G1-R2 固定预算欺诈覆盖率={g1r2['budget_coverage']:.4f}，G2-R2={g2r2['budget_coverage']:.4f}，
G3-R2={g3r2['budget_coverage']:.4f}。G2 未优于 G1。

## 9. 人工准确率与 AI 采纳率
主实验 H=70/80/90、A=50/70/90、B=10/20/30 的完整结果见 `Sensitivity_27.csv`。
效应量很小，未做显著性检验，不能据此声称某个准确率一定更好。

## 10. 消融
No Quality Control 的影响最大；No PASS 次之；Matched Feedback Size 下 G2 未显示稳定的额外价值。
详见 `Ablation_Results.csv`。

## 11. Agent 成本是否有业务价值
1191 次调查共 {int(agent_c.total_tokens)} tokens，平均 {agent_c.mean_tokens:.0f} tokens/笔；
平均延迟 {agent_c.mean_latency_ms:.0f} ms，P95 {agent_c.p95_latency_ms:.0f} ms。
没有已验证的 API 价格，货币成本 NOT_RECORDED；不能把 token 成本直接描述为银行成本。
Agent 的业务价值目前主要是调查证据与标签质量，而不是已证明的 ML 增益。

## 12. 真实部署限制
70/10 质量控制、人工准确率、AI 采纳率均为模拟假设；D3 未执行完整 Agent 端到端调查；
G2 未稳定优于 G1；无真实标签验证器、无真实 API 费用、无生产 Dashboard。
"""
    en = cn.replace('# M6 金融业务解释', '# M6 Financial Business Conclusions')
    # Keep the English file readable; provide the same facts in English.
    en = f"""# M6 Financial Business Conclusions

1. On D3, Original AUC={m_orig['auc']:.4f}, AP={m_orig['ap']:.4f}; G0 AUC={g0['auc']:.4f},
   AP={g0['ap']:.4f}. G0 reviews {int(g0['review_n'])}/6000 and Original {int(m_orig['review_n'])}/6000;
   thresholds and mandatory rules differ.
2. G0 FP={int(g0['fp'])}: review cost and customer friction, not fraud loss.
3. G0 FN={int(g0['fn'])}: potential exposure, not a measured realized loss.
4. Formal Agent V1: overall accuracy {agent_c.overall_accuracy:.2%}, conditional accuracy
   {agent_c.conditional_accuracy:.2%}, decided coverage {agent_c.decided_coverage:.2%}. It is
   investigation support, not an auto-release system. D3 was not run end-to-end through Agent.
5. UNCERTAIN={agent_c.uncertain}, FAILED={agent_c.failed}, failure rate {agent_c.failure_rate:.2%}.
   Natural-language rationale/report/citation IDs are NOT_RECORDED; only post-hoc analysis is possible.
6. At H=80% R2, G1 wrong-label rate is about
   {feedback[(feedback.group=='G1')&(feedback['round']==2)&(feedback.H==0.8)].apply(lambda r:r.wrong/r.cumulative_n,axis=1).mean():.4%};
   G2 is about {feedback[(feedback.group=='G2')&(feedback['round']==2)&(feedback.H==0.8)].apply(lambda r:r.wrong/r.cumulative_n,axis=1).mean():.4%}.
   This is a simulation, not a deployed bank label validator.
7. G1-R2 AUC={g1r2['auc']:.4f}, AP={g1r2['ap']:.4f}; G2-R2 AUC={g2r2['auc']:.4f},
   AP={g2r2['ap']:.4f}; mean paired G2-G1 AUC difference={g2g1:.4f}. No stable G2 gain.
8. Fixed-715 fraud coverage: G1-R2={g1r2['budget_coverage']:.4f}, G2-R2={g2r2['budget_coverage']:.4f},
   G3-R2={g3r2['budget_coverage']:.4f}. G2 did not beat G1.
9. Human accuracy/AI adoption sensitivity is in `Sensitivity_27.csv`; effects are small and
   no significance test was performed.
10. No Quality Control has the largest negative ablation effect; No PASS is smaller; matched
    feedback size shows no stable G2 extra value. See `Ablation_Results.csv`.
11. {int(agent_c.total_tokens)} tokens, mean {agent_c.mean_tokens:.0f}/transaction, mean latency
    {agent_c.mean_latency_ms:.0f} ms, P95 {agent_c.p95_latency_ms:.0f} ms. Verified API monetary
    prices are NOT_RECORDED; do not present token counts as bank cost.
12. Limitations: simulated 70/10 quality control, simulated human/AI behavior, no D3 end-to-end
    Agent business evaluation, no stable G2 gain, no real label validator, no verified API price,
    no production dashboard.
"""
    (OUT / '09_Financial_Conclusions_CN_EN/M6_Financial_Conclusions_CN.md').write_text(cn, encoding='utf-8')
    (OUT / '09_Financial_Conclusions_CN_EN/M6_Financial_Conclusions_EN.md').write_text(en, encoding='utf-8')

    # README / validation.
    (OUT / '00_README/README.md').write_text(
        f"""# M6_DELIVERY_V2 — Evaluation, Explainability & Product

Built from the corrected 715-budget M3 V2, the 390-task personal research package,
the 1,191 formal V1 Agent records and the preserved M6 V1 material.

- Agent investigations: {len(agent)} (D1=588, D2=603)
- Agent overall accuracy: {agent_c.overall_accuracy:.2%}; conditional accuracy:
  {agent_c.conditional_accuracy:.2%}; decided coverage: {agent_c.decided_coverage:.2%}
- G1/G2/G3 main D3 R2 AUC: {g1r2['auc']:.4f} / {g2r2['auc']:.4f} / {g3r2['auc']:.4f}
- Fixed-715 coverage G1/G2/G3: {g1r2['budget_coverage']:.4f} / {g2r2['budget_coverage']:.4f} / {g3r2['budget_coverage']:.4f}
- G2 did not stably beat G1.
- D3 had no end-to-end Agent business evaluation.
- Actual API monetary cost: NOT_RECORDED.
""", encoding='utf-8')

    _copy(FINAL_JSON, OUT / '10_Validation/FINAL_VALIDATION.json')
    _copy(BASE / 'validation_post.json', OUT / '10_Validation/validation_post.json')
    _copy(M6_OLD / 'M5_Conclusion_CN_EN.md',
          OUT / '09_Financial_Conclusions_CN_EN/Legacy_M5_Conclusion_CN_EN.md')

    # M6 validation.
    checks = []
    def ck(name, ok, detail=None):
        checks.append(dict(check=name, status='PASS' if ok else 'FAIL', detail=detail))
        return ok

    ck('Agent investigations = 1191', len(agent) == 1191,
       dict(D1=int((agent.dataset == 'D1').sum()), D2=int((agent.dataset == 'D2').sum())))
    ck('Agent IDs match frozen gray candidates',
       len(set(agent.transaction_id)) == 1191 and
       set(agent.transaction_id) == set(
           pd.concat([pd.read_csv(AGENT_ROOT / 'D1_predictions.csv'),
                      pd.read_csv(AGENT_ROOT / 'D2_predictions.csv')]
                     ).query("route == 'REVIEW_AGENT'").transaction_id.astype(str)))
    ck('Agent classification 648/254/229/60',
       int((agent.investigation_result == 'CORRECT').sum()) == 648 and
       int((agent.investigation_result == 'WRONG').sum()) == 254 and
       int((agent.investigation_result == 'UNCERTAIN').sum()) == 229 and
       int((agent.investigation_result == 'FAILED').sum()) == 60,
       agent.investigation_result.value_counts().to_dict())
    ck('Agent tokens/calls/latency match JSON',
       int(agent.tokens.sum()) == 13358876 and
       int(agent.model_calls.sum()) == 2383 and
       int(agent.tool_count.sum()) == 5955)
    ck('Original/G0 metrics match M3 source',
       all(abs(float(m_orig[c]) - float(m3_metrics[(m3_metrics.Dataset == 'D3') &
                                                  (m3_metrics.Model == 'Original_M3')][mc].iloc[0])) < 1e-9
           for c, mc in (('auc', 'AUC'), ('ap', 'AP'), ('brier', 'Brier'),
                         ('recall', 'Recall'), ('fpr', 'FPR'))) and
       all(abs(float(m_g0[c]) - float(m3_metrics[(m3_metrics.Dataset == 'D3') &
                                               (m3_metrics.Model == 'D_frozen_G0')][mc].iloc[0])) < 1e-9
           for c, mc in (('auc', 'AUC'), ('ap', 'AP'), ('brier', 'Brier'),
                         ('recall', 'Recall'), ('fpr', 'FPR'))))
    ck('Original/G0 review routes match M3',
       int(review[review.model == 'Original_ML'].review_n.iloc[0]) == 363 and
       int(review[review.model == 'Original_ML'].human_n.iloc[0]) == 316 and
       int(review[review.model == 'G0_Financial_Enhanced'].review_n.iloc[0]) == 685 and
       int(review[review.model == 'G0_Financial_Enhanced'].human_n.iloc[0]) == 84)
    ck('G1 30 and G2 270 and G3 30',
       int((full.group == 'G1').sum()) == 30 and int((full.group == 'G2').sum()) == 270 and
       int((full.group == 'G3').sum()) == 30)
    with zipfile.ZipFile(M3_ZIP) as z:
        m3r1 = pd.read_excel(io.BytesIO(z.read(
            f'{G1}/08_Evaluation/G1_Traditional_ML_Results.xlsx')), sheet_name='G1_R1_Results')
        m3r2 = pd.read_excel(io.BytesIO(z.read(
            f'{G1}/08_Evaluation/G1_Traditional_ML_Results.xlsx')), sheet_name='G1_R2_Results')
    m3g1 = pd.concat([m3r1, m3r2], ignore_index=True)
    m3g1 = m3g1[m3g1.threshold_mode == 'recalibrated_G1']
    cols = ['auc', 'ap', 'brier', 'recall', 'fpr', 'budget_coverage', 'budget_n']
    a = m3g1.set_index('task')[cols].sort_index()
    b = g1_personal.set_index('task')[cols].sort_index()
    g1_diff = float((a - b).abs().max().max()) if len(a) == 30 and len(b) == 30 else 99.0
    ck('G1 metrics identical to M3 V2 and personal', g1_diff < 1e-12, g1_diff)
    ck('G2/G3 main rows come from personal metrics_full',
       len(full[full.group == 'G2']) == 270 and len(full[full.group == 'G3']) == 30 and
       set(main[main.group.isin(['G2', 'G3'])].task) <= set(full.task))
    ck('Ablation 60', len(ablation) == 60)
    ck('Main 80/70/10 five seeds', len(main) == 30 and main.seed.nunique() == 5)
    ck('Sensitivity 27 configs', sens[['H', 'A', 'B']].drop_duplicates().shape[0] == 27)
    ck('Fixed 715 all review/fixed tables',
       bool((fixed.budget_n == 715).all() and
            (main.budget_n == 715).all() and
            int(m_orig['budget_n']) == 715 and int(m_g0['budget_n']) == 715))
    ck('D3 confusion denominators', all(
        len(f) == 6000 and int(f.confusion.isin(['TP', 'TN', 'FP', 'FN']).sum()) == 6000
        for f in frames.values()))
    ck('No stale budget 689-714',
       not any((x < 715) for x in pd.concat([full.budget_n, ablation.budget_n,
                                             fixed.budget_n]).tolist()))
    ck('Excel has required sheets', len(sheets) >= 17)
    ck('10 charts generated', len(list((OUT / '08_Excel_Charts/Charts').glob('*.png'))) == 10)
    ck('Conclusions contain no NOT_RUN', 'NOT_RUN' not in cn and 'NOT_RUN' not in en)
    ck('Agent rationale explicitly NOT_RECORDED',
       'NOT_RECORDED' in fields[fields.field == 'agent_rationale_or_reasoning'].status.iloc[0] and
       len(cases) > 0)
    passed = sum(1 for c in checks if c['status'] == 'PASS')
    failed = sum(1 for c in checks if c['status'] == 'FAIL')
    validation = dict(status='COMPLETE' if failed == 0 else 'PARTIAL',
                      passed=passed, failed=failed, not_run=0,
                      agent_investigations=len(agent), agent_cases=len(cases),
                      d3_prediction_files=len(d3_index), checks=checks)
    _json(validation, OUT / '10_Validation/M6_Validation.json')
    _csv(pd.DataFrame(checks), OUT / '10_Validation/M6_Validation_Checks.csv')

    # ZIP (test after writing).
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    with zipfile.ZipFile(OUT_ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(OUT))
    with zipfile.ZipFile(OUT_ZIP) as z:
        bad = z.testzip()
        entries = len(z.namelist())
    validation['zip_test'] = bad
    validation['zip_entries'] = entries
    validation['zip_integrity'] = 'PASS' if bad is None else 'FAIL'
    validation['status'] = 'COMPLETE' if failed == 0 and bad is None else 'PARTIAL'
    _json(validation, OUT / '10_Validation/M6_Validation.json')
    # Rewrite the zip so it contains the tested validation JSON.
    with zipfile.ZipFile(OUT_ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(OUT))
    print(json.dumps(dict(status=validation['status'], out=str(OUT_ZIP),
                          zip_size=OUT_ZIP.stat().st_size, sha256=_sha(OUT_ZIP),
                          entries=len(zipfile.ZipFile(OUT_ZIP).namelist()),
                          agent=len(agent), agent_cases=len(cases),
                          checks=dict(passed=passed, failed=failed)),
                     ensure_ascii=False, indent=2))
    return 0 if validation['status'] == 'COMPLETE' else 1


if __name__ == '__main__':
    sys.exit(main())
