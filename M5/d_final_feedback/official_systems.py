"""System-level (end-to-end) evaluation for New D3, plus cross-dataset agent comparison.

Only the four pre-registered 70%-main-experiment systems are investigated end-to-end:
    D0_noagent      frozen D, no AI
    D0_v1           frozen D + V1-score
    G2R1_70_v1      G2-R1-70% model + V1-score
    G2R2_70_v1      G2-R2-70% model + V1-score

Each system uses ITS OWN probabilities, threshold and therefore its own gray zone; an agent result is
reused only for the same system (same input hash + config hash), never across systems.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402
import learn as L  # noqa: E402
import official as O  # noqa: E402

SYSTEMS = {
    'D0_noagent': dict(model='D0', investigate=False),
    'D0_v1': dict(model='D0', investigate=True),
    'G2R1_70_v1': dict(model='G2-R1-70', investigate=True),
    'G2R2_70_v1': dict(model='G2-R2-70', investigate=True),
}


def _model_probabilities(out: Path, model: str, name: str) -> tuple[np.ndarray, float, pd.Series]:
    store = O.store_dir(out)
    """Probabilities + threshold for one model on one official dataset."""
    tr = L.Trainer()
    gt = pd.read_csv(O._dataset(name) / 'data/test/labels.csv').set_index('transaction_id').is_fraud_synthetic
    if model == 'D0':
        frozen = O.frozen_d_probs(name)
        return frozen['p'].loc[gt.index].to_numpy(), frozen['t_low'], gt
    pth = store / 'predictions' / f'{model}_{name}.csv'
    if not pth.exists():
        raise SystemExit(f'missing predictions for {model} on {name}: {pth.name}')
    p = pd.read_csv(pth).set_index('transaction_id').p_b.loc[gt.index].to_numpy()
    thr = json.loads((store / 'models' / model / 'thresholds.json').read_text())['thresholds']['B']['t_low']
    return p, thr, gt


def prepare_system(run_id: str, tag: str) -> int:
    out = O.RESULTS / run_id
    if tag not in SYSTEMS:
        raise SystemExit(f'unknown system {tag}; allowed: {list(SYSTEMS)}')
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    if 'final_test' not in st:
        raise SystemExit('systems are prepared only after every model is frozen (final-test done)')
    model = SYSTEMS[tag]['model']
    p, thr, gt = _model_probabilities(out, model, 'new_d3')
    mandatory = O.Trainer_mandatory(L.Trainer(), 'new_d3')
    agent = (p >= thr) & (p <= C.T_HIGH) & ~mandatory
    rules = O._rules('new_d3')
    base = pd.read_csv(O._dataset('new_d3') / 'data/test/base_features.csv', low_memory=False).set_index('transaction_id')
    cand = pd.DataFrame(dict(transaction_id=gt.index[agent], D_p=p[agent],
                             D_route='REVIEW_AGENT'))
    cand.to_csv(out / f'SYS_{tag}_agent_candidates.csv', index=False)
    with (out / f'SYS_{tag}_score_context.jsonl').open('w', encoding='utf-8') as f:
        for tid in cand.transaction_id:
            r = rules[tid]
            b = base.loc[tid]
            f.write(json.dumps(dict(
                transaction_id=tid, p_b=float(p[list(gt.index).index(tid)]),
                total_score=r['total_score'], scene_scores=r['scenes'],
                rule_hits=[dict(rule_id=k, score=v) for k, v in r['hits'].items()],
                interaction_ids=r['interactions'], interaction_bonus=r['bonus'],
                missing_reasons=r['missing_reasons'],
                transaction=dict(amount=float(b['amount']), currency=str(b['currency']),
                                 timestamp=str(b['decision_time_utc']),
                                 beneficiary_id=str(b['beneficiary_id_hash']),
                                 device_id=str(b['device_id_hash']), country=str(b.get('ip_country', '')),
                                 history_txn_count=float(b['history_txn_count']))),
                ensure_ascii=False) + '\n')
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    st[f'prepare_sys_{tag}'] = dict(model=model, threshold=thr, candidates=int(agent.sum()),
                                    dataset='new_d3', investigate=SYSTEMS[tag]['investigate'])
    C.dumpj(out / 'status.json', st)
    print(json.dumps(st[f'prepare_sys_{tag}'], ensure_ascii=False))
    return 0


def _agent_verdicts(out: Path, prefix: str) -> dict:
    d = {}
    for p in sorted((out / f'{prefix}_v1_score_results').glob('*.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        d[r['transaction_id']] = r.get('reference_label')
    return d


def final_system_eval(run_id: str) -> int:
    out = O.RESULTS / run_id
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    if 'final_test' not in st:
        raise SystemExit('final-test must be recorded first')
    rows, pred_rows = [], []
    for tag, spec in SYSTEMS.items():
        p, thr, gt = _model_probabilities(out, spec['model'], 'new_d3')
        mandatory = O.Trainer_mandatory(L.Trainer(), 'new_d3')
        agent_mask = (p >= thr) & (p <= C.T_HIGH) & ~mandatory
        verdicts = _agent_verdicts(out, f'SYS_{tag}') if spec['investigate'] else {}
        if spec['investigate'] and not verdicts:
            raise SystemExit(f'{tag}: no V1 investigations recorded; run investigate --system {tag}')
        final = np.array(['REVIEW_HUMAN'] * len(p), dtype=object)
        final[~mandatory & ~agent_mask] = 'PASS'
        ai_to_human = 0
        for i, tid in enumerate(gt.index):
            if not agent_mask[i]:
                continue
            v = verdicts.get(tid)
            if v in ('FRAUD', 'NORMAL'):
                final[i] = v
            else:                       # UNCERTAIN / technical failure -> human review
                final[i] = 'REVIEW_HUMAN'
                ai_to_human += 1
        decided = np.isin(final, ['FRAUD', 'NORMAL'])
        y = gt.to_numpy()
        tp = int(((final == 'FRAUD') & (y == 1)).sum()); fp = int(((final == 'FRAUD') & (y == 0)).sum())
        tn = int(((final == 'NORMAL') & (y == 0)).sum()); fn = int(((final == 'NORMAL') & (y == 1)).sum())
        rows.append(dict(system=tag, model=spec['model'], t_low=thr, n=len(p),
                         pass_n=int((final == 'PASS').sum()),
                         direct_human=int(mandatory.sum()),
                         ai_reviewed=int(agent_mask.sum()),
                         ai_to_human=ai_to_human,
                         pending=int((final == 'REVIEW_HUMAN').sum()),
                         decided=int(decided.sum()), coverage=float(decided.mean()),
                         accuracy=float(((final == y.map({1: 'FRAUD', 0: 'NORMAL'})).to_numpy()
                                         & decided).sum() / max(1, decided.sum())),
                         recall=float(tp / max(1, int((y == 1).sum()))),
                         fpr=float(fp / max(1, int((y == 0).sum()))),
                         precision=float(tp / max(1, tp + fp)),
                         f1=float(2 * tp / max(1, 2 * tp + fp + fn)),
                         ai_calls=('n/a' if not spec['investigate'] else None)))
        pred_rows.append(pd.DataFrame(dict(system=tag, transaction_id=gt.index, ground_truth=y,
                                           p_b=p, t_low=thr, route_agent=agent_mask,
                                           mandatory=mandatory, final_decision=final)))
    pd.DataFrame(rows).to_csv(out / 'final_system_compare.csv', index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(out / 'final_system_predictions.csv', index=False)
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    st['final_systems'] = dict(systems=list(SYSTEMS), rows=len(rows))
    C.dumpj(out / 'status.json', st)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def agent_cross_dataset(run_id: str) -> int:
    """Pooled V0/V1 metrics over D1..D3 from raw per-transaction results (not averaged)."""
    out = O.RESULTS / run_id
    rows = []
    frames = {}
    for round_no, name in ((1, 'new_d1'), (2, 'new_d2'), (3, 'new_d3')):
        gt = pd.read_csv(O._dataset(name) / 'data/test/labels.csv').set_index('transaction_id').is_fraud_synthetic
        for v in ('v0', 'v1'):
            pth = out / f'D{round_no}_{v}_score_results'
            if not pth.exists():
                continue
            rec = {}
            for f in pth.glob('*.json'):
                r = json.loads(f.read_text(encoding='utf-8'))
                rec[r['transaction_id']] = r
            if not rec:
                continue
            ids = [t for t in gt.index if t in rec]
            pred = pd.Series([rec[t]['reference_label'] for t in ids], index=ids)
            y = gt.loc[ids]
            m = __import__('evaluate').metrics(y, pred) if False else None
            tp = int(((pred == 'FRAUD') & (y == 1)).sum()); fp = int(((pred == 'FRAUD') & (y == 0)).sum())
            tn = int(((pred == 'NORMAL') & (y == 0)).sum()); fn = int(((pred == 'NORMAL') & (y == 1)).sum())
            un = int((pred == 'UNCERTAIN').sum())
            rows.append(dict(dataset=f'D{round_no}', dataset_name=name, agent=v, n=len(ids),
                             tp=tp, fp=fp, tn=tn, fn=fn, uncertain=un,
                             accuracy=(tp + tn) / len(ids),
                             coverage=(tp + tn + fp + fn) / len(ids),
                             recall=tp / max(1, int((y == 1).sum())),
                             fpr=fp / max(1, int((y == 0).sum())),
                             precision=tp / max(1, tp + fp), f1=2 * tp / max(1, 2 * tp + fp + fn),
                             failure=int(sum(1 for t in ids if rec[t].get('error'))),
                             calls=int(sum(rec[t].get('model_calls', 0) for t in ids)),
                             tokens=int(sum(rec[t].get('tokens', 0) for t in ids)),
                             latency_mean=float(np.mean([rec[t].get('agent_latency_ms', 0) for t in ids]))))
            frames[(round_no, v)] = (pred, y)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'agent_cross_dataset_compare.csv', index=False)
    combined = []
    for v in ('v0', 'v1'):
        parts = [frames[k] for k in frames if k[1] == v]
        if not parts:
            continue
        pred = pd.concat([p for p, _ in parts]); y = pd.concat([t for _, t in parts])
        tp = int(((pred == 'FRAUD') & (y == 1)).sum()); fp = int(((pred == 'FRAUD') & (y == 0)).sum())
        tn = int(((pred == 'NORMAL') & (y == 0)).sum()); fn = int(((pred == 'NORMAL') & (y == 1)).sum())
        combined.append(dict(agent=v, n=len(pred), tp=tp, fp=fp, tn=tn, fn=fn,
                             accuracy=(tp + tn) / len(pred), coverage=(tp + tn + fp + fn) / len(pred),
                             recall=tp / max(1, int((y == 1).sum())), fpr=fp / max(1, int((y == 0).sum())),
                             precision=tp / max(1, tp + fp), f1=2 * tp / max(1, 2 * tp + fp + fn)))
    pd.DataFrame(combined).to_csv(out / 'agent_combined_metrics.csv', index=False)
    print(json.dumps(dict(datasets=len(df), combined=len(combined))))
    return 0
