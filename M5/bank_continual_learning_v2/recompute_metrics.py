"""Recompute every D2/D3 metric from saved per-transaction predictions.

No LightGBM training, no threshold change, no calibration change.  The corrected
715-review budget keeps every mandatory row first and then fills from non-mandatory
rows in stable (-p, transaction_id) order, with no duplicate counting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bcl_v2 as B

BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'results'
MODELS = BASE / 'models'
TASKS = B.task_specs('full') + B.task_specs('ablation-only')
TASK_BY_ID = {t['task']: t for t in TASKS}
MODE_TASKS = {
    'full': B.task_specs('full'),
    'ablation': B.task_specs('ablation-only'),
    'g1': B.task_specs('g1-only'),
    'main': B.task_specs('main-only'),
    'smoke': B.task_specs('smoke'),
}


def _align(pred: pd.DataFrame, base: pd.DataFrame, gt_map: dict) -> pd.DataFrame:
    ids = base.transaction_id.astype(str).tolist()
    p = pred.set_index(pred.transaction_id.astype(str))['p']
    out = pd.DataFrame(dict(transaction_id=ids,
                            gt=[int(gt_map[t]) for t in ids],
                            p=[float(p[t]) for t in ids]))
    if out.p.isna().any() or not np.isfinite(out.p).all():
        raise ValueError('missing/non-finite prediction')
    if ((out.p < 0) | (out.p > 1)).any():
        raise ValueError('prediction outside [0,1]')
    return out


def _independent_budget(pred: pd.DataFrame, mnd: np.ndarray) -> dict:
    p = pred.p.to_numpy(dtype=float)
    tid = pred.transaction_id.astype(str).to_numpy()
    y = pred['gt'].to_numpy(dtype=int)
    order = sorted(range(len(p)), key=lambda i: (-p[i], tid[i]))
    keep = set(int(i) for i in np.flatnonzero(mnd))
    eligible = [i for i in order if not mnd[i]]
    remaining = max(0, B.BUDGET - len(keep))
    keep.update(eligible[:remaining])
    k = np.zeros(len(p), dtype=bool)
    k[list(keep)] = True
    return dict(budget_n=int(k.sum()), budget_fraud=int((k & (y == 1)).sum()),
                budget_coverage=float((k & (y == 1)).sum() / max(1, (y == 1).sum())),
                budget_precision=float((k & (y == 1)).sum() / max(1, k.sum())),
                budget_fraud_pass=int(((~k) & (y == 1)).sum()))


def _row(task: dict, dataset: str, pred: pd.DataFrame, mnd: np.ndarray,
         t_low: float, meta: dict, threshold_mode: str = 'recalibrated') -> dict:
    m = B.metrics(pred, t_low, mnd)
    ind = _independent_budget(pred, mnd)
    for key in ('budget_n', 'budget_fraud', 'budget_coverage',
                'budget_precision', 'budget_fraud_pass'):
        if m[key] != ind[key]:
            raise AssertionError(f'{task["task"]} {dataset} {key}: '
                                 f'{m[key]} != independent {ind[key]}')
    if m['budget_n'] != min(B.BUDGET, len(pred)) and int(mnd.sum()) <= B.BUDGET:
        raise AssertionError(f'{task["task"]} {dataset}: budget_n={m["budget_n"]}')
    cfg = task['cfg']
    y = pred['gt'].to_numpy(dtype=int)
    p = pred.p.to_numpy(dtype=float)
    nonpass = mnd | (p >= t_low)
    row = dict(
        config=f"{cfg['H']:.2f}/{cfg['A']:.2f}/{cfg['B']:.2f}",
        H=cfg['H'], A=cfg['A'], B=cfg['B'], seed=cfg['seed'],
        group=task['group'].upper(), round=task['round'],
        ablation=task['ablation'], task=task['task'], dataset=dataset,
        threshold_mode=threshold_mode,
        n_train=int(meta['n_train']), t_low=float(t_low),
        added=int(meta['added']), reused=True,
        source='recomputed_from_saved_predictions',
        **m,
        pass_n=int((~nonpass).sum()),
        human_n=int(mnd.sum()),
        agent_n=int((nonpass & ~mnd).sum()),
        fraud_review=int((nonpass & (y == 1)).sum()),
        normal_review_n=int((nonpass & (y == 0)).sum()),
    )
    return row


def main() -> int:
    d3pred, d3base, d3rules, d3gt = B.dataset_parts('D3')
    mand3 = B.L.Trainer.mandatory(d3base, d3rules)
    d2pred, d2base, d2rules, d2gt = B.dataset_parts('D2')
    mand2 = B.L.Trainer.mandatory(d2base, d2rules)

    rows_by_mode = {k: [] for k in MODE_TASKS}
    d2_rows, fixed_rows, d2_fixed_rows = [], [], []
    old_budget, new_budget, issues = [], [], []
    fixed_t = float(B.V1_T)
    done = 0
    for task in TASKS:
        d = MODELS / task['task']
        if not all((d / f).exists() for f in
                   ('COMPLETE.json', 'predictions_D3.csv', 'metrics.json')):
            issues.append(f"missing model: {task['task']}")
            continue
        meta = json.loads((d / 'COMPLETE.json').read_text(encoding='utf-8'))
        old = json.loads((d / 'metrics.json').read_text(encoding='utf-8'))
        if 'budget_n' in old:
            old_budget.append(int(old['budget_n']))
        t_low = float(meta['threshold'])
        p3 = _align(pd.read_csv(d / 'predictions_D3.csv'), d3base, d3gt)
        row3 = _row(task, 'D3', p3, mand3, t_low, meta, 'recalibrated')
        fixed3 = _row(task, 'D3', p3, mand3, fixed_t, meta, 'fixed_G0')
        fixed_rows.append(fixed3)
        B.C.dumpj(d / 'metrics.json', row3)
        new_budget.append(int(row3['budget_n']))
        if row3['budget_conflict']:
            issues.append(f"budget conflict: {task['task']} mandatory={row3['budget_mandatory']}")
        for mode, specs in MODE_TASKS.items():
            if task['task'] in {t['task'] for t in specs}:
                rows_by_mode[mode].append(row3)
        if task['round'] == 1 and (d / 'predictions_D2.csv').exists():
            p2 = _align(pd.read_csv(d / 'predictions_D2.csv'), d2base, d2gt)
            row2 = _row(task, 'D2', p2, mand2, t_low, meta, 'recalibrated')
            d2_rows.append(row2)
            d2_fixed_rows.append(_row(task, 'D2', p2, mand2, fixed_t, meta, 'fixed_G0'))
        done += 1

    for mode, rows in rows_by_mode.items():
        pd.DataFrame(rows).to_csv(RESULTS / f'metrics_{mode}.csv', index=False)
    pd.DataFrame(d2_rows).to_csv(RESULTS / 'metrics_d2.csv', index=False)
    pd.DataFrame(fixed_rows).to_csv(RESULTS / 'metrics_fixed.csv', index=False)
    pd.DataFrame(d2_fixed_rows).to_csv(RESULTS / 'metrics_d2_fixed.csv', index=False)
    report = dict(
        tasks_expected=len(TASKS), tasks_recomputed=done,
        g1=int(sum(1 for r in rows_by_mode['g1'])),
        g2=int(sum(1 for r in rows_by_mode['full'] if r['group'] == 'G2')),
        g3=int(sum(1 for r in rows_by_mode['full'] if r['group'] == 'G3')),
        ablation=int(len(rows_by_mode['ablation'])),
        d2_rows=len(d2_rows), fixed_rows=len(fixed_rows),
        d2_fixed_rows=len(d2_fixed_rows),
        old_budget_n=dict(min=min(old_budget) if old_budget else None,
                          max=max(old_budget) if old_budget else None,
                          n_not_715=int(sum(1 for x in old_budget if x != B.BUDGET)),
                          n=len(old_budget)),
        new_budget_n=dict(min=min(new_budget) if new_budget else None,
                          max=max(new_budget) if new_budget else None,
                          n_not_715=int(sum(1 for x in new_budget if x != B.BUDGET)),
                          n=len(new_budget)),
        independent_budget_checks=done,
        issues=issues,
    )
    B.C.dumpj(RESULTS / 'recompute_report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not issues else 1


if __name__ == '__main__':
    sys.exit(main())
