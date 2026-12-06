"""Reload saved V2 models and verify saved predictions without retraining.

Usage:
    python -B verify_models.py --smoke

For every expected smoke task the six artefacts (booster, encoder, calibration,
thresholds, COMPLETE manifest, saved predictions) are loaded from disk, D3 (and D2
for round 1) are re-scored row by row, and the maximum numeric difference is
recorded.  Missing models are reported as NOT_RUN, never as PASS.

Exit codes: 0 all checks PASS, 1 any FAIL, 2 no FAIL but NOT_RUN.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bcl_v2 as B

OUT = Path(__file__).resolve().parent
MODELS = OUT / 'models'
REQUIRED = ('booster.txt', 'encoder.json', 'calibration.json', 'thresholds.json',
            'config.json', 'feedback_manifest.csv', 'predictions_D3.csv',
            'metrics.json', 'manifest.json', 'COMPLETE.json')


def _encoder(path: Path):
    payload = json.loads(path.read_text(encoding='utf-8'))
    enc = B.C.delivery().Encoder()
    enc.columns = payload['columns']
    enc.cats = payload['cats']
    enc.maps = payload['maps']
    return enc


def _calibrate(raw: np.ndarray, cal: dict) -> np.ndarray:
    clip = float(cal['clip'])
    z = np.log(np.clip(raw, clip, 1 - clip) / (1 - np.clip(raw, clip, 1 - clip)))
    return 1 / (1 + np.exp(-(float(cal['coef']) * z + float(cal['intercept']))))


def _score(booster, enc, base, rules, rule_ids, inter_ids):
    x, _ = B.C.d_design(base, rules, rule_ids, inter_ids)
    return booster.predict(enc.transform(x), num_threads=2)


def _compare(saved: pd.DataFrame, ids, p, label: str) -> tuple[float, list[str]]:
    issues = []
    if 'transaction_id' not in saved.columns or 'p' not in saved.columns:
        return float('inf'), [f'{label}: missing transaction_id/p columns']
    s = saved.copy()
    s['transaction_id'] = s.transaction_id.astype(str)
    if len(s) != len(ids):
        issues.append(f'{label}: saved n={len(s)} expected {len(ids)}')
    if set(s.transaction_id) != set(ids):
        issues.append(f'{label}: saved transaction_id set differs')
    joined = pd.DataFrame(dict(transaction_id=ids, p=p)).merge(
        s[['transaction_id', 'p']], on='transaction_id', how='left',
        suffixes=('_new', '_saved'))
    if joined['p_saved'].isna().any():
        issues.append(f'{label}: saved prediction missing for {int(joined.p_saved.isna().sum())} ids')
        return float('inf'), issues
    diff = (joined.p_new.astype(float) - joined.p_saved.astype(float)).abs().to_numpy()
    max_diff = float(np.nanmax(diff)) if len(diff) else 0.0
    if not np.isfinite(max_diff) or max_diff > 1e-8:
        issues.append(f'{label}: max abs difference {max_diff:.3e} > 1e-8')
    return max_diff, issues


def verify_task(task: dict, d3_cache, d2_cache) -> dict:
    tid = task['task']
    d = MODELS / tid
    missing = [f for f in REQUIRED if not (d / f).exists()]
    if not d.exists():
        return dict(task=tid, status='NOT_RUN', reason='model directory missing',
                    max_abs_diff=None, issues=[])
    if missing:
        return dict(task=tid, status='FAIL', max_abs_diff=None,
                    issues=[f'missing cached files: {missing}'])
    issues = []
    try:
        complete = json.loads((d / 'COMPLETE.json').read_text(encoding='utf-8'))
        config = json.loads((d / 'config.json').read_text(encoding='utf-8'))
        cal = json.loads((d / 'calibration.json').read_text(encoding='utf-8'))
        thresholds = json.loads((d / 'thresholds.json').read_text(encoding='utf-8'))
        metrics_saved = json.loads((d / 'metrics.json').read_text(encoding='utf-8'))
        if complete.get('state') != 'COMPLETE':
            issues.append('COMPLETE.json state is not COMPLETE')
        if complete.get('booster_sha') != B.C.sha(d / 'booster.txt'):
            issues.append('booster sha256 mismatch')
        if config.get('config') != task['cfg']:
            issues.append(f"config mismatch: {config.get('config')} != {task['cfg']}")
        if config.get('group') != task['group'] or config.get('round') != task['round']:
            issues.append('config group/round mismatch')
        if complete.get('group') != task['group'] or complete.get('round') != task['round']:
            issues.append('COMPLETE group/round mismatch')
        if int(config.get('seed', -1)) != int(task['cfg']['seed']):
            issues.append('seed mismatch')
        if float(thresholds['thresholds']['B']['t_low']) != float(complete['threshold']):
            issues.append('threshold mismatch')

        prev, _rules = B.build_task_feedback(task['cfg'], task['group'],
                                             task['round'], task['ablation'])
        fb = prev[task['group']]
        key = B._feedback_key(fb)
        if complete.get('feedback_hash') != key:
            issues.append('feedback hash mismatch')
        if len(fb) != int(complete.get('added', -2)):
            issues.append('feedback manifest row count mismatch')
        if len(pd.read_csv(d / 'feedback_manifest.csv')) != int(complete.get('added', -2)):
            issues.append('feedback_manifest.csv row count mismatch')
        if not np.isfinite([float(cal['coef']), float(cal['intercept'])]).all():
            issues.append('non-finite calibration')

        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(d / 'booster.txt'))
        enc = _encoder(d / 'encoder.json')
        rule_ids, inter_ids = B.C.feature_vocabulary()

        pred3, base3, rules3, gt3 = d3_cache
        ids3 = base3.transaction_id.astype(str).tolist()
        p3 = _calibrate(_score(booster, enc, base3, rules3, rule_ids, inter_ids), cal)
        saved3 = pd.read_csv(d / 'predictions_D3.csv')
        max3, issues3 = _compare(saved3, ids3, p3, 'D3')
        issues.extend(issues3)

        max2 = None
        if task['round'] == 1:
            if not (d / 'predictions_D2.csv').exists():
                issues.append('R1: missing predictions_D2.csv')
            else:
                pred2, base2, rules2, _gt2 = d2_cache
                ids2 = base2.transaction_id.astype(str).tolist()
                p2 = _calibrate(_score(booster, enc, base2, rules2, rule_ids, inter_ids), cal)
                max2, issues2 = _compare(pd.read_csv(d / 'predictions_D2.csv'),
                                         ids2, p2, 'D2')
                issues.extend(issues2)

        # Recompute the reported metrics from the re-scored D3 probabilities.
        mandatory = B.L.Trainer.mandatory(base3, rules3)
        pred = pd.DataFrame(dict(transaction_id=base3.transaction_id.astype(str),
                                 gt=[int(gt3[t]) for t in base3.transaction_id],
                                 p=p3))
        recomputed = B.metrics(pred, float(complete['threshold']), mandatory)
        for key_name in ('auc', 'ap', 'brier', 'recall', 'fpr',
                         'budget_coverage', 'budget_precision'):
            old = metrics_saved.get(key_name)
            new = recomputed.get(key_name)
            if old is None or not np.isfinite(float(old)) or \
                    abs(float(old) - float(new)) > 1e-8:
                issues.append(f'{key_name} saved={old} recomputed={new}')
                break

        max_diff = max([x for x in (max3, max2) if x is not None])
        status = 'PASS' if not issues else 'FAIL'
        return dict(task=tid, status=status, max_abs_diff=max_diff,
                    max_abs_diff_D3=max3, max_abs_diff_D2=max2,
                    n_train=int(complete.get('n_train', -1)), issues=issues)
    except Exception as exc:
        return dict(task=tid, status='FAIL', max_abs_diff=None,
                    issues=[f'{type(exc).__name__}: {exc}'])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke', action='store_true',
                       help='verify the six smoke models (80/70/10, seed 1001)')
    group.add_argument('--g1-only', action='store_true',
                       help='verify the 30 traditional G1 models')
    a = ap.parse_args(argv)
    mode = 'smoke' if a.smoke else 'g1'
    spec_mode = 'smoke' if a.smoke else 'g1-only'
    tasks = B.task_specs(spec_mode)
    d3_cache = B.dataset_parts('D3')
    d2_cache = B.dataset_parts('D2')
    results = [verify_task(t, d3_cache, d2_cache) for t in tasks]
    checked = [r for r in results if r['status'] != 'NOT_RUN']
    diffs = [r['max_abs_diff'] for r in checked if r['max_abs_diff'] is not None]
    failed = sum(1 for r in results if r['status'] == 'FAIL')
    not_run = sum(1 for r in results if r['status'] == 'NOT_RUN')
    if failed:
        status = 'FAIL'
    elif not_run:
        status = 'NOT_RUN'
    else:
        status = 'PASS'
    out = dict(mode=mode, status=status, checks=len(results),
               passed=sum(1 for r in results if r['status'] == 'PASS'),
               failed=failed, not_run=not_run,
               max_numeric_difference=(max(diffs) if diffs else None),
               tasks=results)
    path = OUT / f'verify_models_{mode}.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(status=status, passed=out['passed'], failed=failed,
                          not_run=not_run, max_numeric_difference=out['max_numeric_difference'],
                          tasks=[dict(task=r['task'], status=r['status'],
                                      max_abs_diff=r['max_abs_diff'],
                                      issues=r['issues']) for r in results]),
                     ensure_ascii=False, indent=1))
    print(f'wrote {path}')
    if failed:
        return 1
    if not_run:
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
