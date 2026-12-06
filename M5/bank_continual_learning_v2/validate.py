"""Validation for Bank Continual Learning V2.

--pre   data, feedback logic, task inventory, shared labels, partition isolation,
        random mechanism, quality control and D3-leakage checks (no models required).
--post  actual models, training manifests, metrics, cache completeness and cumulative
        training data (models absent are reported as NOT_RUN, never as PASS).

Exit codes: 0 all checks PASS, 1 any FAIL, 2 no FAIL but NOT_RUN checks.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import bcl_v2 as B

OUT = Path(__file__).resolve().parent
RESULTS = OUT / 'results'
MODELS = OUT / 'models'
CHECKS: list[dict] = []


def add(name: str, ok: bool | None, detail=None):
    status = 'NOT_RUN' if ok is None else ('PASS' if bool(ok) else 'FAIL')
    CHECKS.append(dict(check=name, status=status, detail=detail))
    return status


def _ids(df) -> set:
    return set(df.transaction_id.astype(str))


def _pass_frame(df, cols=('transaction_id', 'training_label')):
    return (df[df.route == 'PASS'][list(cols)].sort_values('transaction_id')
            .reset_index(drop=True))


def _human_frame(df, cols=('transaction_id', 'human', 'training_label')):
    return (df[df.route == 'REVIEW_HUMAN'][list(cols)].sort_values('transaction_id')
            .reset_index(drop=True))


def _main_rounds():
    cfg = dict(B.MAIN)
    prev, rounds, raws = None, {}, {}
    for rnd, tag in ((1, 'D1'), (2, 'D2')):
        prev, rules, fb = B.build_round(tag, cfg['H'], cfg['A'], cfg['B'],
                                        cfg['seed'], prev)
        rounds[rnd] = {g: prev[g].copy() for g in ('g1', 'g2', 'g3')}
        raws[rnd] = fb.copy()
    return cfg, rounds, raws


def run_pre() -> dict:
    cfg, rounds, raws = _main_rounds()
    tr = B.Trainer()
    d1 = B.dataset_parts('D1')[1]
    d2 = B.dataset_parts('D2')[1]
    d3 = tr.d3[1]
    fit, cal, val = tr.t.fit, tr.t.cal, tr.t.val

    add('partition sizes 14400/3600/6000/6000',
        len(fit) == 14400 and len(cal) == 3600 and len(val) == 6000 and len(d3) == 6000,
        dict(fit=len(fit), calibration=len(cal), validation=len(val), D3=len(d3)))
    add('D3 fraud count', int(d3.label.sum()) == 197, int(d3.label.sum()))
    labels_ok = all(set(pd.unique(x)) <= {0, 1} for x in
                    (fit.is_fraud_synthetic, cal.is_fraud_synthetic,
                     val.is_fraud_synthetic, d1.label, d2.label, d3.label))
    add('all labels binary 0/1', labels_ok)

    parts = dict(fit=_ids(fit), calibration=_ids(cal), validation=_ids(val),
                 D1=_ids(d1), D2=_ids(d2), D3=_ids(d3))
    overlaps = {f'{a}&{b}': len(parts[a] & parts[b])
                for i, a in enumerate(parts) for b in list(parts)[i + 1:]
                if parts[a] & parts[b]}
    add('partition isolation (transaction ids)', not overlaps, overlaps or 0)

    feedback_ids = set()
    for rnd in (1, 2):
        for g in ('g1', 'g2', 'g3'):
            feedback_ids |= _ids(rounds[rnd][g])
    add('no D3 id in feedback', not (feedback_ids & parts['D3']),
        len(feedback_ids & parts['D3']))
    add('no D3 id in any original split',
        not (parts['D3'] & (parts['fit'] | parts['calibration'] | parts['validation'])))
    add('feedback ids disjoint from fit/cal/val',
        not (feedback_ids & (parts['fit'] | parts['calibration'] | parts['validation'])),
        len(feedback_ids & (parts['fit'] | parts['calibration'] | parts['validation'])))

    counts = {m: len(B.task_specs(m)) for m in
              ('smoke', 'main-only', 'g1-only', 'full', 'ablation-only', 'export-only')}
    expected = dict({'smoke': 6, 'main-only': 30, 'g1-only': 30, 'full': 330,
                     'ablation-only': 60, 'export-only': 0})
    add('exact task inventory 6/30/30/330/60/0', counts == expected, counts)
    full = B.task_specs('full')
    g1_only = B.task_specs('g1-only')
    add('g1-only equals the 30 G1 tasks inside full',
        [t['task'] for t in g1_only] ==
        [t['task'] for t in full if t['group'] == 'g1'])
    abl = B.task_specs('ablation-only')
    add('full contains no ablation task', all(t['ablation'] is None for t in full))
    add('core group counts G1/G2/G3 = 30/270/30',
        Counter(t['group'] for t in full) == {'g1': 30, 'g2': 270, 'g3': 30},
        dict(Counter(t['group'] for t in full)))
    add('ablation group counts G1/G2 = 30/30',
        Counter(t['group'] for t in abl) == {'g1': 30, 'g2': 30},
        dict(Counter(t['group'] for t in abl)))
    add('task ids unique per mode',
        all(len({t['task'] for t in B.task_specs(m)}) == len(B.task_specs(m))
            for m in ('smoke', 'main-only', 'g1-only', 'full', 'ablation-only')))
    try:
        B.task_specs('not-a-mode')
        fallback = True
    except ValueError:
        fallback = False
    add('unknown mode raises instead of falling back to configs()', not fallback)

    for rnd in (1, 2):
        g1, g2, g3 = (rounds[rnd][g] for g in ('g1', 'g2', 'g3'))
        add(f'R{rnd} PASS rows identical after transaction_id sort/reset_index',
            _pass_frame(g1).equals(_pass_frame(g2)) and
            _pass_frame(g1).equals(_pass_frame(g3)), len(_pass_frame(g1)))
        add(f'R{rnd} HUMAN rows identical after transaction_id sort/reset_index',
            _human_frame(g1).equals(_human_frame(g2)) and
            _human_frame(g1).equals(_human_frame(g3)), len(_human_frame(g1)))
        add(f'R{rnd} PASS/HUMAN ids sorted and index reset',
            _pass_frame(g1).transaction_id.is_monotonic_increasing and
            _human_frame(g1).transaction_id.is_monotonic_increasing and
            list(_pass_frame(g1).index) == list(range(len(_pass_frame(g1)))) and
            list(_human_frame(g1).index) == list(range(len(_human_frame(g1)))))
        add(f'R{rnd} G3 grey labels equal ground truth',
            bool((g3[g3.route == 'REVIEW_AGENT'].training_label ==
                  g3[g3.route == 'REVIEW_AGENT']['gt']).all()))
        add(f'R{rnd} G3 grey label_correct all true',
            bool(g3[g3.route == 'REVIEW_AGENT'].label_correct.all()))
        add(f'R{rnd} human errors identical across G1/G2/G3',
            int(((g1.route == 'REVIEW_HUMAN') & ~g1.label_correct).sum()) ==
            int(((g2.route == 'REVIEW_HUMAN') & ~g2.label_correct).sum()) ==
            int(((g3.route == 'REVIEW_HUMAN') & ~g3.label_correct).sum()),
            int(((g1.route == 'REVIEW_HUMAN') & ~g1.label_correct).sum()))

    combined_r2 = pd.concat([_pass_frame(rounds[2]['g1']),
                             _human_frame(rounds[2]['g1'])],
                            ignore_index=True).sort_values('transaction_id').reset_index(drop=True)
    add('R2 PASS+HUMAN transaction count = 7639', len(combined_r2) == 7639, len(combined_r2))
    add('R2 PASS+HUMAN frame has unique sorted ids',
        combined_r2.transaction_id.is_unique and
        combined_r2.transaction_id.is_monotonic_increasing, len(combined_r2))

    for g in ('g1', 'g2', 'g3'):
        prev = rounds[1][g]
        now = rounds[2][g]
        d1_now = now[now.dataset == 'D1'].sort_values('transaction_id')
        add(f'R2 keeps every R1 id for {g}', _ids(prev) <= _ids(now),
            len(_ids(prev) & _ids(now)))
        add(f'R2 preserves R1 labels for {g}',
            d1_now.training_label.tolist() ==
            prev.sort_values('transaction_id').training_label.tolist())

    fb1 = raws[1]
    review = fb1[fb1.route != 'PASS']
    corr = review[review.human_correct]
    wrong = review[~review.human_correct]
    add('quality control: correct G1 selected iff u<0.70',
        bool((corr.sel_g1 == (corr.q_draw < B.Q_CORRECT)).all()), int(corr.sel_g1.sum()))
    add('quality control: wrong G1 selected iff u<0.10',
        bool((wrong.sel_g1 == (wrong.q_draw < B.Q_WRONG)).all()), int(wrong.sel_g1.sum()))
    add('quality control: G2 uses assisted correctness',
        bool((review.sel_g2 == np.where(review.assisted_correct,
                                        review.q_draw < B.Q_CORRECT,
                                        review.q_draw < B.Q_WRONG)).all()))
    grey_review = fb1[fb1.route == 'REVIEW_AGENT']
    add('quality control: G3 grey selection uses 70% availability',
        bool((grey_review.sel_g3 == (grey_review.q_draw < B.Q_CORRECT)).all()),
        len(grey_review))
    add('quality control realisation near 70%/10%',
        abs(corr.sel_g1.mean() - B.Q_CORRECT) < 0.05 and
        abs(wrong.sel_g1.mean() - B.Q_WRONG) < 0.05,
        dict(correct_rate=float(corr.sel_g1.mean()),
             wrong_rate=float(wrong.sel_g1.mean())))

    pred1 = B.dataset_parts('D1')[0]
    n_pass = int((pred1.route == 'PASS').sum())
    selected = len(B.pass_sample(pred1, 'D1', cfg['seed']))
    add('PASS availability near 70%', abs(selected / n_pass - B.P_PASS) < 0.05,
        dict(available=n_pass, selected=selected, rate=selected / n_pass))
    add('PASS sample independent of A/B',
        _pass_frame(rounds[1]['g1']).equals(
            _pass_frame(B.build_round('D1', cfg['H'], 0.50, 0.30, cfg['seed'])[0]['g1'])))
    add('deterministic hash u(stream, ...) in [0,1)',
        B.u('probe', 1, 'x') == B.u('probe', 1, 'x') and
        0 <= B.u('probe', 1, 'x') < 1)
    rebuild, _r, _fb = B.build_round('D1', cfg['H'], cfg['A'], cfg['B'], cfg['seed'])
    add('feedback replay deterministic',
        all(_ids(rebuild[g]) == _ids(rounds[1][g]) for g in ('g1', 'g2', 'g3')))

    unc = rounds[1]['g2'][rounds[1]['g2'].agent_status != 'OK']
    add('UNCERTAIN/FAILED keep human label', bool((unc.assisted == unc.human).all()),
        len(unc))
    add('fixed review budget = 715', B.BUDGET == 715, B.BUDGET)
    add('27 x 5 = 135 feedback configs', len(B.configs()) == 135, len(B.configs()))
    add('no GT/simulated field in model features',
        not ({'gt', 'training_label', 'assisted', 'human'} & set(tr.t.fit.columns)))
    add('main configuration is 80/70/10 seed 1001',
        cfg == dict(H=0.80, A=0.70, B=0.10, seed=1001), cfg)
    return dict(mode='pre', config=cfg)


def _required_files() -> tuple[str, ...]:
    return ('booster.txt', 'encoder.json', 'calibration.json', 'thresholds.json',
            'config.json', 'feedback_manifest.csv', 'predictions_D3.csv',
            'metrics.json', 'manifest.json', 'COMPLETE.json')


def _load_metrics() -> pd.DataFrame:
    frames = []
    for name in ('metrics_full.csv', 'metrics_ablation.csv'):
        p = RESULTS / name
        if p.exists():
            d = pd.read_csv(p)
            d['_file'] = name
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _check_prediction_frame(df: pd.DataFrame, d3_ids: set, name: str) -> list[str]:
    issues = []
    if 'transaction_id' not in df or 'p' not in df:
        return [f'{name}: missing transaction_id/p']
    ids = df.transaction_id.astype(str)
    if len(df) != 6000:
        issues.append(f'{name}: n={len(df)}')
    if set(ids) != d3_ids:
        issues.append(f'{name}: id set mismatch')
    p = pd.to_numeric(df.p, errors='coerce').to_numpy()
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        issues.append(f'{name}: invalid probabilities')
    return issues


def run_post() -> dict:
    expected = B.task_specs('full') + B.task_specs('ablation-only')
    present = [t for t in expected if (MODELS / t['task'] / 'COMPLETE.json').exists()]
    missing = [t for t in expected if t not in present]
    executed = bool(present)
    add('model inventory present', len(present) == len(expected) if executed else None,
        dict(present=len(present), expected=len(expected), missing=len(missing)))
    if not executed:
        for name in ('actual models and cache completeness', 'training manifests',
                     'saved metrics vs recomputed metrics', 'R1 D2 / R2 D3 predictions',
                     'cumulative training data', 'booster hashes and configs'):
            add(name, None, 'NOT_RUN: no COMPLETE.json models')
        return dict(mode='post', present=0, expected=len(expected))

    tr = B.Trainer()
    d3_ids = _ids(tr.d3[1])
    d2_ids = _ids(B.dataset_parts('D2')[1])
    mandatory = tr.t.mandatory(tr.d3[1], tr.d3[2])
    metrics = _load_metrics()
    by_task = ({str(r.task): r for _, r in metrics.iterrows()}
               if 'task' in metrics.columns else {})

    cache_issues, manifest_issues, metric_issues = [], [], []
    pred_issues, hash_issues, cumulative_issues = [], [], []
    for task in present:
        tid = task['task']
        d = MODELS / tid
        absent = [f for f in _required_files() if not (d / f).exists()]
        if absent:
            cache_issues.append(f'{tid}: missing {absent}')
            continue
        try:
            meta = json.loads((d / 'COMPLETE.json').read_text(encoding='utf-8'))
            cfgj = json.loads((d / 'config.json').read_text(encoding='utf-8'))
            manifest = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
            thresholds = json.loads((d / 'thresholds.json').read_text(encoding='utf-8'))
            metrics_json = json.loads((d / 'metrics.json').read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            cache_issues.append(f'{tid}: unreadable json ({exc})')
            continue
        if meta.get('booster_sha') != B.C.sha(d / 'booster.txt'):
            hash_issues.append(f'{tid}: booster sha mismatch')
        if cfgj.get('config') != task['cfg'] or cfgj.get('group') != task['group'] or \
                cfgj.get('round') != task['round']:
            hash_issues.append(f'{tid}: config/group/round mismatch')
        if meta.get('group') != task['group'] or meta.get('round') != task['round'] or \
                meta.get('seed') != task['cfg']['seed']:
            hash_issues.append(f'{tid}: COMPLETE group/round/seed mismatch')
        if float(thresholds['thresholds']['B']['t_low']) != float(meta.get('threshold')):
            hash_issues.append(f'{tid}: threshold mismatch')

        fb_manifest = pd.read_csv(d / 'feedback_manifest.csv')
        expected_added = int(manifest.get('added', -1))
        if len(fb_manifest) != expected_added:
            manifest_issues.append(f'{tid}: feedback manifest {len(fb_manifest)} != added {expected_added}')
        if int(meta.get('added', -1)) != expected_added:
            manifest_issues.append(f'{tid}: COMPLETE added != manifest added')
        if int(meta.get('n_train', -1)) != 14400 + expected_added:
            manifest_issues.append(f'{tid}: n_train != 14400 + added')

        n_fb = len(fb_manifest)
        if meta.get('feedback_hash') != B._feedback_key(fb_manifest):
            manifest_issues.append(f'{tid}: feedback hash mismatch vs feedback_manifest.csv')
        if expected_added != n_fb or int(metrics_json.get('added', -1)) != n_fb:
            cumulative_issues.append(f'{tid}: added {expected_added} != manifest {n_fb}')
        if int(meta.get('n_train', -1)) != 14400 + n_fb:
            cumulative_issues.append(f'{tid}: n_train != 14400 + manifest {n_fb}')

        pred3 = pd.read_csv(d / 'predictions_D3.csv')
        pred_issues.extend(_check_prediction_frame(pred3, d3_ids, f'{tid}/D3'))
        if task['round'] == 1:
            p2 = d / 'predictions_D2.csv'
            if not p2.exists():
                pred_issues.append(f'{tid}: missing predictions_D2.csv')
            else:
                pred_issues.extend(_check_prediction_frame(pd.read_csv(p2), d2_ids,
                                                           f'{tid}/D2'))
        row = by_task.get(tid)
        if row is None:
            metric_issues.append(f'{tid}: no metrics row')
        elif int(row.get('n_train', -1)) != int(manifest.get('n_train', -2)):
            metric_issues.append(f'{tid}: metrics n_train mismatch')
        else:
            pred = pred3.rename(columns={'p': 'p'})
            if 'gt' not in pred.columns:
                pred['gt'] = [int(tr.d3[3][t]) for t in pred.transaction_id.astype(str)]
            recomputed = B.metrics(pred, float(meta['threshold']), mandatory)
            for key in ('auc', 'ap', 'brier', 'recall', 'fpr', 'budget_coverage',
                        'budget_precision'):
                old, new = row.get(key), recomputed.get(key)
                if old is None or not np.isfinite(float(old)) or \
                        abs(float(old) - float(new)) > 1e-8:
                    metric_issues.append(
                        f'{tid}: {key} saved={old} recomputed={new:.6f}')
                    break

    add('actual models and cache completeness', not cache_issues,
        cache_issues[:10] or 'all required files present')
    add('training manifests', not manifest_issues, manifest_issues[:10] or 'consistent')
    add('saved metrics vs recomputed metrics', not metric_issues,
        metric_issues[:10] or 'consistent')
    add('R1 D2 / R2 D3 predictions', not pred_issues, pred_issues[:10] or 'consistent')
    add('cumulative training data', not cumulative_issues,
        cumulative_issues[:10] or 'matches replay')
    add('booster hashes and configs', not hash_issues,
        hash_issues[:10] or 'consistent')
    return dict(mode='post', present=len(present), expected=len(expected))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--pre', action='store_true')
    g.add_argument('--post', action='store_true')
    a = ap.parse_args(argv)
    try:
        meta = run_pre() if a.pre else run_post()
    except Exception as exc:  # validation must fail closed, never look like PASS
        add('validator completed without exception', False, f'{type(exc).__name__}: {exc}')
        meta = dict(mode='pre' if a.pre else 'post')
    passed = sum(1 for c in CHECKS if c['status'] == 'PASS')
    failed = sum(1 for c in CHECKS if c['status'] == 'FAIL')
    not_run = sum(1 for c in CHECKS if c['status'] == 'NOT_RUN')
    status = 'FAIL' if failed else ('NOT_RUN' if not_run else 'PASS')
    out = dict(status=status, passed=passed, failed=failed, not_run=not_run,
               total=len(CHECKS), checks=CHECKS, **meta)
    path = OUT / f"validation_{meta['mode']}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(mode=meta['mode'], status=status, passed=passed,
                          failed=failed, not_run=not_run, total=len(CHECKS),
                          fails=[c['check'] for c in CHECKS if c['status'] == 'FAIL'],
                          not_runs=[c['check'] for c in CHECKS
                                    if c['status'] == 'NOT_RUN']),
                     ensure_ascii=False, indent=1))
    print(f'wrote {path}')
    if failed:
        return 1
    if not_run:
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
