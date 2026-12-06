"""Bank-oriented continual learning V2 — feedback simulation, training, evaluation, export.

Fixed screening policy (frozen D), frozen V1 agent results, 27 (H,A,B) x 5 seeds, two rounds.
No API calls, no data regeneration, no overwriting of the previous M3/M5/M6 results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUN = ROOT / 'M5/official_results/official_1001'
DS = ROOT / 'M5/official_datasets'
sys.path.insert(0, str(ROOT / 'M5/d_final_feedback'))
import df_common as C  # noqa: E402
import learn as L  # noqa: E402

HS = (0.70, 0.80, 0.90)
AS = (0.50, 0.70, 0.90)
BS = (0.10, 0.20, 0.30)
SEEDS = (1001, 1002, 1003, 1004, 1005)
MAIN = dict(H=0.80, A=0.70, B=0.10, seed=1001)
P_PASS = 0.70
Q_CORRECT = 0.70
Q_WRONG = 0.10
BUDGET = 715
V1_T = 0.052322803335413934


def u(stream: str, *parts) -> float:
    key = '|'.join([stream, *map(str, parts)])
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) / 2 ** 64


def sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def dataset_parts(tag: str):
    name = {'D1': 'new_d1', 'D2': 'new_d2', 'D3': 'new_d3'}[tag]
    root = DS / name / 'm1'
    pred = pd.read_csv(RUN / f'{tag}_predictions.csv')
    lab = pd.read_csv(root / 'data/test/labels.csv')
    lab = lab.rename(columns={('is_fraud_synthetic' if 'is_fraud_synthetic' in lab.columns
                               else 'ground_truth'): 'gt'})
    prov = pd.read_csv(root / 'history/feature_provenance.csv')
    base = pd.read_csv(root / 'data/test/base_features.csv', low_memory=False).merge(
        prov[['transaction_id', 'context_available_at_utc', 'warning_available_at_utc']],
        on='transaction_id', validate='one_to_one').merge(lab[['transaction_id', 'gt']],
                                                          on='transaction_id')
    rules = C.rule_rows(root / 'data/test/base_features.csv', root / 'decision_config_used.json')
    pred = pred.merge(lab[['transaction_id', 'gt']], on='transaction_id')
    base = base.rename(columns={'gt': 'label'})
    return pred, base, rules, dict(zip(base.transaction_id, base.label))


if __name__ == '__main__':
    # feedback.py imports bcl_v2 by name; alias __main__ so the CLI does not load
    # a second partially-initialised copy of this module.
    sys.modules.setdefault('bcl_v2', sys.modules[__name__])

from feedback import (agent_labels, human_label, pass_sample, grey_feedback,
                       human_feedback, build_round)


MODELS = OUT / 'models'


def model_dir(task: str) -> Path:
    d = MODELS / task
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_complete(task: str, data_hash: str, feedback_hash=None):
    d = MODELS / task
    f = d / 'COMPLETE.json'
    if not f.exists():
        return None
    try:
        meta = json.loads(f.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    need = ('booster.txt', 'encoder.json', 'calibration.json', 'thresholds.json',
            'config.json', 'feedback_manifest.csv', 'predictions_D3.csv', 'metrics.json')
    if not all((d / f).exists() for f in need):
        return None
    same = (meta.get('feedback_hash') == feedback_hash) if feedback_hash else (
        meta.get('data_hash') == data_hash)
    if not same:
        return None
    if meta.get('booster_sha') != C.sha(d / 'booster.txt'):
        return None
    if meta.get('data_hash') != data_hash and not feedback_hash:
        return None
    return meta


def save_model(task: str, res: dict, cfg: dict, group: str, rnd: int, fb, metrics_row: dict):
    d = model_dir(task)
    res['model'].booster_.save_model(str(d / 'booster.txt'))
    C.dumpj(d / 'encoder.json', dict(columns=res['encoder'].columns, cats=res['encoder'].cats,
                                     maps=res['encoder'].maps))
    C.dumpj(d / 'calibration.json', dict(kind='platt_on_clipped_logit', clip=1e-6,
                                        coef=float(res['cal'].coef_[0, 0]),
                                        intercept=float(res['cal'].intercept_[0])))
    C.dumpj(d / 'thresholds.json', dict(thresholds={'B': {'t_low': res['t_low'], 't_high': 1.0}}))
    C.dumpj(d / 'config.json', dict(config=cfg, group=group, round=rnd, seed=cfg['seed'],
                                    hyperparams=C.readj(ROOT / 'M3_v2_DELIVERY/evidence/'
                                                        'validation_metrics.json')['initial_context']['params'],
                                    features=len(res['encoder'].columns)))
    fb[['transaction_id', 'dataset', 'route', 'gt', 'training_label', 'label_correct']].to_csv(
        d / 'feedback_manifest.csv', index=False)
    C.dumpj(d / 'manifest.json', dict(task=task, n_train=int(res['n_train']),
                                      base_rows=14400, added=res['n_train'] - 14400,
                                      data_hash=res['data_hash'],
                                      state='PARTIAL'))
    res['pred'].to_csv(d / 'predictions_D3.csv', index=False)
    if res.get('d2') is not None:
        res['d2'].to_csv(d / 'predictions_D2.csv', index=False)
    C.dumpj(d / 'metrics.json', metrics_row)
    meta = dict(task=task, data_hash=res['data_hash'], feature_version='d116',
                calibration=dict(coef=float(res['cal'].coef_[0, 0])),
                threshold=float(res['t_low']),
                feedback_hash=res.get('feedback_hash'), n_train=int(res['n_train']),
                added=res['n_train'] - 14400, group=group, round=rnd, seed=cfg['seed'],
                H=cfg['H'], A=cfg['A'], B=cfg['B'],
                booster_sha=C.sha(d / 'booster.txt'), state='COMPLETE')
    C.dumpj(d / 'COMPLETE.json', meta)
    return meta


class Trainer:
    def __init__(self):
        self.t = L.Trainer()
        self.d3 = dataset_parts('D3')

    def train(self, fb: pd.DataFrame, rules: dict, tag: str):
        tr = self.t
        frames = [tr.fit.copy()]
        for ds, grp in fb.groupby('dataset'):
            base = dataset_parts(ds)[1].set_index('transaction_id')
            sub = base.loc[grp.transaction_id.astype(str)].reset_index()
            sub['is_fraud_synthetic'] = grp.training_label.to_numpy()
            frames.append(sub)
        fit = pd.concat(frames, ignore_index=True)
        all_rules = dict(tr.rules_tr)          # original 14,400 training ids
        all_rules.update(rules)
        x, cats = C.d_design(fit, all_rules, tr.rule_ids, tr.inter_ids)
        enc = C.delivery().Encoder().fit(x.iloc[:len(tr.fit)], cats)
        import lightgbm as lgb
        model = lgb.LGBMClassifier(**tr.params, random_state=42, n_jobs=2, verbosity=-1,
                                   deterministic=True, force_col_wise=True)
        model.fit(enc.transform(x), fit.is_fraud_synthetic.to_numpy())
        xc, _ = C.d_design(tr.cal, tr.rules_tr, tr.rule_ids, tr.inter_ids)
        clf = tr._platt(model.predict_proba(enc.transform(xc))[:, 1],
                        tr.cal.is_fraud_synthetic.to_numpy())
        xv, _ = C.d_design(tr.val, tr.rules_va, tr.rule_ids, tr.inter_ids)
        pv = tr._apply(model.predict_proba(enc.transform(xv))[:, 1], clf)
        t_low = tr.threshold(pv, tr.mandatory(tr.val, tr.rules_va))
        pred, base, rules3, gt = self.d3
        x3, _ = C.d_design(base, rules3, tr.rule_ids, tr.inter_ids)
        p = tr._apply(model.predict_proba(enc.transform(x3))[:, 1], clf)
        self._d2 = None
        try:
            d2pred, d2base, d2rules, d2gt = dataset_parts('D2')
            x2, _ = C.d_design(d2base, d2rules, tr.rule_ids, tr.inter_ids)
            p2 = tr._apply(model.predict_proba(enc.transform(x2))[:, 1], clf)
            self._d2 = pd.DataFrame(dict(transaction_id=d2base.transaction_id.astype(str),
                                         gt=[int(d2gt[t]) for t in d2base.transaction_id], p=p2))
        except Exception:
            self._d2 = None
        return dict(model=model, encoder=enc, cal=clf, t_low=float(t_low), n_train=len(fit),
                    data_hash=sha256(dict(ids=list(fit.transaction_id.astype(str)),
                                          labels=list(fit.is_fraud_synthetic.astype(int))))), \
            pd.DataFrame(dict(transaction_id=base.transaction_id.astype(str),
                            gt=[int(gt[t]) for t in base.transaction_id], p=p))


def metrics(pred: pd.DataFrame, t_low: float, mandatory) -> dict:
    from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    y = pred['gt'].astype(int).to_numpy(); p = pred.p.astype(float).to_numpy()
    lab = (p >= t_low).astype(int)
    mnd = np.asarray(mandatory, dtype=bool)
    if len(mnd) != len(p):
        raise ValueError('mandatory mask length mismatch')
    nonpass = mnd | (p >= t_low)
    out = dict(auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
               brier=float(brier_score_loss(y, p)), accuracy=float((lab == y).mean()),
               recall=float(recall_score(y, lab, zero_division=0)),
               precision=float(precision_score(y, lab, zero_division=0)),
               f1=float(f1_score(y, lab, zero_division=0)),
               fpr=float(lab[y == 0].mean()), tp=int(((lab == 1) & (y == 1)).sum()),
               tn=int(((lab == 0) & (y == 0)).sum()), fp=int(((lab == 1) & (y == 0)).sum()),
               fn=int(((lab == 0) & (y == 1)).sum()),
               review_rate=float(nonpass.mean()), fraud_coverage=float(nonpass[y == 1].mean()),
               normal_review=float(nonpass[y == 0].mean()), review_n=int(nonpass.sum()))
    order = np.lexsort((pred.transaction_id.to_numpy(), -p))
    keep = mnd.copy()
    eligible = order[~mnd[order]]
    remaining = max(0, BUDGET - int(mnd.sum()))
    keep[eligible[:remaining]] = True
    out.update(budget_n=int(keep.sum()), budget_fraud=int((keep & (y == 1)).sum()),
               budget_coverage=float((keep & (y == 1)).sum() / max(1, (y == 1).sum())),
               budget_precision=float((keep & (y == 1)).sum() / max(1, keep.sum())),
               budget_fraud_pass=int(((~keep) & (y == 1)).sum()),
               budget_target=int(BUDGET), budget_mandatory=int(mnd.sum()),
               budget_conflict=bool(int(mnd.sum()) > BUDGET))
    return out


ABLATIONS = ('no_pass', 'no_quality_control', 'matched_feedback_size')
ABLATION_LABELS = {
    'no_pass': 'No PASS feedback',
    'no_quality_control': 'No quality control (70% for correct and wrong review feedback)',
    'matched_feedback_size': 'Matched G1/G2 grey-zone feedback size (smaller count)',
}


def configs():
    return [dict(H=h, A=a, B=b, seed=s) for h in HS for a in AS for b in BS for s in SEEDS]


def task_id(cfg: dict, group: str, rnd: int, ablation: str | None = None) -> str:
    """Stable task id. G1/G3 depend on H only; G2 depends on H, A and B."""
    if group in ('g1', 'g3'):
        stem = f"{group}-R{rnd}-H{cfg['H']:.2f}-s{cfg['seed']}"
    else:
        stem = (f"{group}-R{rnd}-H{cfg['H']:.2f}-A{cfg['A']:.2f}"
                f"-B{cfg['B']:.2f}-s{cfg['seed']}")
    return f"abl-{ablation}-{stem}" if ablation else stem


def _spec(cfg: dict, group: str, rnd: int, ablation: str | None = None) -> dict:
    return dict(cfg=dict(cfg), group=group, round=rnd, ablation=ablation,
                task=task_id(cfg, group, rnd, ablation))


def task_specs(mode: str) -> list[dict]:
    """Exact task inventory for each mutually exclusive mode (no fallback)."""
    if mode == 'smoke':
        cfg = dict(**MAIN)
        return [_spec(cfg, g, r) for g in ('g1', 'g2', 'g3') for r in (1, 2)]
    if mode == 'main-only':
        out = []
        for seed in SEEDS:
            cfg = dict(H=MAIN['H'], A=MAIN['A'], B=MAIN['B'], seed=seed)
            for g in ('g1', 'g2', 'g3'):
                for r in (1, 2):
                    out.append(_spec(cfg, g, r))
        return out
    if mode == 'g1-only':
        # M3 traditional-bank continual learning: 3 H x 5 seeds x 2 rounds = 30.
        out = []
        for h in HS:
            for seed in SEEDS:
                cfg = dict(H=h, A=MAIN['A'], B=MAIN['B'], seed=seed)
                for r in (1, 2):
                    out.append(_spec(cfg, 'g1', r))
        return out
    if mode == 'full':
        out = []
        # G1 and G3 do not depend on A/B: exactly three H values x five seeds x two rounds.
        for h in HS:
            for seed in SEEDS:
                cfg = dict(H=h, A=MAIN['A'], B=MAIN['B'], seed=seed)
                for g in ('g1', 'g3'):
                    for r in (1, 2):
                        out.append(_spec(cfg, g, r))
        # G2 depends on the full 27 x 5 grid, two rounds.
        for h in HS:
            for a in AS:
                for b in BS:
                    for seed in SEEDS:
                        cfg = dict(H=h, A=a, B=b, seed=seed)
                        for r in (1, 2):
                            out.append(_spec(cfg, 'g2', r))
        return out
    if mode == 'ablation-only':
        out = []
        cfg_main = dict(H=MAIN['H'], A=MAIN['A'], B=MAIN['B'])
        for ab in ABLATIONS:
            for seed in SEEDS:
                cfg = dict(cfg_main, seed=seed)
                for g in ('g1', 'g2'):
                    for r in (1, 2):
                        out.append(_spec(cfg, g, r, ab))
        return out
    if mode == 'export-only':
        return []
    raise ValueError(f'unknown task mode: {mode!r}')


def _apply_ablation(out: dict, fb: pd.DataFrame, ablation: str, seed: int):
    """Adjust one round's G1/G2 selections; the frozen feedback.py stays untouched."""
    if ablation == 'no_pass':
        for g in ('g1', 'g2'):
            out[g] = out[g][out[g].route != 'PASS'].reset_index(drop=True)
        return out
    if ablation == 'no_quality_control':
        for g in ('g1', 'g2'):
            keep = fb.route == 'PASS'
            review = (fb.route != 'PASS') & (fb.q_draw.fillna(1.0).astype(float) < Q_CORRECT)
            sel = fb[keep | review].copy()
            if g == 'g1':
                sel['training_label'] = sel.human.astype(int)
            else:
                sel['training_label'] = np.where(sel.route == 'REVIEW_AGENT',
                                                 sel.assisted, sel.human).astype(int)
            sel['label_correct'] = sel.training_label == sel['gt']
            out[g] = sel.reset_index(drop=True)
        return out
    if ablation == 'matched_feedback_size':
        a, b = out['g1'], out['g2']
        ga = a[a.route == 'REVIEW_AGENT']
        gb = b[b.route == 'REVIEW_AGENT']
        n = min(len(ga), len(gb))

        def take(df, tag):
            if len(df) <= n:
                return df
            order = sorted(df.transaction_id.astype(str),
                           key=lambda t: u('match_grey', seed, tag, t))
            keep_ids = set(order[:n])
            return df[df.transaction_id.astype(str).isin(keep_ids)]

        if len(ga) > n:
            out['g1'] = pd.concat([a[a.route != 'REVIEW_AGENT'], take(ga, 'g1')],
                                  ignore_index=True)
        if len(gb) > n:
            out['g2'] = pd.concat([b[b.route != 'REVIEW_AGENT'], take(gb, 'g2')],
                                  ignore_index=True)
        return out
    raise ValueError(f'unknown ablation: {ablation!r}')


def build_task_feedback(cfg: dict, group: str, rnd: int, ablation: str | None = None):
    """Replay rounds 1..rnd and return the cumulative group frame and rule map."""
    prev, rules_all = None, {}
    for r in range(1, rnd + 1):
        tag = 'D1' if r == 1 else 'D2'
        if ablation is None:
            prev, rules, _fb = build_round(tag, cfg['H'], cfg['A'], cfg['B'],
                                           cfg['seed'], prev)
        else:
            cur, rules, fb = build_round(tag, cfg['H'], cfg['A'], cfg['B'],
                                         cfg['seed'], None)
            cur = _apply_ablation(cur, fb, ablation, cfg['seed'])
            if prev is not None:
                for g in cur:
                    cur[g] = pd.concat([prev[g], cur[g]], ignore_index=True)
            prev = cur
        rules_all.update(rules)
    return prev, rules_all


def _feedback_key(fb: pd.DataFrame) -> str:
    ordered = fb.sort_values('transaction_id')
    return sha256(dict(ids=ordered.transaction_id.astype(str).tolist(),
                       labels=[int(x) for x in ordered.training_label]))


def run_one(task: dict, tr: Trainer, cache: dict, log: list):
    cfg, group, rnd = task['cfg'], task['group'], task['round']
    ablation = task['ablation']
    prev, rules = build_task_feedback(cfg, group, rnd, ablation)
    fb = prev[group]
    key = _feedback_key(fb)
    tid = task['task']
    done = load_complete(tid, key, key)
    if done is not None:
        log.append(dict(task=tid, reused=True, source='disk', ablation=ablation))
        return dict(meta=done, fb=fb, reused=True, source='disk', task=tid)
    if key in cache:
        cached = cache[key]
        res = dict(cached)
        res.update(task=tid, fb=fb, fb_used=fb.copy(), key=key, feedback_hash=key,
                   reused=True, source='memory')
        log.append(dict(task=tid, reused=True, source='memory', ablation=ablation))
        return res
    res, pred = tr.train(fb, rules, 'D3')
    res['fb_used'] = fb.copy()
    res.update(fb=fb, pred=pred, key=key, task=tid, feedback_hash=key,
               d2=getattr(tr, '_d2', None), reused=False, source='trained')
    cache[key] = res
    log.append(dict(task=tid, reused=False, source='trained', ablation=ablation))
    return res


def export():
    """Delegate to the implemented delivery/export module.

    The M3 complete package is built by export_m3_v2.py; --export-only builds the
    personal research package and does not duplicate the heavy M3 base-data copy.
    """
    from export_results import export_all
    return export_all(copy_heavy=False)


def _feedback_stat_row(task: dict, sel: pd.DataFrame) -> dict:
    cfg = task['cfg']
    return dict(config=f"{cfg['H']:.2f}/{cfg['A']:.2f}/{cfg['B']:.2f}",
                H=cfg['H'], A=cfg['A'], B=cfg['B'], seed=cfg['seed'],
                group=task['group'].upper(), round=task['round'],
                ablation=task['ablation'], task=task['task'],
                cumulative_n=int(len(sel)),
                d1_rows=int(len(sel[sel.dataset == 'D1'])),
                d2_rows=int(len(sel[sel.dataset == 'D2'])),
                correct=int(sel.label_correct.sum()),
                wrong=int((~sel.label_correct).sum()),
                pass_rows=int((sel.route == 'PASS').sum()),
                human_rows=int((sel.route == 'REVIEW_HUMAN').sum()),
                grey_rows=int((sel.route == 'REVIEW_AGENT').sum()),
                human_wrong=int(((sel.route == 'REVIEW_HUMAN') & ~sel.label_correct).sum()),
                grey_wrong=int(((sel.route == 'REVIEW_AGENT') & ~sel.label_correct).sum()),
                pass_wrong=int(((sel.route == 'PASS') & ~sel.label_correct).sum()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--smoke', action='store_true')
    modes.add_argument('--main-only', action='store_true')
    modes.add_argument('--g1-only', action='store_true')
    modes.add_argument('--full', action='store_true')
    modes.add_argument('--ablation-only', action='store_true')
    modes.add_argument('--export-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true',
                    help='list the exact task inventory without training')
    ap.add_argument('--resume', action='store_true', default=True)
    a = ap.parse_args(argv)
    mode = next(m for m in ('smoke', 'main-only', 'g1-only', 'full',
                            'ablation-only', 'export-only')
                if getattr(a, m.replace('-', '_')))
    tasks = task_specs(mode)
    if a.dry_run:
        print(json.dumps(dict(mode=mode, dry_run=True, count=len(tasks),
                              tasks=tasks), ensure_ascii=False, indent=2))
        return 0
    (OUT / 'results').mkdir(parents=True, exist_ok=True)
    if mode == 'export-only':
        return export()
    tr = Trainer()
    cache, log, rows, stats = {}, [], [], []
    for task in tasks:
        res = run_one(task, tr, cache, log)
        stats.append(_feedback_stat_row(task, res['fb']))
        cfg, group, rnd = task['cfg'], task['group'], task['round']
        config = f"{cfg['H']:.2f}/{cfg['A']:.2f}/{cfg['B']:.2f}"
        if res.get('source') == 'disk':
            meta = res['meta']
            saved = C.readj(MODELS / task['task'] / 'metrics.json')
            saved.update(task=task['task'], ablation=task['ablation'],
                         reused=True, source='disk')
            rows.append(saved)
            continue
        m = metrics(res['pred'], res['t_low'], tr.t.mandatory(tr.d3[1], tr.d3[2]))
        row = dict(config=config, H=cfg['H'], A=cfg['A'], B=cfg['B'],
                   seed=cfg['seed'], group=group.upper(), round=rnd,
                   ablation=task['ablation'], task=task['task'],
                   n_train=res['n_train'], t_low=res['t_low'],
                   added=res['n_train'] - 14400, reused=bool(res.get('reused')),
                   source=res.get('source'), **m)
        save_model(task['task'], res, cfg, group, rnd, res['fb_used'], row)
        rows.append(row)
    mdf = pd.DataFrame(rows)
    suffix = {'smoke': 'smoke', 'main-only': 'main', 'g1-only': 'g1',
              'full': 'full', 'ablation-only': 'ablation'}[mode]
    res_dir = OUT / 'results'
    pd.DataFrame(stats).to_csv(res_dir / f'feedback_stats_{suffix}.csv', index=False)
    mdf.to_csv(res_dir / f'metrics_{suffix}.csv', index=False)
    (res_dir / f'tasks_{suffix}.json').write_text(json.dumps(
        dict(mode=mode, tasks=len(log),
             trained=sum(1 for x in log if not x['reused']),
             reused=sum(1 for x in log if x['reused']), log=log, specs=tasks),
        ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(mode=suffix, configs=len({(t['cfg']['H'], t['cfg']['A'],
                                                   t['cfg']['B']) for t in tasks}),
                          tasks=len(log),
                          trained=sum(1 for x in log if not x['reused']),
                          reused=sum(1 for x in log if x['reused']),
                          rows=len(mdf)), ensure_ascii=False))
    cols = ['config', 'group', 'round', 'n_train', 'auc', 'ap', 'recall', 'fpr',
            'budget_coverage']
    if len(mdf) and all(c in mdf.columns for c in cols):
        print(mdf[cols].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
