"""learn: simulated human review, nested stratified sampling, 12 feedback models, 14 D2 predictions.

All local computation. No LLM. The training recipe mirrors train_m3_scores.py exactly (same D
design, same LightGBM params, same encoder fit on Fit rows, same Platt calibration on the 3 600
calibration rows, same 715-candidate Validation budget for the threshold).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402

RATIO_TAGS = {0.3: '30', 0.5: '50', 0.7: '70', 1.0: '100'}


# ---------------------------------------------------------------- simulation
def simulate(gt: pd.Series, v1: pd.Series, seed: int | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Exact-count simulation: 80% correct per class, then conditional AI acceptance counts."""
    cfg = cfg or C.human_cfg()
    seed = cfg.get('seed', C.SEED) if seed is None else seed
    rng = random.Random(seed)
    n = len(gt)
    human = pd.Series('', index=gt.index, dtype=object)
    for cls in (1, 0):
        ids = list(gt[gt == cls].index)
        k = int(round(len(ids) * (cfg['p_correct_fraud'] if cls == 1 else cfg['p_correct_normal'])))
        rng.shuffle(ids)
        correct = set(ids[:k])
        for i in ids:
            human[i] = ('FRAUD' if cls == 1 else 'NORMAL') if i in correct else ('NORMAL' if cls == 1 else 'FRAUD')
    truth = gt.map({1: 'FRAUD', 0: 'NORMAL'})
    assisted = human.copy()
    stats = []
    for cond in ('ai_right_human_wrong', 'ai_wrong_human_right'):
        if cond == 'ai_right_human_wrong':
            ids = [i for i in gt.index if human[i] != truth[i] and v1[i] == truth[i]]
            frac = cfg['p_accept_ai_when_human_wrong']
        else:
            ids = [i for i in gt.index if human[i] == truth[i] and v1[i] != truth[i] and v1[i] in ('FRAUD', 'NORMAL')]
            frac = cfg['p_yield_when_human_right_ai_wrong']
        rng.shuffle(ids)
        k = int(round(len(ids) * frac))
        for i in ids[:k]:
            assisted[i] = v1[i]
        stats.append(dict(condition=cond, available=len(ids), target_ratio=frac,
                          applied=k, actual_ratio=(k / len(ids) if ids else None)))
    out = pd.DataFrame(dict(ground_truth=truth, v1_verdict=v1, initial_human_label=human,
                            assisted_human_label=assisted))
    out['human_ai_agreement'] = out.initial_human_label == out.v1_verdict
    out['ai_corrected_human'] = (out.initial_human_label != out.ground_truth) & (out.assisted_human_label == out.ground_truth)
    out['ai_induced_error'] = (out.initial_human_label == out.ground_truth) & (out.assisted_human_label != out.ground_truth)
    return out, pd.DataFrame(stats)


def stratum(ai: str, human: str) -> str:
    a = ai if ai in ('FRAUD', 'NORMAL') else ('FAILURE' if ai in ('FAILED', 'ERROR', 'TECHNICAL_FAILURE') else 'UNCERTAIN')
    return f'{a}+{human}'


# ---------------------------------------------------------------- nested sampling
def nested_samples(frame: pd.DataFrame, seed: int, ratios=C.RATIOS):
    """Stratified nested prefixes: each stratum is shuffled once; sizes grow with the ratio."""
    rng = random.Random(seed)
    order = {}
    for s, grp in frame.groupby('stratum'):
        ids = sorted(grp.index)
        rng.shuffle(ids)
        order[s] = ids
    n_total = len(frame)
    result = {}
    for r in ratios:
        target = int(math.floor(n_total * r)) if r < 1.0 else n_total
        quota = {s: int(math.floor(len(ids) * r)) for s, ids in order.items()}
        rem = target - sum(quota.values())
        frac = sorted(order, key=lambda s: (-(len(order[s]) * r - quota[s]), s))
        i = 0
        while rem > 0 and frac:
            s = frac[i % len(frac)]
            if quota[s] < len(order[s]):
                quota[s] += 1
                rem -= 1
            i += 1
            if i > 10000:
                break
        ids = [t for s in order for t in order[s][:quota[s]]]
        result[r] = sorted(ids)
    return result, order


OUTCOME_CELLS = ('NORMAL-A', 'NORMAL-B', 'NORMAL-C', 'NORMAL-D',
                 'FRAUD-A', 'FRAUD-B', 'FRAUD-C', 'FRAUD-D')
OUTCOME_TOTALS = {0.3: 176, 0.5: 294, 0.7: 411, 1.0: 588}


def outcome_cell(ground_truth: str, initial: str, assisted: str) -> str:
    """A keep-correct, B AI fixes, C AI misleads, D keep-wrong x NORMAL/FRAUD."""
    ic = initial == ground_truth
    ac = assisted == ground_truth
    tag = 'A' if (ic and ac) else 'B' if (ac and not ic) else 'C' if (ic and not ac) else 'D'
    return f'{ground_truth}-{tag}'


def outcome_stratified_samples(frame, seed: int, ratios=C.RATIOS, totals=None):
    """Nested sampling inside the eight outcome cells; exact totals, deterministic.

    frame needs columns ground_truth / initial_human_label / assisted_human_label.
    """
    totals = dict(OUTCOME_TOTALS if totals is None else totals)
    order = {}
    for cell, grp in frame.groupby('cell'):
        ids = sorted(grp.index)
        random.Random(f'{seed}:{cell}').shuffle(ids)
        order[cell] = ids
    n = {c: len(order.get(c, [])) for c in OUTCOME_CELLS}
    total_n = len(frame)
    quota = {}
    for r in sorted(ratios):
        target = int(totals.get(r, round(total_n * r)))
        base = {c: int(math.floor(n[c] * r + 1e-12)) for c in OUTCOME_CELLS}
        left = target - sum(base.values())
        frac = sorted(OUTCOME_CELLS, key=lambda c: (-(n[c] * r - base[c]), c))
        i = 0
        while left > 0 and frac:
            c = frac[i % len(frac)]
            if base[c] < n[c]:
                base[c] += 1
                left -= 1
            i += 1
        quota[r] = base
    # enforce nesting without changing the requested totals
    keys = sorted(ratios)
    for a, b in zip(keys, keys[1:]):
        for c in OUTCOME_CELLS:
            while quota[b][c] < quota[a][c]:
                donor = max((x for x in OUTCOME_CELLS if quota[b][x] > quota[b][x] * 0 + quota[a][x]
                             and quota[b][x] > 0),
                            key=lambda x: (quota[b][x] - quota[a][x], x), default=None)
                if donor is None:
                    break
                quota[b][donor] -= 1
                quota[b][c] += 1
    samples = {r: [t for c in OUTCOME_CELLS for t in order.get(c, [])[:quota[r][c]]] for r in keys}
    meta = dict(cells={c: n[c] for c in OUTCOME_CELLS}, totals={str(r): len(samples[r]) for r in keys},
                quota={str(r): dict(quota[r]) for r in keys})
    return samples, meta


def check_nested(samples: dict) -> None:
    rs = sorted(samples)
    for a, b in zip(rs, rs[1:]):
        assert set(samples[a]) <= set(samples[b]), f'{a} not subset of {b}'
    for r, ids in samples.items():
        assert len(ids) == len(set(ids))
    top = max(samples)
    assert len(samples[top]) == max(len(v) for v in samples.values())


# ---------------------------------------------------------------- training (train_m3_scores recipe)
class Trainer:
    """Fit on 14 400 rows (+feedback), calibrate on 3 600, threshold on Validation at 715 budget."""

    def __init__(self):
        import importlib.util
        old = C.M3_OLD
        self.params = C.readj(old / 'evidence/validation_metrics.json')['initial_context']['params']
        self.budget = int(C.readj(C.D_ROOT / 'thresholds.json')['validation_nonpass_budget'])
        m1 = C.M1
        prov = pd.read_csv(m1 / 'data/history/feature_provenance.csv')
        prov = prov[['transaction_id', 'context_available_at_utc', 'warning_available_at_utc']]

        def load(split):
            b = pd.read_csv(m1 / f'data/{split}/base_features.csv', low_memory=False)
            lab = pd.read_csv(m1 / f'data/{split}/labels.csv')[['transaction_id', 'is_fraud_synthetic']]
            return b.merge(lab, on='transaction_id').merge(prov, on='transaction_id')

        tr = load('train')
        sp = pd.read_csv(old / 'evidence/training_account_split.csv')
        sp.columns = ['account_id_hash', 'subset']
        tr = tr.merge(sp, on='account_id_hash', validate='many_to_one')
        self.fit = tr[tr.subset == 'fit'].reset_index(drop=True)
        self.cal = tr[tr.subset == 'calibration'].reset_index(drop=True)
        self.val = load('validation')
        self.rules_tr = C.rule_rows(m1 / 'data/train/base_features.csv', m1 / 'code/policy_v1.2/config.json')
        self.rules_va = C.rule_rows(m1 / 'data/validation/base_features.csv', m1 / 'code/policy_v1.2/config.json')
        # vocabulary from the frozen encoder, so training/feedback/final-test share one schema
        self.rule_ids, self.inter_ids = C.feature_vocabulary()
        self.d2 = C.base_frame('dataset2')
        self.rules_d2 = C.rule_rows(C.GZ / 'data/dataset2/m1/data/test/base_features.csv',
                                    C.GZ / 'data/dataset2/m1/decision_config_used.json')
        self.d2_gt = C.labels('dataset2').set_index('transaction_id').is_fraud_synthetic

    @staticmethod
    def mandatory(df, rules):
        miss = np.array([bool(rules[t]['missing_reasons']) for t in df.transaction_id])
        cold = df.history_txn_count.to_numpy() < 20
        return miss | cold

    def threshold(self, p, pre):
        eligible = np.sort(p[~pre])[::-1]
        k = self.budget - int(pre.sum())
        if not (0 <= k < len(eligible)):
            raise ValueError('invalid validation budget')
        return float(np.nextafter(eligible[k], np.inf))

    @staticmethod
    def _platt(raw, y):
        from sklearn.linear_model import LogisticRegression
        z = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
        clf = LogisticRegression(C=1e6).fit(z.reshape(-1, 1), y)
        return clf

    @staticmethod
    def _apply(raw, clf):
        z = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
        return 1 / (1 + np.exp(-(clf.coef_[0, 0] * z + clf.intercept_[0])))

    def train_predict(self, extra=None, extra_rules=None):
        import lightgbm as lgb
        rules = dict(self.rules_tr)
        if extra is not None and len(extra):
            rules.update(extra_rules or {})
            fit = pd.concat([self.fit, extra], ignore_index=True)
        else:
            fit = self.fit
        x, cats = C.d_design(fit, rules, self.rule_ids, self.inter_ids)
        enc = C.delivery().Encoder().fit(x.iloc[:len(self.fit)], cats)
        m = lgb.LGBMClassifier(**self.params, random_state=42, n_jobs=2, verbosity=-1,
                               deterministic=True, force_col_wise=True)
        m.fit(enc.transform(x), fit.is_fraud_synthetic.to_numpy())
        xc, _ = C.d_design(self.cal, self.rules_tr, self.rule_ids, self.inter_ids)
        clf = self._platt(m.predict_proba(enc.transform(xc))[:, 1], self.cal.is_fraud_synthetic.to_numpy())
        xv, _ = C.d_design(self.val, self.rules_va, self.rule_ids, self.inter_ids)
        pv = self._apply(m.predict_proba(enc.transform(xv))[:, 1], clf)
        t = self.threshold(pv, self.mandatory(self.val, self.rules_va))
        xd, _ = C.d_design(self.d2, self.rules_d2, self.rule_ids, self.inter_ids)
        p2 = self._apply(m.predict_proba(enc.transform(xd))[:, 1], clf)
        return dict(model=m, encoder=enc, cal=clf, t_low=t, p_d2=p2)


def route_eval(p, t_low, gt, mandatory):
    """D router: mandatory controls + inclusive [t_low, 1.0] gray zone, no 30-point gate."""
    ag = (p >= t_low) & ~mandatory
    nonpass = mandatory | ag
    return dict(n=len(p), pass_n=int((~nonpass).sum()), human=int(mandatory.sum()), agent=int(ag.sum()),
                nonpass=int(nonpass.sum()), fraud=int(gt.sum()),
                human_fraud=int(gt[mandatory].sum()), agent_fraud=int(gt[ag].sum()),
                nonpass_recall=float(nonpass[gt == 1].mean()), normal_nonpass=float(nonpass[gt == 0].mean()),
                agent_rate=float(ag.mean()), human_rate=float(mandatory.mean()))


def ml_eval(p, t_low, gt):
    from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    pred = (p >= t_low).astype(int)
    return dict(auc=float(roc_auc_score(gt, p)), ap=float(average_precision_score(gt, p)),
                brier=float(brier_score_loss(gt, p)),
                recall=float(recall_score(gt, pred, zero_division=0)),
                fpr=float((pred[gt == 0]).mean()), precision=float(precision_score(gt, pred, zero_division=0)),
                f1=float(f1_score(gt, pred, zero_division=0)),
                accuracy=float((pred == gt).mean()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', default='d_final_1001')
    a = ap.parse_args(argv)
    out = C.run_dir(a.run_id)
    st = C.readj(out / 'status.json')
    if st.get('investigate') != 'done':
        raise SystemExit('investigate not finished; refusing to learn from incomplete data')
    gt = pd.read_csv(C.ROUTES / 'D1_predictions.csv')[['transaction_id', 'ground_truth']].set_index('transaction_id')
    v1 = {}
    for p in sorted((out / 'v1_score_results').glob('*.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        v1[r['transaction_id']] = r['reference_label']
    ids = sorted(set(gt.index) & set(v1))
    frame = pd.DataFrame(dict(ground_truth=gt.loc[ids, 'ground_truth'],
                              v1_verdict=[v1[i] for i in ids]), index=ids)
    sim, stats = simulate(frame.ground_truth, frame.v1_verdict, C.SEED)
    sim.to_csv(out / 'human_simulation.csv')
    stats.to_csv(out / 'conditional_probability_stats.csv', index=False)
    frame = sim.join(frame[['v1_verdict']])
    frame['stratum'] = [stratum(v, h) for v, h in zip(frame.v1_verdict, frame.initial_human_label)]
    samples, order = nested_samples(frame, C.SEED)
    check_nested(samples)
    rows = []
    for r, ids_r in samples.items():
        for s in sorted(order):
            n_s = len([i for i in ids_r if frame.loc[i, 'stratum'] == s])
            rows.append(dict(ratio=RATIO_TAGS[r], stratum=s, stratum_total=len(order[s]),
                             sampled=n_s, actual_ratio=(n_s / len(order[s]) if order[s] else None)))
        pd.Series(ids_r).to_csv(out / f'feedback_ids_{RATIO_TAGS[r]}.csv', index=False, header=['transaction_id'])
    pd.DataFrame(rows).to_csv(out / 'feedback_sampling_summary.csv', index=False)
    tr = Trainer()
    d1_base = C.base_frame('dataset1').set_index('transaction_id')
    d1_rules = C.rule_context('dataset1')
    results, preds = [], {}
    # Original (frozen D) + G0
    from sklearn.metrics import roc_auc_score
    d2_orig = pd.read_csv(C.ROUTES / 'D2_predictions.csv')[['transaction_id', 'D_p']].set_index('transaction_id')['D_p']
    d2_orig = d2_orig.loc[tr.d2.transaction_id].to_numpy()
    g0 = tr.train_predict()
    base_rows = {'Original': (d2_orig, C.T_LOW), 'G0': (g0['p_d2'], g0['t_low'])}
    mandatory2 = Trainer.mandatory(tr.d2, tr.rules_d2)
    for tag, (p, t) in base_rows.items():
        results.append(dict(model=tag, ratio='0', fixed_T=False, **ml_eval(p, t, tr.d2_gt.to_numpy()),
                            **route_eval(p, t, tr.d2_gt.to_numpy(), mandatory2)))
        results.append(dict(model=tag, ratio='0', fixed_T=True, **ml_eval(p, C.T_LOW, tr.d2_gt.to_numpy()),
                            **route_eval(p, C.T_LOW, tr.d2_gt.to_numpy(), mandatory2)))
        preds[tag] = p
    for grp, col in (('G1', 'initial_human_label'), ('G2', 'assisted_human_label'), ('G3', 'ground_truth')):
        for r in C.RATIOS:
            ids_r = samples[r]
            sub = d1_base.loc[ids_r].reset_index()
            sub['is_fraud_synthetic'] = [1 if frame.loc[i, col] == 'FRAUD' else 0 for i in ids_r]
            ex_rules = {i: d1_rules[i] for i in ids_r}
            tag = f'{grp}-{RATIO_TAGS[r]}'
            res = tr.train_predict(sub, ex_rules)
            p, t = res['p_d2'], res['t_low']
            preds[tag] = p
            results.append(dict(model=tag, ratio=RATIO_TAGS[r], fixed_T=False,
                                **ml_eval(p, t, tr.d2_gt.to_numpy()),
                                **route_eval(p, t, tr.d2_gt.to_numpy(), mandatory2)))
            results.append(dict(model=tag, ratio=RATIO_TAGS[r], fixed_T=True,
                                **ml_eval(p, C.T_LOW, tr.d2_gt.to_numpy()),
                                **route_eval(p, C.T_LOW, tr.d2_gt.to_numpy(), mandatory2)))
            folder = out / 'models' / tag
            folder.mkdir(parents=True, exist_ok=True)
            res['model'].booster_.save_model(str(folder / 'booster.txt'))
            C.dumpj(folder / 'encoder.json', dict(columns=res['encoder'].columns, cats=res['encoder'].cats,
                                                  maps=res['encoder'].maps))
            C.dumpj(folder / 'calibration.json', dict(kind='platt_on_clipped_logit', clip=1e-6,
                                                      coef=float(res['cal'].coef_[0, 0]),
                                                      intercept=float(res['cal'].intercept_[0])))
            C.dumpj(folder / 'thresholds.json', dict(thresholds={'B': {'t_low': t, 't_high': C.T_HIGH}}))
            C.dumpj(folder / 'training_config.json', dict(params=tr.params, ratio=r, group=grp, seed=C.SEED,
                                                          feedback_ids=ids_r))
            pd.DataFrame({'transaction_id': tr.d2.transaction_id, 'p_b': p}).to_csv(
                out / 'predictions' / f'{tag}_D2.csv', index=False)
    pd.DataFrame(results).to_csv(out / 'model_metrics.csv', index=False)
    st['learn'] = 'done'
    C.dumpj(out / 'status.json', st)
    print(json.dumps(results[:4], ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
