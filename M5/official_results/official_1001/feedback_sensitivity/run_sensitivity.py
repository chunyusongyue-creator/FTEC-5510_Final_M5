"""Post-hoc sensitivity of G2 (AI-assisted labels) to the simulated human behaviour.

Trains G2-R1 and G2-R2 for five (H, A, B) scenarios with a *shared* random mechanism and evaluates
all of them on the same new_d3. S0 is the formal 70/70/30 setting; its formal result is already on
disk, so the mechanism-baseline S0' is reported separately and never replaces it.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOTP = HERE.parents[3]
sys.path.insert(0, str(ROOTP / 'M5' / 'd_final_feedback'))
import df_common as C  # noqa: E402
import learn as L  # noqa: E402
import official as O  # noqa: E402

RUN = C.OFFICIAL_RESULTS / 'official_1001'
STORE = RUN / 'human_59c2b017ad_outcome_stratified-os2'
OUT = RUN / 'feedback_sensitivity'
SCEN = {'S0': (0.70, 0.70, 0.30), 'S0_prime': (0.70, 0.70, 0.30),
        'S1': (0.70, 0.70, 0.20), 'S2': (0.70, 0.70, 0.10),
        'S3': (0.70, 0.80, 0.30), 'S4': (0.70, 0.80, 0.20)}


def u(key: str) -> float:
    h = hashlib.sha256(key.encode()).hexdigest()[:8]
    return int(h, 16) / 0xFFFFFFFF


def labels_for(tids, gt: dict, ai: dict, h: float, a: float, b: float, tag: str) -> dict:
    out = {}
    for tid in tids:
        g = gt[tid]
        truth = 'FRAUD' if g == 1 else 'NORMAL'
        human_ok = u(f'{tag}|h|{tid}') < h
        human = truth if human_ok else ('NORMAL' if truth == 'FRAUD' else 'FRAUD')
        v = ai.get(tid, 'UNCERTAIN')
        if v in ('UNCERTAIN', 'TECHNICAL_FAILURE', 'NOT_RUN'):
            out[tid] = human
            continue
        if human == truth and v != truth:
            out[tid] = v if u(f'{tag}|m|{tid}') < b else human
        elif human != truth and v == truth:
            out[tid] = v if u(f'{tag}|a|{tid}') < a else human
        else:
            out[tid] = human
    return out


def load_feedback(tag: str, dname: str):
    lab = pd.read_csv(C.PROJECT / 'M5' / 'official_datasets' / dname / 'm1' /
                      'data' / 'test' / 'labels.csv')
    lab = lab.rename(columns={('is_fraud_synthetic' if 'is_fraud_synthetic' in lab.columns
                               else 'ground_truth'): 'ground_truth'})
    gt = dict(zip(lab.transaction_id.astype(str), lab.ground_truth.astype(int)))
    sim = pd.read_csv(STORE / f'{tag}_human_simulation.csv', index_col=0)
    ai = {str(t): ('TECHNICAL_FAILURE' if str(r.v1_verdict) == 'TECHNICAL_FAILURE'
                   else str(r.v1_verdict)) for t, r in sim.iterrows()}
    fid = json.loads((STORE / f'{tag}_feedback_ids.json').read_text(encoding='utf-8'))
    ids = [str(x) for x in (fid[list(fid)[0]] if isinstance(fid, dict) else fid)]
    base = O._frame_with_prov(dname).set_index('transaction_id')
    rules = {t: r for t, r in O._rules(dname).items() if t in set(ids)}
    return ids, gt, ai, base, rules


def train_eval(tr, extra, rules, name='new_d3'):
    import lightgbm as lgb
    fit = pd.concat([tr.fit, extra], ignore_index=True)
    allrules = dict(tr.rules_tr); allrules.update(rules)
    x, cats = C.d_design(fit, allrules, tr.rule_ids, tr.inter_ids)
    enc = C.delivery().Encoder().fit(x.iloc[:len(tr.fit)], cats)
    m = lgb.LGBMClassifier(**tr.params, random_state=42, n_jobs=2, verbosity=-1,
                           deterministic=True, force_col_wise=True)
    m.fit(enc.transform(x), fit.is_fraud_synthetic.to_numpy())
    xc, _ = C.d_design(tr.cal, tr.rules_tr, tr.rule_ids, tr.inter_ids)
    clf = tr._platt(m.predict_proba(enc.transform(xc))[:, 1],
                    tr.cal.is_fraud_synthetic.to_numpy())
    xv, _ = C.d_design(tr.val, tr.rules_va, tr.rule_ids, tr.inter_ids)
    pv = tr._apply(m.predict_proba(enc.transform(xv))[:, 1], clf)
    t = tr.threshold(pv, tr.mandatory(tr.val, tr.rules_va))
    base, xd, _, gt = O._official_frame(tr, name)
    p = tr._apply(m.predict_proba(enc.transform(xd))[:, 1], clf)
    return m, enc, clf, t, p, gt


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'models').mkdir(exist_ok=True)
    pred_dir = OUT / 'predictions'; pred_dir.mkdir(exist_ok=True)
    tr = L.Trainer()
    d1_ids, d1_gt, d1_ai, d1_base, d1_rules = load_feedback('D1', 'new_d1')
    d2_ids, d2_gt, d2_ai, d2_base, d2_rules = load_feedback('D2', 'new_d2')
    gt3 = pd.read_csv(O._dataset('new_d3') / 'data/test/labels.csv').set_index(
        'transaction_id').is_fraud_synthetic
    mand3 = O.Trainer_mandatory(tr, 'new_d3')
    rows, lab_rows = [], []
    for scen, (h, a, b) in SCEN.items():
        tag = f'{scen}_{h:.2f}_{a:.2f}_{b:.2f}'
        l1 = labels_for(d1_ids, d1_gt, d1_ai, h, a, b, tag + '|R1')
        l2 = labels_for(d2_ids, d2_gt, d2_ai, h, a, b, tag + '|R2')
        for rnd, ids_map in ((1, [('D1', d1_base, d1_rules, l1)]),
                             (2, [('D1', d1_base, d1_rules, l1), ('D2', d2_base, d2_rules, l2)])):
            frames, rules = [], {}
            for dname, base_d, rules_d, labs in ids_map:
                ids = list(labs)
                sub = base_d.loc[ids].reset_index()
                sub['is_fraud_synthetic'] = [1 if labs[t] == 'FRAUD' else 0 for t in ids]
                frames.append(sub)
                rules.update({t: rules_d[t] for t in ids})
                for t in ids:
                    lab_rows.append(dict(scenario=scen, round=rnd, dataset=dname,
                                         transaction_id=t, feedback_label=labs[t],
                                         ground_truth=d1_gt.get(t, d2_gt.get(t))))
            extra = pd.concat(frames, ignore_index=True)
            model, enc, clf, thr, p, gtv = train_eval(tr, extra, rules)
            mname = f'G2-{scen}-R{rnd}-70'
            folder = OUT / 'models' / mname; folder.mkdir(exist_ok=True)
            model.booster_.save_model(str(folder / 'booster.txt'))
            C.dumpj(folder / 'calibration.json', dict(coef=float(clf.coef_[0, 0]),
                                                      intercept=float(clf.intercept_[0])))
            C.dumpj(folder / 'thresholds.json', dict(thresholds={'B': {'t_low': thr,
                                                                      't_high': 1.0}}))
            C.dumpj(folder / 'training_config.json', dict(
                scenario=scen, H=h, A=a, B=b, round=rnd, n_feedback=len(extra),
                base_rows=len(tr.fit), total_rows=len(tr.fit) + len(extra),
                seed=1001, note='post-hoc sensitivity; shared random mechanism'))
            pd.DataFrame({'transaction_id': gtv.index, 'p_b': p}).to_csv(
                pred_dir / f'{mname}_D3.csv', index=False)
            mm = L.ml_eval(p, thr, gt3.to_numpy())
            rr = L.route_eval(p, thr, gt3.to_numpy(), mand3)
            rows.append(dict(Scenario=scen, H=h, A=a, B=b, Round=rnd,
                             Model=mname, Feedback_Count=len(extra),
                             Total_Train=len(tr.fit) + len(extra), **mm, **rr))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'sensitivity_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(lab_rows).to_csv(OUT / 'sensitivity_feedback_labels.csv', index=False,
                                  encoding='utf-8-sig')
    # does the shared mechanism reproduce the formal S0 labels?
    formal = pd.read_csv(STORE / 'D1_human_simulation.csv', index_col=0)
    s0 = pd.read_csv(OUT / 'sensitivity_feedback_labels.csv')
    s0 = s0[(s0.scenario == 'S0') & (s0['round'] == 1)].set_index('transaction_id')
    same = float((s0.feedback_label == formal.loc[s0.index, 'assisted_human_label']).mean())
    C.dumpj(OUT / 's0_reproduction.json', dict(
        agreement_with_formal_s0=round(same, 4),
        reproduced=same == 1.0,
        note='If <1, the formal 70/70/30 result stays authoritative and S0_prime is the shared-'
             'mechanism baseline; both are reported.'))
    print(df[['Scenario', 'Round', 'Model', 'Feedback_Count', 'auc', 'ap', 'recall', 'fpr', 'f1']]
          .to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(json.dumps({'s0_agreement': round(same, 4),
                      'files': sorted(p.name for p in OUT.iterdir())}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
