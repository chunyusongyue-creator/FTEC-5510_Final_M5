"""Feedback simulation for V2 (restored after the corrupted patch)."""
import numpy as np
import pandas as pd

import bcl_v2 as B


def agent_labels(tag):
    out = {}
    for f in (B.RUN / f'{tag}_opt2_v1_score_results').glob('*.json'):
        r = B.json.loads(f.read_text(encoding='utf-8'))
        tid = str(r['transaction_id'])
        if r.get('error'):
            out[tid] = ('FAILED', None)
        else:
            lab = str(r.get('reference_label', '')).upper()
            out[tid] = ('UNCERTAIN' if lab not in ('NORMAL', 'FRAUD') else 'OK',
                        {'NORMAL': 0, 'FRAUD': 1}.get(lab))
    return out


def human_label(gt, correct):
    return int(gt) if correct else 1 - int(gt)


def pass_sample(pred, tag, seed):
    ids = sorted(pred[pred.route == 'PASS'].transaction_id.astype(str))
    return [t for t in ids if B.u('pass', tag, t, seed) < B.P_PASS]


def _human_ids(cand, tag, seed, H):
    out = {}
    for cls in (0, 1):
        ids = sorted(cand[cand['gt'] == cls].transaction_id.astype(str))
        ids.sort(key=lambda t: B.u('human_rank', tag, t, seed, H))
        k = int(round(H * len(ids)))
        out[cls] = set(ids[:k])
    return out


def human_feedback(tag, H, seed):
    pred, base, rules, gt = B.dataset_parts(tag)
    cand = pred[pred.route == 'REVIEW_HUMAN'].copy()
    ok = _human_ids(cand, tag, seed, H)
    rows = []
    for t in cand.transaction_id.astype(str):
        g = int(gt[t]); hc = t in ok[g]; h = human_label(g, hc)
        q = B.u('quality_h', tag, t, seed)
        sel = q < (B.Q_CORRECT if hc else B.Q_WRONG)
        rows.append(dict(transaction_id=t, gt=g, route='REVIEW_HUMAN', human=h, human_correct=hc,
                         assisted=h, assisted_correct=hc, agent_status='NA', agent_value=None,
                         cluster='outcome_A' if hc else 'outcome_D',
                         q_draw=q, sel_g1=sel, sel_g2=sel, sel_g3=sel))
    return pd.DataFrame(rows), rules


def grey_feedback(tag, H, A, Bc, seed):
    pred, base, rules, gt = B.dataset_parts(tag)
    agent = agent_labels(tag)
    cand = pred[pred.route == 'REVIEW_AGENT'].copy()
    ok = _human_ids(cand, tag, seed, H)
    rows = []
    for t in cand.transaction_id.astype(str):
        g = int(gt[t]); hc = t in ok[g]; h = human_label(g, hc)
        st, av = agent.get(t, ('UNCERTAIN', None))
        assisted = h
        if st == 'OK' and av is not None:
            if hc and av != g and B.u('harm', tag, t, seed, Bc) < Bc:
                assisted = av
            elif (not hc) and av == g and B.u('benefit', tag, t, seed, A) < A:
                assisted = av
        rows.append(dict(transaction_id=t, gt=g, route='REVIEW_AGENT', human=h, human_correct=hc,
                         agent_status=st, agent_value=av, assisted=assisted,
                         assisted_correct=assisted == g,
                         cluster=np.where(hc and assisted == g, 'outcome_A',
                                 np.where((not hc) and assisted == g, 'outcome_B',
                                 np.where(hc and assisted != g, 'outcome_C', 'outcome_D')))))
    d = pd.DataFrame(rows)
    d['q_draw'] = [B.u('quality', tag, t, seed) for t in d.transaction_id]
    d['sel_g1'] = np.where(d.human_correct, d.q_draw < B.Q_CORRECT, d.q_draw < B.Q_WRONG)
    d['sel_g2'] = np.where(d.assisted_correct, d.q_draw < B.Q_CORRECT, d.q_draw < B.Q_WRONG)
    d['sel_g3'] = d.q_draw < B.Q_CORRECT
    return d, rules


def build_round(tag, H, A, Bc, seed, prev=None):
    pred, base, rules, gt = B.dataset_parts(tag)
    ps = pass_sample(pred, tag, seed)
    pax = pred[pred.route == 'PASS'].set_index('transaction_id')
    prow = [dict(transaction_id=t, gt=int(pax.loc[t, 'gt']), route='PASS',
                 human=int(pax.loc[t, 'gt']), human_correct=True,
                 assisted=int(pax.loc[t, 'gt']), assisted_correct=True, agent_status='NA',
                 agent_value=None, cluster='outcome_A', q_draw=None,
                 sel_g1=True, sel_g2=True, sel_g3=True) for t in ps]
    hf, hr = human_feedback(tag, H, seed)
    gf, gr = grey_feedback(tag, H, A, Bc, seed)
    rules.update(hr); rules.update(gr)
    fb = pd.concat([pd.DataFrame(prow), hf, gf], ignore_index=True)
    fb['dataset'] = tag
    fb['H'], fb['A'], fb['B'], fb['seed'] = H, A, Bc, seed
    out = {}
    for g in ('g1', 'g2'):
        sel = fb[fb[f'sel_{g}']].copy()
        if g == 'g1':
            sel['training_label'] = sel.human
        else:
            sel['training_label'] = np.where(sel.route == 'REVIEW_AGENT', sel.assisted, sel.human)
        sel['label_correct'] = sel.training_label == sel['gt']
        out[g] = sel
    g1 = out['g1']
    keep = g1[g1.route != 'REVIEW_AGENT']
    grey = fb[(fb.route == 'REVIEW_AGENT') & fb.sel_g3].copy()
    grey['training_label'] = grey['gt']
    grey['label_correct'] = True
    out['g3'] = pd.concat([keep, grey], ignore_index=True)
    if prev is not None:
        for g in out:
            out[g] = pd.concat([prev[g], out[g]], ignore_index=True)
    return out, rules, fb
