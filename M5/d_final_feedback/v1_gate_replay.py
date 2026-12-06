"""Replay the V1 reliability gate on saved investigation records (no API, no labels).

    python -B M5/d_final_feedback/v1_gate_replay.py --run-id official_1001 --subset D1_opt2

Writes to M5/official_results/<run>/v1_gate/<subset>/ (independent of any experiment directory).
D1 is reported as a development diagnosis, never as an independent test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402
import v1_gate  # noqa: E402

SUBSETS = {
    'D1_opt2': dict(dir='D1_opt2_v1_score_results', dataset='new_d1',
                    pred='interim_100_opt2/predictions.csv',
                    label='development diagnosis (D1, same data used for the prompt audit)'),
    'D1_legacy': dict(dir='D1_v1_score_results', dataset='new_d1',
                      pred='interim_100_opt2/predictions.csv',
                      label='development diagnosis (D1 legacy V1)'),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', default='official_1001')
    ap.add_argument('--subset', choices=sorted(SUBSETS), default='D1_opt2')
    a = ap.parse_args(argv)
    run = C.OFFICIAL_RESULTS / a.run_id
    spec = SUBSETS[a.subset]
    ctx = {}
    for line in (run / 'D1_score_context.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        ctx[r['transaction_id']] = r
    pred = {}
    pf = run / spec['pred']
    if pf.exists():
        import csv
        with pf.open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if 'truth' in row and row.get('agent') not in (None, '', 'v1'):
                    continue
                key = 'truth' if 'truth' in row else 'is_fraud_synthetic'
                pred[row['transaction_id']] = int(float(row[key]))
    rows = []
    src = run / spec['dir']
    for f in sorted(src.glob('*.json')):
        rec = json.loads(f.read_text(encoding='utf-8'))
        tid = rec['transaction_id']
        if pred and tid not in pred:
            continue          # only replay transactions that belong to this labelled dev slice
        obs = [dict(tool=t['tool'], data=t['payload']) for t in (rec.get('tool_trace') or [])]
        c = ctx.get(tid, {})
        g = v1_gate.evaluate(rec.get('raw_label') or rec.get('reference_label'), obs,
                             dict(amount=(c.get('transaction') or {}).get('amount'), timestamp=(c.get('transaction') or {}).get('timestamp')),
                             c.get('p_b'))
        new = 'UNCERTAIN' if g['decision'] == 'DOWNGRADE' else rec['reference_label']
        rows.append(dict(transaction_id=tid, raw_verdict=rec.get('raw_label'),
                         reference_label=rec.get('reference_label'), gated_label=new,
                         decision=g['decision'], reason=g['reason'], flag_count=g['flag_count'],
                         flags='|'.join(g['flags']), concentration_share=g['concentration']['share'],
                         p_b=c.get('p_b'), total_score=c.get('total_score'),
                         technical_error=bool(rec.get('error')), ground_truth=pred.get(tid)))
    dest = run / 'v1_gate' / a.subset
    dest.mkdir(parents=True, exist_ok=True)
    import csv
    with (dest / 'gate_replay.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def metrics(key):
        tp = sum(1 for r in rows if r[key] == 'FRAUD' and r['ground_truth'] == 1)
        fp = sum(1 for r in rows if r[key] == 'FRAUD' and r['ground_truth'] == 0)
        tn = sum(1 for r in rows if r[key] == 'NORMAL' and r['ground_truth'] == 0)
        fn = sum(1 for r in rows if r[key] == 'NORMAL' and r['ground_truth'] == 1)
        decided = tp + tn + fp + fn
        un = sum(1 for r in rows if r[key] == 'UNCERTAIN')
        pos = sum(1 for r in rows if r['ground_truth'] == 1)
        neg = len(rows) - pos
        return dict(n=len(rows), tp=tp, fp=fp, tn=tn, fn=fn, uncertain=un,
                    accuracy=round((tp + tn) / len(rows), 4),
                    defined_accuracy=round((tp + tn) / decided, 4) if decided else 'NA',
                    recall=round(tp / pos, 4) if pos else 'NA', fpr=round(fp / neg, 4) if neg else 'NA',
                    precision=round(tp / (tp + fp), 4) if tp + fp else 'NA',
                    f1=round(2 * tp / (2 * tp + fp + fn), 4) if tp else 'NA',
                    coverage=round(decided / len(rows), 4))

    before, after = metrics('reference_label'), metrics('gated_label')
    downgrades = [r for r in rows if r['decision'] == 'DOWNGRADE']
    good = [r for r in downgrades if r['reference_label'] == ('FRAUD' if r['ground_truth'] == 1 else 'NORMAL')]
    wrong = [r for r in downgrades if r['reference_label'] != ('FRAUD' if r['ground_truth'] == 1 else 'NORMAL')]
    # simulated human review with the frozen conditional-probability model
    import learn as L
    import pandas as pd
    g = pd.Series({r['transaction_id']: r['ground_truth'] for r in rows})
    base_v = pd.Series({r['transaction_id']: r['reference_label'] for r in rows})
    gate_v = pd.Series({r['transaction_id']: r['gated_label'] for r in rows})
    sims = {}
    for name, v in (('baseline', base_v), ('gated', gate_v)):
        sim, stats = L.simulate(g, v, C.SEED)
        truth = g.map({1: 'FRAUD', 0: 'NORMAL'})
        sims[name] = dict(
            human_accuracy=round(float((sim.initial_human_label == truth).mean()), 4),
            assisted_accuracy=round(float((sim.assisted_human_label == truth).mean()), 4),
            corrected=int(sim.ai_corrected_human.sum()), induced=int(sim.ai_induced_error.sum()),
            conditions={r['condition']: dict(available=r['available'], applied=r['applied'])
                        for _, r in stats.iterrows()})
    summary = dict(subset=a.subset, evidence=spec['label'], gate_version=v1_gate.VERSION,
                   before=before, after=after,
                   downgraded_total=len(downgrades),
                   downgraded_correct_suggestions=len(good),
                   downgraded_wrong_suggestions=len(wrong),
                   by_reason={}, simulated_human=sims,
                   caveat='D1 was used for the prompt audit; treat these numbers as development '
                          'diagnosis, not an independent test.')
    for r in downgrades:
        summary['by_reason'][r['reason']] = summary['by_reason'].get(r['reason'], 0) + 1
    C.dumpj(dest / 'gate_summary.json', summary)
    print(json.dumps(dict(before=before, after=after, downgraded=len(downgrades),
                          good=len(good), wrong=len(wrong)), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
