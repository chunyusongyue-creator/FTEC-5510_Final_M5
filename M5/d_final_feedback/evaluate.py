"""evaluate: offline V0-score vs V1-score metrics and paired comparison (no API)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402


def load(out: Path, version: str, round_no: int | None = None, token_opt: str = 'opt0') -> dict:
    d = {}
    tag = f'{version}_v1opt' if (version == 'v1' and token_opt == 'opt') else version
    sub = f'{tag}_score_results' if token_opt == 'opt0' else f'{tag}_{token_opt}_score_results'
    for p in sorted((out / sub).glob('*.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        d[r['transaction_id']] = r
    return d


def metrics(y: pd.Series, pred: pd.Series) -> dict:
    pos = y == 1
    neg = ~pos
    tp = int(((pred == 'FRAUD') & pos).sum())
    fp = int(((pred == 'FRAUD') & neg).sum())
    tn = int(((pred == 'NORMAL') & neg).sum())
    fn = int(((pred == 'NORMAL') & pos).sum())
    un = int((pred == 'UNCERTAIN').sum())
    n = len(y)
    div = lambda a, b: (a / b) if b else None
    return dict(n=n, tp=tp, fp=fp, tn=tn, fn=fn, uncertain=un,
                overall_accuracy=div(tp + tn, n),
                conditional_accuracy=div(tp + tn, tp + tn + fp + fn),
                coverage=div(tp + tn + fp + fn, n),
                fraud_recall=div(tp, int(pos.sum())),
                fpr=div(fp, int(neg.sum())),
                precision=div(tp, tp + fp), f1=div(2 * tp, 2 * tp + fp + fn),
                uncertain_rate=div(un, n))


def mcnemar(a: pd.Series, b: pd.Series, y: pd.Series) -> dict:
    ok = lambda s: s == y.map({1: 'FRAUD', 0: 'NORMAL'})
    a_ok, b_ok = ok(a), ok(b)
    improved = int((~a_ok & b_ok).sum())
    worsened = int((a_ok & ~b_ok).sum())
    n = improved + worsened
    p = min(1.0, 2 * sum(math.comb(n, k) * .5 ** n for k in range(min(improved, worsened) + 1))) if n else 1.0
    return dict(v0_wrong_v1_right=improved, v0_right_v1_wrong=worsened, discordant=n, exact_p=round(p, 4))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', default='d_final_1001')
    ap.add_argument('--round', type=int, default=None)
    ap.add_argument('--token-opt', choices=['opt0', 'opt1', 'opt2'], default='opt0')
    ap.add_argument('--v1-profile', choices=['legacy', 'opt'], default='legacy')
    a = ap.parse_args(argv)
    out = C.run_dir(a.run_id)
    st0 = C.readj(out / 'status.json')
    if st0.get('investigate') != 'done':
        raise SystemExit('investigation incomplete: evaluate requires all 597x2 tasks to be terminal')
    prof = 'opt' if a.v1_profile == 'opt' else a.token_opt
    res = {v: load(out, v, a.round, prof if v == 'v1' else a.token_opt) for v in ('v0', 'v1')}
    if not res['v0'] or not res['v1']:
        raise SystemExit('investigate not complete for both agents')
    pred_file = (out / f'D{a.round}_predictions.csv') if a.round else (C.ROUTES / 'D1_predictions.csv')
    gt = pd.read_csv(pred_file)[['transaction_id', 'is_fraud_synthetic' if 'is_fraud_synthetic' in pd.read_csv(pred_file, nrows=0).columns else 'ground_truth']]
    gt = gt.rename(columns={gt.columns[1]: 'y'})
    rows, paired = [], []
    frames = {}
    for v in ('v0', 'v1'):
        d = pd.DataFrame([dict(transaction_id=t, reference=res[v][t]['reference_label'],
                               raw=res[v].get(t, {}).get('raw_label'),
                               error=res[v][t].get('error'),
                               calls=res[v][t]['model_calls'], tools=res[v][t]['tool_calls'],
                               latency=res[v][t]['agent_latency_ms']) for t in res[v]])
        d = d.merge(gt, on='transaction_id', validate='one_to_one')
        frames[v] = d
        m = metrics(d.y, d.reference)
        m.update(version=v, calls=int(d.calls.sum()), tools=int(d.tools.sum()),
                 failure=int(d.error.notna().sum()),
                 latency_mean=round(float(d.latency.mean()), 1),
                 latency_p50=round(float(d.latency.quantile(.5)), 1),
                 latency_p95=round(float(d.latency.quantile(.95)), 1))
        rows.append(m)
    pd.DataFrame(rows).to_csv(out / 'agent_compare.csv', index=False)
    pair = frames['v0'][['transaction_id', 'y', 'reference']].rename(columns={'reference': 'v0'}).merge(
        frames['v1'][['transaction_id', 'reference']].rename(columns={'reference': 'v1'}), on='transaction_id')
    pair.to_csv(out / 'agent_paired_results.csv', index=False)
    mc = mcnemar(pair.v0, pair.v1, pair.y)
    C.dumpj(out / 'agent_mcnemar.json', mc)
    st = C.readj(out / 'status.json')
    st['evaluate'] = 'done'
    C.dumpj(out / 'status.json', st)
    print(json.dumps(dict(compare=rows, mcnemar=mc), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
