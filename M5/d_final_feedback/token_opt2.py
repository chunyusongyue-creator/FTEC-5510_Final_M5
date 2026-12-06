"""Task-level opt0/opt1/opt2 token estimation from real traces (no API).

python -B M5/d_final_feedback/token_opt2.py --run-id official_1001 --limit 5
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402
import token_opt as T  # noqa: E402

OFF = C.OFFICIAL_RESULTS
LEVELS = ('opt0', 'opt1', 'opt2')


def _state(ctx: dict, tid: str, observations: list, level: str) -> dict:
    t = ctx['transaction']
    base = dict(transaction_id=tid, transaction=dict(amount=t['amount'], currency=t['currency'],
                                                     timestamp=t['timestamp'], p=ctx['p_b'],
                                                     total_score=ctx['total_score']),
                available_tools=[], observations=observations)
    if level == 'opt0':
        base['score_context'] = ctx
    else:
        base['score_context'] = T.dedupe_score_context(ctx)
    return base


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', default='official_1001')
    ap.add_argument('--limit', type=int, default=5)
    a = ap.parse_args(argv)
    run = OFF / a.run_id
    ctx = {}
    for line in (run / 'D1_score_context.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        ctx[r['transaction_id']] = r
    import m5_llm
    from m5_tools import TOOL_DESCRIPTIONS
    fixed0 = T.estimate_tokens(m5_llm.SYSTEM_PROMPT)
    v1_extra = T.estimate_tokens((C.GZ / 'prompts/v1.txt').read_text(encoding='utf-8'))
    tools = T.estimate_tokens(json.dumps(TOOL_DESCRIPTIONS))
    fin = T.estimate_tokens(m5_llm.FINALIZATION_PROMPT)

    traces = {}
    for f in sorted((run / 'D1_v1_score_results').glob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        if not r.get('error') and r.get('tool_trace'):
            traces[r['transaction_id']] = r
    ids = sorted(traces)[:a.limit]
    rows = []
    for tid in ids:
        obs = [dict(tool=t['tool'], data=t['payload']) for t in traces[tid]['tool_trace']]
        for agent, extra in (('v0', 0), ('v1', v1_extra)):
            for level in LEVELS:
                st = _state(ctx[tid], tid, obs, level)
                turns = T.task_turns(st, agent, level)
                total = 0
                for stage, payload, addon in turns:
                    txt = json.dumps(payload, ensure_ascii=False)
                    tok = fixed0 + extra + tools + addon + T.estimate_tokens(txt)
                    rows.append(dict(transaction_id=tid, agent=agent, optimization_version=level,
                                     stage=stage, prompt_tokens_est=tok,
                                     system_tokens=fixed0 + extra + addon,
                                     tool_def_tokens=tools,
                                     state_tokens=T.estimate_tokens(txt)))
                    total += tok
                rows.append(dict(transaction_id=tid, agent=agent, optimization_version=level,
                                 stage='TASK_TOTAL', prompt_tokens_est=total,
                                 system_tokens=(fixed0 + extra) * 3,
                                 tool_def_tokens=tools * 3, state_tokens=total))
    out = run / 'token_optimization' / 'benchmark'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'task_level.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    task = [r for r in rows if r['stage'] == 'TASK_TOTAL']
    means = {}
    for level in LEVELS:
        for agent in ('v0', 'v1'):
            v = [r['prompt_tokens_est'] for r in task
                 if r['optimization_version'] == level and r['agent'] == agent]
            means[f'{level}:{agent}'] = round(sum(v) / len(v), 1) if v else 'NA'
        v = [r['prompt_tokens_est'] for r in task if r['optimization_version'] == level]
        means[level] = round(sum(v) / len(v), 1) if v else 'NA'
    base = means['opt0']
    summary = dict(transactions=ids, turns_per_task=3, method='estimated (chars/3.8) on real traces',
                   task_mean=means,
                   reduction={'opt1': round((base - means['opt1']) / base, 4),
                              'opt2': round((base - means['opt2']) / base, 4)},
                   real_usage=dict(successful_v1_rows=len(traces),
                                   note='provider prompt/cache fields preserved when returned; '
                                        'task totals here are estimates, not billed tokens'))
    C.dumpj(out / 'task_level_summary.json', summary)
    print(json.dumps(summary['task_mean'], ensure_ascii=False))
    print(json.dumps(summary['reduction'], ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
