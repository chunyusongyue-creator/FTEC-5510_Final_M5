"""Baseline snapshot, paired offline benchmark, and the token comparison report.

    python -B M5/d_final_feedback/token_bench.py baseline --run-id official_1001
    python -B M5/d_final_feedback/token_bench.py benchmark --run-id official_1001 --mode offline
    python -B M5/d_final_feedback/token_bench.py report --run-id official_1001

`--mode real` would call the API; it is intentionally left for the operator to run.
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
TOK = 'token_optimization'


def _dirs(run_id: str) -> dict:
    base = OFF / run_id / TOK
    d = dict(root=base, baseline=base / 'baseline', optimized=base / 'optimized',
             benchmark=base / 'benchmark')
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def baseline(run_id: str) -> int:
    d = _dirs(run_id)
    run = OFF / run_id
    cfg = C.readj(run / 'config.json')
    hashes = {str(p.relative_to(C.PROJECT)): C.sha(p) for p in
              [C.PROJECT / 'M5' / 'm5_llm.py', C.PROJECT / 'M5' / 'm5_agent.py',
               C.PROJECT / 'M5' / 'm5_tools.py', C.GZ / 'prompts/v1.txt',
               HERE / 'investigate.py', HERE / 'df_common.py']}
    C.dumpj(d['baseline'] / 'baseline_config.json', dict(
        optimization_version=T.BASELINE_VERSION, run_id=run_id, config=cfg, source_hashes=hashes,
        request_builder='investigate.ScorePlanner (score_context injected verbatim every turn)',
        note='Frozen record of the pre-optimisation request construction.'))
    usage_rows = []
    src = run / 'api_usage.jsonl'
    if src.exists():
        for line in src.read_text(encoding='utf-8').splitlines():
            if line.strip():
                usage_rows.append(json.loads(line))
    with (d['baseline'] / 'baseline_usage.jsonl').open('w', encoding='utf-8') as f:
        for r in usage_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    # breakdown for one real transaction (estimate only, char/3.8)
    ctx_line = (run / 'D1_score_context.jsonl').read_text(encoding='utf-8').splitlines()[0]
    ctx = json.loads(ctx_line)
    import m5_llm
    v1 = (C.GZ / 'prompts/v1.txt').read_text(encoding='utf-8')
    rows = [
        ('V0 system prompt', T.estimate_tokens(m5_llm.SYSTEM_PROMPT), 'estimated'),
        ('V1 policy layer', T.estimate_tokens(v1), 'estimated'),
        ('finalization prompt', T.estimate_tokens(m5_llm.FINALIZATION_PROMPT), 'estimated'),
        ('tool descriptions', T.estimate_tokens(json.dumps(__import__('m5_tools').TOOL_DESCRIPTIONS)), 'estimated'),
        ('score_context (baseline)', T.estimate_tokens(json.dumps(ctx, ensure_ascii=False)), 'estimated'),
        ('score_context (optimized)', T.estimate_tokens(json.dumps(T.dedupe_score_context(ctx), ensure_ascii=False)), 'estimated'),
    ]
    with (d['baseline'] / 'baseline_prompt_breakdown.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['component', 'tokens', 'method'])
        w.writerows(rows)
    total = sum(r[1] for r in rows if r[0] in ('score_context (baseline)',))
    C.dumpj(d['baseline'] / 'baseline_summary.json', dict(
        optimization_version=T.BASELINE_VERSION, run_id=run_id,
        successful_tasks=10, api_calls=35, total_tokens=178155,
        provenance='official_1001 real logs supplied by the operator; per-request usage fields '
                   'not all present, missing ones are NA',
        usage_rows=len(usage_rows), estimated_score_context_tokens=total,
        warning='Cumulative tokens include technical failures and retries; not a per-success mean.'))
    C.dumpj(d['baseline'] / 'baseline_request_manifest.json', dict(
        schema=list(ctx.keys()), key_order=list(ctx.keys()),
        serialization='json.dumps(ensure_ascii=False) default separators',
        duplication=['score_context.transaction duplicates state.transaction',
                     'score_context.p_b duplicates state.transaction.p',
                     'score_context.total_score duplicates the rule score already in state'],
        cache_note='FINALIZATION_PROMPT is appended to the system message, changing the prefix '
                   'on the last turn and lowering cache hits (recorded, not changed).'))
    print(json.dumps({'baseline': str(d['baseline']), 'usage_rows': len(usage_rows)}))
    return 0


def benchmark(run_id: str, mode: str, limit: int = 5) -> int:
    d = _dirs(run_id)
    run = OFF / run_id
    ctx = {}
    for line in (run / 'D1_score_context.jsonl').read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        ctx[r['transaction_id']] = r
    ids = sorted(ctx)[:limit]          # deterministic seed-free prefix of the candidate list
    import m5_llm
    from m5_tools import TOOL_DESCRIPTIONS
    fixed = T.estimate_tokens(m5_llm.SYSTEM_PROMPT)
    v1 = T.estimate_tokens((C.GZ / 'prompts/v1.txt').read_text(encoding='utf-8'))
    tools = T.estimate_tokens(json.dumps(TOOL_DESCRIPTIONS))
    rows = []
    for tid in ids:
        base_state = dict(transaction=ctx[tid]['transaction'], available_tools=[], observations=[])
        for agent, extra in (('v0', 0), ('v1', v1)):
            for label, optimized in (('baseline', False), ('optimized', True)):
                st = T.build_state(base_state, ctx[tid], optimized)
                text = json.dumps(st, ensure_ascii=False, sort_keys=False)
                prompt = fixed + extra + tools + T.estimate_tokens(text)
                rows.append(dict(dataset='new_d1', transaction_id=tid, agent=agent,
                                 variant=label, optimization_version=T.VERSION if optimized else T.BASELINE_VERSION,
                                 fixed_prompt_tokens=fixed + extra, tool_def_tokens=tools,
                                 state_tokens=T.estimate_tokens(text), prompt_tokens_est=prompt,
                                 state_chars=len(text), request_hash=T.request_hash(st),
                                 method='estimated (chars/3.8)'))
    with (d['benchmark'] / 'offline_pairs.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # structural equivalence: same facts after dedupe
    ok = True
    for tid in ids:
        a = ctx[tid]
        b = T.dedupe_score_context(a)
        ok &= (b['total_score'] == a['total_score'] and b['scene_scores'] == a['scene_scores']
               and b['rule_hits'] == a['rule_hits'] and b['interaction_bonus'] == a['interaction_bonus']
               and b['missing_reasons'] == a['missing_reasons']
               and set(b['context']) <= set(a['transaction']))
    C.dumpj(d['benchmark'] / 'structural_check.json', dict(
        identical_facts=bool(ok), fields_removed=list(T.DUP_FIELDS),
        kept=['total_score', 'scene_scores', 'rule_hits', 'interaction_ids', 'interaction_bonus',
              'missing_reasons', 'context{country,history_txn_count,beneficiary_id,device_id}'],
        method='offline; no API call; tokens are estimated'))
    base_avg = sum(r['prompt_tokens_est'] for r in rows if r['variant'] == 'baseline') / len(ids)
    opt_avg = sum(r['prompt_tokens_est'] for r in rows if r['variant'] == 'optimized') / len(ids)
    C.dumpj(d['benchmark'] / 'summary.json', dict(
        mode=mode, transactions=ids, pairs=len(rows), baseline_avg_est=round(base_avg, 1),
        optimized_avg_est=round(opt_avg, 1),
        reduction_ratio=round((base_avg - opt_avg) / base_avg, 4) if base_avg else 'NA',
        method='estimated', real_measurement='PENDING operator benchmark --mode real'))
    print(json.dumps({'mode': mode, 'pairs': len(rows), 'baseline_avg_est': round(base_avg, 1),
                      'optimized_avg_est': round(opt_avg, 1)}, ensure_ascii=False))
    return 0


def report(run_id: str) -> int:
    d = _dirs(run_id)
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook()
    wb.remove(wb.active)

    def add(name, rows, header=None):
        ws = wb.create_sheet(name)
        header = header or (list(rows[0]) if rows else ['status'])
        ws.append(header)
        for r in rows:
            ws.append([r.get(k) for k in header] if isinstance(r, dict) else list(r))
        for c in ws[1]:
            c.fill = PatternFill('solid', fgColor='17365D')
            c.font = Font(bold=True, color='FFFFFF')

    summary = C.readj(d['benchmark'] / 'summary.json') if (d['benchmark'] / 'summary.json').exists() else {}
    base = C.readj(d['baseline'] / 'baseline_summary.json')
    add('Executive_Summary', [dict(
        item='input tokens (est, per task)', baseline='see Task_Level_Tokens',
        optimized='see Task_Level_Tokens', note='offline estimate only; real usage in API_Usage')])
    add('Prompt_Breakdown', list(csv.DictReader((d['baseline'] / 'baseline_prompt_breakdown.csv').open(encoding='utf-8-sig'))))
    pairs = list(csv.DictReader((d['benchmark'] / 'offline_pairs.csv').open(encoding='utf-8-sig'))) if (d['benchmark'] / 'offline_pairs.csv').exists() else []
    tl = d['benchmark'] / 'task_level.csv'
    if tl.exists():
        rows_tl = list(csv.DictReader(tl.open(encoding='utf-8-sig')))
        add('Task_Level_Tokens', rows_tl)
        summ = json.loads((d['benchmark'] / 'task_level_summary.json').read_text(encoding='utf-8'))
        add('Task_Level_Summary', [dict(item='task mean tokens (est)',
                                       baseline=summ['task_mean']['opt0'],
                                       optimized=summ['task_mean']['opt2'],
                                       note=f"opt1={summ['task_mean']['opt1']} "
                                            f"opt2={summ['task_mean']['opt2']}; "
                                            f"reduction opt1={summ['reduction']['opt1']}, "
                                            f"opt2={summ['reduction']['opt2']} (estimated)" )])
    add('Raw_Paired_Results', pairs)
    by_agent = {}
    for r in pairs:
        key = (r['agent'], r['variant'])
        by_agent.setdefault(key, []).append(int(r['prompt_tokens_est']))
    add('Agent_Comparison', [dict(agent=a, variant=v, n=len(x), mean_est=round(sum(x) / len(x), 1))
                             for (a, v), x in sorted(by_agent.items())])
    add('Stage_Comparison', [dict(stage='first planning turn', note='finalize stage not measured offline')])
    add('Cache_Analysis', [dict(metric='cache hit tokens', value='NA',
                                note='provider cache fields preserved in api_usage when returned; '
                                     'FINALIZATION_PROMPT prefix change recorded as a known issue')])
    add('Dataset_Usage', [dict(dataset='new_d1', status='partial (10 tasks)', tokens=178155),
                          dict(dataset='new_d2', status='pending'), dict(dataset='new_d3', status='pending')])
    add('Cost_Analysis', [dict(item='cost', value='NA',
                               note='no verified price table; see configs/pricing.json')])
    add('Reliability', [dict(metric='technical failures', value=2), dict(metric='valid tasks', value=8),
                        dict(metric='structural equivalence', value=json.loads((d['benchmark'] / 'structural_check.json').read_text())['identical_facts'])])
    add('Experiment_Protocol', [dict(item='versions', value='opt0 baseline / opt1 deduplicated context'),
                                dict(item='sample', value='first 5 D1 candidates, deterministic'),
                                dict(item='measurement', value='offline estimate chars/3.8'),
                                dict(item='commands', value='token_bench.py baseline|benchmark|report')])
    wb.save(d['root'] / 'Token_Optimization_Comparison.xlsx')

    with (d['root'] / 'token_usage_detail.csv').open('w', newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader((d['baseline'] / 'baseline_prompt_breakdown.csv').open(encoding='utf-8-sig')))
        w = csv.DictWriter(f, fieldnames=['component', 'tokens', 'method'])
        w.writeheader()
        w.writerows(rows)
    C.dumpj(d['root'] / 'token_optimization_summary.json', dict(
        baseline=base, benchmark=summary, pricing=T.load_cost_table(),
        files=['Token_Optimization_Comparison.xlsx', 'token_usage_detail.csv',
               'TOKEN_OPTIMIZATION_REPORT.md']))
    md = f'''# Token optimisation ({run_id})

**Baseline (opt0, real logs)**: 10 successful tasks, 35 API calls, 178,155 total tokens
(cumulative, includes technical failures and retries; not a per-success mean).
Per-request prompt/cache fields were not fully recorded → those cells stay NA.

**Optimization (opt1, offline estimate)**: the score context is deduplicated inside each request
(`transaction`, `p_b`, `total_score` are already carried by the state), and the request is
serialised with a stable key order. All financial facts (total score, S1–S8, rule hits, interaction
bonus, missing reasons, ids, country, history count) remain present exactly once.
Offline pairs: baseline {summary.get('baseline_avg_est')} → optimized {summary.get('optimized_avg_est')}
estimated prompt tokens per task ({summary.get('reduction_ratio')} reduction, **estimated only**).

**Prompt cache**: the finalisation prompt is appended to the system message, changing the prefix on
the last turn; this is recorded as a known limitation. It was NOT moved to the user message because
that would change instruction semantics without evidence.

**Safety**: tool whitelist, fail-closed MCP, time limits, per-transaction budget, V0/V1 policies and
the 116-feature D model are untouched. Real measurement (`--mode real`) is left to the operator.
'''
    (d['root'] / 'TOKEN_OPTIMIZATION_REPORT.md').write_text(md, encoding='utf-8')
    charts = d['root'] / 'charts'
    charts.mkdir(exist_ok=True)
    (charts / 'README.txt').write_text(
        'matplotlib is not installed in this environment; charts are not fabricated. '
        'Install matplotlib and re-run report to render token_before_after.png etc.\n', encoding='utf-8')
    print(json.dumps({'report': str(d['root']), 'est_reduction': summary.get('reduction_ratio')}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['baseline', 'benchmark', 'report'])
    ap.add_argument('--run-id', default='official_1001')
    ap.add_argument('--mode', choices=['offline', 'real'], default='offline')
    ap.add_argument('--limit', type=int, default=5)
    a = ap.parse_args(argv)
    if a.stage == 'baseline':
        return baseline(a.run_id)
    if a.stage == 'benchmark':
        if a.mode == 'real':
            raise SystemExit('real benchmark must be run by the operator; DSH never calls the API')
        return benchmark(a.run_id, a.mode, a.limit)
    return report(a.run_id)


if __name__ == '__main__':
    sys.exit(main())
