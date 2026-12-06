"""Fixed-sample (100 ids) V1/V2 paired development runs, with a zero-API dry-run.

    python -B M5/d_final_feedback/dev_sample.py --dry-run
    python -B M5/d_final_feedback/dev_sample.py --agent v2 --concurrency 3

Reads the frozen sample list only; never resamples, never touches formal result directories.
Results go to M5/official_results/official_1001/agent_v2_development/DEV_results/.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402
import investigate as I  # noqa: E402

RUN = C.OFFICIAL_RESULTS / 'official_1001'
DEV_ROOT = RUN / 'agent_v2_development'
DEFAULT_SAMPLE = sorted(DEV_ROOT.glob('run_*/05_Development_Sample_IDs.json'))[-1]
V1_HASH = '9cda27d457fef7eb8b0a8f1bce52d685021c8c1b04b2ca6af7ea5e3f32eef93c'
DATASETS = {'D1': 'new_d1', 'D2': 'new_d2'}


def _plan(sample_path: Path) -> tuple[dict, dict, dict]:
    ids = json.loads(sample_path.read_text(encoding='utf-8'))['transaction_ids']
    owner, ctx, found = {}, {}, {}
    for tag in DATASETS:
        cf = RUN / f'{tag}_agent_candidates.csv'
        cand = [str(x) for x in __import__('pandas').read_csv(cf).transaction_id]
        cset = set(cand)
        for tid in ids:
            if tid in cset:
                if tid in owner:
                    raise SystemExit(f'{tid} appears in more than one dataset')
                owner[tid] = tag
        for line in (RUN / f'{tag}_score_context.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            ctx[str(r['transaction_id'])] = r
    for tid in ids:
        found[tid] = owner.get(tid) is not None and tid in ctx
    return dict(ids=ids, owner=owner, found=found), ctx, {}


def _spec(version: str) -> tuple[dict, str]:
    """Same resolution order as investigate.py: settings() -> live_spec(version, base, model)."""
    gz = I._gz()
    key, base, model = gz.settings()
    if not key:
        raise SystemExit('no API credential resolved by runner.settings(); refusing to send requests')
    spec = gz.live_spec(version if version in ('v0', 'v1') else 'v1', base, model)
    if version == 'v2':
        spec['version'] = 'v2'
        spec['v2_prompt_path'] = str(C.GZ / 'prompts' / 'v2_evidence_fusion.txt')
    else:
        spec['v1_prompt_path'] = str(C.GZ / 'prompts' / 'v1_legacy_2026-12-05.txt')
    spec['latency_budget_ms'] = 120000
    return spec, key


def _cached_ok(target: Path, cfg_hash: str) -> bool:
    if not target.exists():
        return False
    try:
        old = json.loads(target.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return old.get('config_hash') == cfg_hash and not old.get('error')


def _save_result(target: Path, rec: dict, usage: Path, lock, tid: str, ver: str) -> None:
    """Persist one investigation and one usage line; a log failure never invalidates the record."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding='utf-8')
    tmp.replace(target)
    line = json.dumps(dict(transaction_id=tid, agent=ver, tokens=rec['tokens'],
                           calls=rec['model_calls'], error=rec['error']),
                      ensure_ascii=False) + '\n'
    try:
        with lock:
            with usage.open('a', encoding='utf-8') as f:
                f.write(line)
    except OSError as exc:
        print(json.dumps(dict(log_error=str(exc)[:120], transaction_id=tid)), flush=True)


def run(agent: str, concurrency: int, resume: bool, dry: bool,
        max_calls: int, max_tokens: int, sample: Path) -> int:
    plan, ctx, _ = _plan(sample)
    ids = plan['ids']
    missing = [t for t in ids if not plan['found'][t]]
    dup = len(ids) - len(set(ids))
    comp = {f'{tag}|{int(gt)}': 0 for tag in DATASETS for gt in (0, 1)}
    import pandas as pd
    for tag in DATASETS:
        lab = pd.read_csv(C.PROJECT / 'M5' / 'official_datasets' / DATASETS[tag] /
                          'm1' / 'data' / 'test' / 'labels.csv')
        lab = lab.rename(columns={('is_fraud_synthetic' if 'is_fraud_synthetic' in lab.columns
                                   else 'ground_truth'): 'ground_truth'})
        m = dict(zip(lab.transaction_id.astype(str), lab.ground_truth.astype(int)))
        for tid in ids:
            if plan['owner'].get(tid) == tag:
                comp[f'{tag}|{m.get(tid, 0)}'] += 1
    versions = ['v1', 'v2'] if agent == 'both' else [agent]
    payload = dict(sample_file=str(sample), n=len(ids), duplicates=dup, missing=len(missing),
                   by_dataset={t: sum(1 for x in ids if plan['owner'].get(x) == t) for t in DATASETS},
                   composition=comp, agents=versions, concurrency=concurrency,
                   same_inputs='V1 and V2 receive the identical score_context and transaction row',
                   labels_in_input=False, dry_run=dry)
    if dry:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
        print('DRY RUN: no API call, nothing written')
        return 0
    if missing:
        raise SystemExit(f'{len(missing)} sample ids not found in any candidate/context file')

    out = DEV_ROOT / 'DEV_results'
    out.mkdir(parents=True, exist_ok=True)
    budget = I.Budget(max_calls, max_tokens, RUN / 'budget_state.json')   # shared global budget
    breaker = I.CircuitBreaker(out / 'dev_circuit_breaker.json')
    lock = threading.Lock()
    usage = out / 'dev_api_usage.jsonl'

    def tasks():
        for ver in versions:
            for tid in ids:
                yield tid, ver

    def run_one(task):
        tid, ver = task
        if breaker.open or getattr(budget, 'stopped', False):
            return 'pending', tid, ver
        target = out / f'{ver}_score_results' / f'{tid}.json'
        prompt = (C.GZ / 'prompts' / ('v2_evidence_fusion.txt' if ver == 'v2'
                                      else 'v1_legacy_2026-12-05.txt'))
        cfg_hash = C.config_hash(dict(agent=ver, token_opt='opt2', dev_sample='v2dev',
                                      prompt_sha=C.sha(prompt)))
        if resume and _cached_ok(target, cfg_hash):
            return 'cached', tid, ver
        rec = dict(transaction_id=tid, agent_version=ver, dataset=plan['owner'][tid],
                   version=f'{ver}-dev', reference_label='UNCERTAIN', raw_label=None,
                   model_calls=0, tool_calls=0, agent_latency_ms=0.0, error=None,
                   mode='real_llm', optimization_version='opt2', dev_sample=True,
                   config_hash=cfg_hash, tokens=0)
        try:
            gz = I._gz()
            spec, key = _spec(ver)
            from m5_mcp_client import make_handlers
            db = C.PROJECT / 'M5' / 'official_datasets' / DATASETS[plan['owner'][tid]] / 'hist.db'
            h = make_handlers(db, split='test')
            item = dict(ctx[tid])
            agent_obj, trace, box, planner = I.build_agent(ver, key, spec, item, h, budget,
                                                          False, 'opt2', 'legacy')
            box['tid'] = tid
            t = item['transaction']
            row = dict(transaction_id=tid, evidence_context={'tools': {}},
                       amount=t['amount'], currency=t['currency'], timestamp=t['timestamp'],
                       p=item['p_b'], total_score=item['total_score'],
                       missing_key_fields=bool(item['missing_reasons']),
                       cold_start=t['history_txn_count'] < 20)
            ans = agent_obj.investigate(row)
            rec.update(reference_label=gz.reference(ans), raw_label=gz.verdict_label(
                ans.get('model_verdict')), model_calls=ans['model_calls'],
                tool_calls=ans['tool_calls'], agent_latency_ms=ans['agent_latency_ms'],
                error=ans.get('error'), tokens=int(getattr(planner, 'last_usage', 0) or 0),
                tool_trace=trace)
            if ver == 'v2':
                pm = float(item.get('p_b') or 0)
                sm = float(item.get('total_score') or 0)
                vm = rec['raw_label']
                rec['audit'] = dict(risk_conflict_detected=bool(
                    (pm >= 0.5 and vm == 'NORMAL') or (sm >= 30 and vm == 'NORMAL')),
                    risk_conflict_resolved=None,
                    audit_source='python_inferred_from_thresholds_not_model_claim',
                    supporting_fraud_evidence=bool(ans.get('cited_evidence_ids')),
                    supporting_normal_evidence=bool(ans.get('cited_exclusion_ids')),
                    p_b=pm, total_score=sm)
        except Exception as exc:  # noqa: BLE001
            rec['error'] = f'{type(exc).__name__}: {str(exc)[:160]}'
            code = I.CircuitBreaker.status_of(exc)
            rec['http_status'] = code
            if code in I.AUTH_HTTP:
                breaker.record(code, exc)          # 3 consecutive auth failures -> open
            elif not code:
                pass
            else:
                breaker.record(code, exc)
        _save_result(target, rec, usage, lock, tid, ver)
        return ('failed' if rec['error'] else 'done'), tid, ver

    all_tasks = list(tasks())
    stats = {'done': 0, 'cached': 0, 'failed': 0, 'pending': 0}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for i, (status, tid, ver) in enumerate(pool.map(run_one, all_tasks), 1):
            stats[status] += 1
            if i % 10 == 0 or i == len(all_tasks):
                print(json.dumps(dict(progress=f'{i}/{len(all_tasks)}', **stats,
                                      calls=budget.calls, tokens=budget.tokens)), flush=True)
            if budget.stopped or breaker.open:
                print(json.dumps(dict(stop='circuit_breaker' if breaker.open else 'budget',
                                      consecutive_auth=breaker.consecutive)), flush=True)
                break
    (out / 'dev_run_status.json').write_text(json.dumps(
        dict(plan=payload, stats=stats, budget=dict(calls=budget.calls, tokens=budget.tokens),
             circuit_breaker=breaker.snapshot()),
        ensure_ascii=False, indent=2), encoding='utf-8')
    return 0


def _metrics(df, col):
    gt = df.ground_truth.astype(int)
    v = df[col]
    tp = int(((v == 'FRAUD') & (gt == 1)).sum()); tn = int(((v == 'NORMAL') & (gt == 0)).sum())
    fp = int(((v == 'FRAUD') & (gt == 0)).sum()); fn = int(((v == 'NORMAL') & (gt == 1)).sum())
    unc = int((v == 'UNCERTAIN').sum()); fail = int((v == 'TECHNICAL_FAILURE').sum())
    dec = tp + tn + fp + fn
    pos, neg = int((gt == 1).sum()), int((gt == 0).sum())
    d = lambda a, b: (a / b) if b else None
    prec, rec = d(tp, tp + fp), d(tp, pos)
    return dict(n=len(df), valid=len(df) - fail, tp=tp, tn=tn, fp=fp, fn=fn, uncertain=unc,
                failed=fail, overall_accuracy=d(tp + tn, len(df)),
                conditional_accuracy=d(tp + tn, dec), overall_recall=rec,
                conditional_recall=d(tp, tp + fn), overall_fpr=d(fp, neg),
                conditional_fpr=d(fp, fp + tn), precision=prec,
                overall_f1=d(2 * prec * rec, prec + rec) if prec and rec else None,
                conditional_f1=d(2 * tp, 2 * tp + fp + fn),
                balanced_accuracy=d(d(tn, neg) + rec, 2) if rec is not None else None,
                coverage=d(dec, len(df)), uncertain_rate=d(unc, len(df)),
                failure_rate=d(fail, len(df)), fraud_as_normal=fn, fraud_as_normal_rate=d(fn, pos))


def evaluate(sample_path: Path) -> int:
    import pandas as pd
    plan, ctx, _ = _plan(sample_path)
    ids = set(str(x) for x in plan['ids'])
    rows = []
    for tag in DATASETS:
        lab = pd.read_csv(C.PROJECT / 'M5' / 'official_datasets' / DATASETS[tag] /
                          'm1' / 'data' / 'test' / 'labels.csv')
        lab = lab.rename(columns={('is_fraud_synthetic' if 'is_fraud_synthetic' in lab.columns
                                   else 'ground_truth'): 'ground_truth'})
        m = dict(zip(lab.transaction_id.astype(str), lab.ground_truth.astype(int)))
        v1 = {}
        d1 = RUN / f'{tag}_opt2_v1_score_results'
        for f in d1.glob('*.json'):
            r = json.loads(f.read_text(encoding='utf-8'))
            if str(r['transaction_id']) in ids:
                v1[str(r['transaction_id'])] = ('TECHNICAL_FAILURE' if r.get('error')
                                                else str(r.get('reference_label', '')).upper())
        v2 = {}
        d2 = DEV_ROOT / 'DEV_results' / 'v2_score_results'
        for f in d2.glob('*.json'):
            r = json.loads(f.read_text(encoding='utf-8'))
            if str(r['transaction_id']) in ids:
                v2[str(r['transaction_id'])] = ('TECHNICAL_FAILURE' if r.get('error')
                                                else str(r.get('reference_label', '')).upper())
        for tid in ids:
            if plan['owner'].get(tid) == tag:
                rows.append(dict(dataset=tag, transaction_id=tid, ground_truth=m.get(tid),
                                 v1=v1.get(tid, 'NOT_RUN'), v2=v2.get(tid, 'NOT_RUN')))
    df = pd.DataFrame(rows)
    dest = DEV_ROOT / 'DEV_results' / 'evaluation'
    dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest / 'paired_transactions.csv', index=False)
    summary = pd.DataFrame([dict(model='V1_legacy', **_metrics(df, 'v1')),
                            dict(model='V2_evidence_fusion', **_metrics(df, 'v2'))])
    summary.to_csv(dest / 'v1_v2_metrics.csv', index=False)
    trans = []
    for gt, name in ((0, 'NORMAL'), (1, 'FRAUD')):
        sub = df[df.ground_truth == gt]
        for a, b in (('NORMAL', 'FRAUD'), ('FRAUD', 'NORMAL'), ('NORMAL', 'UNCERTAIN'),
                     ('UNCERTAIN', 'NORMAL'), ('FRAUD', 'UNCERTAIN'), ('UNCERTAIN', 'FRAUD'),
                     ('FRAUD', 'FRAUD'), ('NORMAL', 'NORMAL'), ('UNCERTAIN', 'UNCERTAIN')):
            trans.append(dict(ground_truth=name, transition=f'{a}->{b}',
                              count=int(((sub.v1 == a) & (sub.v2 == b)).sum())))
    pd.DataFrame(trans).to_csv(dest / 'paired_transition.csv', index=False)
    try:
        from openpyxl import Workbook
        wb = Workbook(); wb.remove(wb.active)
        for title, d in (('Metrics', summary), ('Transitions', pd.DataFrame(trans)),
                         ('Transactions', df)):
            ws = wb.create_sheet(title); ws.append(list(d.columns))
            for row in d.itertuples(index=False):
                ws.append(list(row))
        wb.save(dest / 'V1_V2_Paired_Evaluation.xlsx')
    except Exception as exc:  # noqa: BLE001
        print('xlsx skipped:', exc)
    lines = ['# V1 vs V2 配对评价（开发样本 100 笔）', '',
             f"- 样本：{sample_path}", f"- 已完成 V2 调查：{int((df.v2 != 'NOT_RUN').sum())}/100",
             f"- 已完成 V1 调查：{int((df.v1 != 'NOT_RUN').sum())}/100", '',
             '| 模型 | n | Overall Acc | Cond Acc | Overall Recall | Overall FPR | Coverage | UNC | Fail | 欺诈判NORMAL |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in summary.itertuples(index=False):
        lines.append(f'| {r.model} | {r.n} | {r.overall_accuracy} | {r.conditional_accuracy} | '
                     f'{r.overall_recall} | {r.overall_fpr} | {r.coverage} | {r.uncertain} | '
                     f'{r.failed} | {r.fraud_as_normal} |')
    (dest / 'V1_V2_Paired_Evaluation.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'dest': str(dest), 'v2_done': int((df.v2 != 'NOT_RUN').sum()),
                      'v1_done': int((df.v1 != 'NOT_RUN').sum())}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', default='official_1001')
    ap.add_argument('--agent', choices=['v1', 'v2', 'both'], default='v2')
    ap.add_argument('--concurrency', type=int, default=3)
    ap.add_argument('--resume', action='store_true', default=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--sample-ids', default=str(DEFAULT_SAMPLE))
    ap.add_argument('--max-api-calls', type=int, default=5000)
    ap.add_argument('--max-tokens', type=int, default=25000000)
    a = ap.parse_args(argv)
    if a.evaluate:
        return evaluate(Path(a.sample_ids))
    return run(a.agent, a.concurrency, a.resume, a.dry_run, a.max_api_calls, a.max_tokens,
               Path(a.sample_ids))


if __name__ == '__main__':
    sys.exit(main())
