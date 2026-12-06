"""Run exactly three supplementary V1 Opt2 Agent demonstration cases.

Frozen V1 Legacy prompt + Opt2 request construction + five E1 MCP tools.
No ML training, no formal-result overwrite, max 9 LLM requests, no retries beyond
the frozen transport retry path.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\Lenovo\Desktop\F5510')
M5 = ROOT / 'M5'
OUT = M5 / 'Agent_Decision_Demo_Cases'
DBG = M5 / 'd_final_feedback'
sys.path.insert(0, str(DBG))
import df_common as C  # noqa: E402
import investigate as INV  # noqa: E402
from m5_tools import public_transaction  # noqa: E402
import token_opt as T_OPT  # noqa: E402
import v1_stats as V1_STATS  # noqa: E402

RUN = ROOT / 'M5/official_results/official_1001'
HANDOVER = ROOT / 'FINAL_HANDOVER_M5_M3_M6_20261206T145734'
ZIP_PATH = HANDOVER / 'F5510_Agent_Decision_Demo_Cases.zip'
MODELS = M5 / 'bank_continual_learning_v2/models'
METRICS = M5 / 'bank_continual_learning_v2/results'

CASES = [
    dict(key='A', folder='02_Case_A_Fraud', tid='v1p2-s20261212-e00071151',
         dataset='D2', expected_historical='FRAUD',
         rationale='984,300 HKD, ML p=0.9297, score=100, S2/S8 risk, historical FRAUD; five tools recorded.'),
    dict(key='B', folder='03_Case_B_Normal', tid='v1p2-s20261212-e00068021',
         dataset='D2', expected_historical='NORMAL',
         rationale='High ML p=0.7297 and score=30 but historical NORMAL; rich normal-history tools; five tools recorded.'),
    dict(key='C', folder='04_Case_C_Uncertain', tid='v1p2-s20261211-e00071940',
         dataset='D1', expected_historical='UNCERTAIN',
         rationale='ML p=0.8309, score=30, historical UNCERTAIN with complete five-tool trace; not a technical failure.'),
]

TOOL_NAMES = ('recent_transactions', 'beneficiary_history', 'device_history', 'velocity', 'amount_deviation')


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    return str(obj)


def dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_digest(paths):
    h = hashlib.sha256()
    files = []
    for p in paths:
        p = Path(p)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(x for x in p.rglob('*') if x.is_file())
    for f in sorted(files, key=lambda x: str(x)):
        h.update(str(f.relative_to(ROOT)).encode())
        h.update(sha(f).encode())
    return h.hexdigest()


def load_root_env():
    p = ROOT / '.env'
    if not p.exists():
        return
    for line in p.read_text(encoding='utf-8').splitlines():
        s = line.strip()
        if not s or s.startswith('#') or '=' not in s:
            continue
        k, v = s.split('=', 1)
        k, v = k.strip(), v.strip()
        if k in ('DEEPSEEK_API_KEY', 'DEEPSEEK_BASE_URL', 'DEEPSEEK_MODEL',
                 'M5_LLM_API_KEY', 'M5_LLM_BASE_URL', 'M5_LLM_MODEL'):
            os.environ.setdefault(k, v)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def main():
    load_root_env()
    OUT.mkdir(parents=True, exist_ok=True)
    for d in ('01_Context',):
        (OUT / d).mkdir(exist_ok=True)
    log_lines = [f'START {utc()}']
    api_requests = []
    log = []

    # Formal-result hashes before the run.
    before = dict(
        agent_1191=tree_digest([RUN / 'D1_opt2_v1_score_results',
                                RUN / 'D2_opt2_v1_score_results']),
        models_390=tree_digest([MODELS]),
        formal_metrics=tree_digest([METRICS / 'metrics_full.csv',
                                    METRICS / 'metrics_ablation.csv',
                                    M5 / 'bank_continual_learning_v2/FINAL_VALIDATION.json']),
    )

    # Load historical records, predictions, contexts and labels.
    histories, preds, contexts, bases = {}, {}, {}, {}
    for ds in ('D1', 'D2'):
        for c in CASES:
            if c['dataset'] != ds:
                continue
            tid = c['tid']
            histories[tid] = json.loads((RUN / f'{ds}_opt2_v1_score_results/{tid}.json').read_text(encoding='utf-8'))
        p = pd.read_csv(RUN / f'{ds}_predictions.csv').set_index('transaction_id')
        b = pd.read_csv(ROOT / f'M5/official_datasets/new_{ds.lower()}/m1/data/test/base_features.csv', low_memory=False).set_index('transaction_id')
        lab = pd.read_csv(ROOT / f'M5/official_datasets/new_{ds.lower()}/m1/data/test/labels.csv').set_index('transaction_id')
        preds[ds] = p
        bases[ds] = b.join(lab, how='inner')
        ctx = {}
        for line in (RUN / f'{ds}_score_context.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            ctx[r['transaction_id']] = r
        contexts[ds] = ctx

    gz = INV._gz()
    key, base_url, model = gz.settings()
    if not key:
        raise SystemExit('NO_API_KEY: root .env / environment did not provide a key')
    cfg = C.readj(RUN / 'config.json')
    prompt_path = C.GZ / 'prompts/v1_legacy_2026-12-05.txt'
    spec = gz.live_spec('v1', base_url, model)
    spec['v1_prompt_path'] = str(prompt_path)
    spec['latency_budget_ms'] = 120000
    config_hash = C.config_hash(dict(cfg, agent='v1', token_opt='opt2'))
    input_hash = C.sha(RUN / 'D1_agent_candidates.csv')
    prompt_hash = C.sha(prompt_path)
    system_prompt_hash = C.sha(C.GZ / 'prompts/v1_legacy_2026-12-05.txt')

    import requests
    orig_post = requests.post
    def recording_post(url, **kwargs):
        payload = kwargs.get('json') or {}
        t0 = time.perf_counter()
        item = dict(index=len(api_requests) + 1, url=str(url),
                    model=payload.get('model'), temperature=payload.get('temperature'),
                    top_p=payload.get('top_p'), max_tokens=payload.get('max_tokens'),
                    sent_at_utc=utc())
        messages = payload.get('messages') or []
        item['system_prompt'] = messages[0].get('content') if messages else None
        item['user_prompt'] = messages[1].get('content') if len(messages) > 1 else None
        try:
            item['state'] = json.loads(item['user_prompt']) if item['user_prompt'] else None
        except Exception:
            item['state'] = None
        headers = dict(kwargs.get('headers') or {})
        if 'Authorization' in headers:
            headers['Authorization'] = 'Bearer ***REDACTED***'
        item['headers_sanitized'] = headers
        api_requests.append(item)
        resp = orig_post(url, **kwargs)
        item['latency_ms'] = round((time.perf_counter() - t0) * 1000, 3)
        item['http_status'] = resp.status_code
        item['response_text'] = resp.text
        try:
            body = resp.json()
            item['response_json'] = body
            item['usage'] = body.get('usage')
        except Exception:
            item['response_json'] = None
            item['usage'] = None
        return resp
    requests.post = recording_post

    results = {}
    budget = INV.Budget(9, 200000, None)
    try:
        for c in CASES:
            tid, ds = c['tid'], c['dataset']
            case_dir = OUT / c['folder']
            case_dir.mkdir(parents=True, exist_ok=True)
            item_ctx = contexts[ds][tid]
            t = item_ctx['transaction']
            row = dict(transaction_id=tid, evidence_context={'tools': {}},
                       amount=t['amount'], currency=t['currency'], timestamp=t['timestamp'],
                       p=item_ctx['p_b'], total_score=item_ctx['total_score'],
                       missing_key_fields=bool(item_ctx['missing_reasons']),
                       cold_start=t['history_txn_count'] < 20)
            db = ROOT / f"M5/official_datasets/new_{ds.lower()}/hist.db"
            from m5_mcp_client import make_handlers
            h = make_handlers(db, split='test')
            events, tool_events = [], []
            start_idx = len(api_requests)
            agent, trace, box, planner = INV.build_agent(
                'v1', key, spec, item_ctx, h, budget, False, 'opt2', 'legacy')
            box['tid'] = tid
            orig_run = agent.registry.run
            def run_tool(tool, context):
                t0 = time.perf_counter()
                obs = orig_run(tool, context)
                tool_events.append(dict(tool=tool, order=len(tool_events) + 1,
                                        tool_input=clean(context),
                                        observation=clean(obs.to_prompt()),
                                        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                                        status='OK'))
                return obs
            agent.registry.run = run_tool
            ans = agent.investigate(row)
            requests_for_case = api_requests[start_idx:]
            raw_tool = [dict(tool=x['tool'], order=i + 1, raw_payload=clean(x['payload']),
                             status='OK') for i, x in enumerate(trace)]
            structured = [e['observation'] for e in tool_events]
            # Actual final context from the last request sent, not a reconstruction.
            last_req = requests_for_case[-1] if requests_for_case else None
            final_state = last_req.get('state') if last_req else None
            final_ids = set()
            if final_state:
                for ob in final_state.get('observations', []):
                    for ev in ob.get('evidence', []):
                        final_ids.add(str(ev.get('id')))
            cited = list(ans.get('cited_evidence_ids') or [])
            available = {str(ev.get('id')) for ob in structured for ev in ob.get('evidence', [])}
            missing = [x for x in cited if x not in available]
            model_verdict = ans.get('model_verdict')
            final_verdict = ans.get('verdict')
            reference = gz.reference(ans)
            label = {'supports_pass': 'NORMAL', 'supports_decline': 'FRAUD'}.get(final_verdict, 'UNCERTAIN')
            offline = bases[ds].loc[tid]
            hist = histories[tid]
            usage = [r.get('usage') or {} for r in requests_for_case]
            input_tokens = sum(int(u.get('prompt_tokens') or 0) for u in usage)
            output_tokens = sum(int(u.get('completion_tokens') or 0) for u in usage)
            total_tokens = sum(int(u.get('total_tokens') or 0) for u in usage)
            initial = dict(
                transaction_id=tid, dataset=ds,
                transaction=clean({k: t.get(k) for k in ('amount', 'currency', 'timestamp', 'history_txn_count')}),
                ml_probability=float(item_ctx['p_b']), financial_risk_score=float(item_ctx['total_score']),
                rule_hits=clean(item_ctx.get('rule_hits', [])),
                scene_scores=clean(item_ctx.get('scene_scores', {})),
                missing_reasons=clean(item_ctx.get('missing_reasons', [])),
                frozen_route=str(preds[ds].loc[tid, 'route']),
                mandatory=bool(preds[ds].loc[tid, 'mandatory']),
                agent_version='v1', optimization_version='opt2',
                model=model, temperature=spec['temperature'], top_p=spec['top_p'],
                max_tokens=spec['max_tokens'], prompt_path=str(prompt_path.relative_to(ROOT)),
                prompt_sha256=prompt_hash, config_hash=config_hash,
                input_hash=input_hash, agent_input=clean(public_transaction(row)),
                base_features=clean(bases[ds].loc[tid].drop(columns=['is_fraud_synthetic', 'scenario_truth', 'fraud_mechanism', 'scam_type', 'mule_role'], errors='ignore').to_dict()),
                note='Ground truth and scenario labels are isolated in 13_offline_evaluation.json and were never sent to the LLM.',
            )
            dump(initial, case_dir / '01_initial_context.json')
            dump(requests_for_case, case_dir / '02_llm_requests.json')
            dump([dict(index=i + 1, response_text=r.get('response_text'), response_json=r.get('response_json'),
                       usage=r.get('usage'), latency_ms=r.get('latency_ms')) for i, r in enumerate(requests_for_case)],
                 case_dir / '03_llm_responses.json')
            dump(raw_tool, case_dir / '04_raw_tool_results.json')
            dump(structured, case_dir / '05_structured_observations.json')
            post_hoc_stats = V1_STATS.summarize(structured, dict(t, p_b=item_ctx['p_b'], total_score=item_ctx['total_score']))
            dump(dict(status='NOT_IN_ORIGINAL_CONTEXT',
                      reason='Legacy V1 Opt2 does not call v1_stats.summarize; behavior_stats is absent from the actual LLM state.',
                      post_hoc_existing_code_result=clean(post_hoc_stats),
                      post_hoc_label='POST-HOC ONLY: not part of the original Agent prompt or decision.'),
                 case_dir / '06_behavior_statistics.json')
            dump(dict(status='FROM_ACTUAL_FINAL_REQUEST',
                      observations=(final_state or {}).get('observations', []),
                      score_context=(final_state or {}).get('score_context'),
                      note='This is the observation payload in the last request actually sent to the LLM.'),
                 case_dir / '07_compressed_evidence.json')
            dump(final_state, case_dir / '08_final_llm_context.json')
            # Field mapping.
            mapping = []
            for ob in structured:
                tool = ob.get('tool')
                data = ob.get('data') or {}
                for ev in ob.get('evidence', []):
                    fld = str(ev.get('field'))
                    mapping.append(dict(source_tool=tool, raw_field=fld,
                                        raw_value=clean(data.get(fld)),
                                        processing='normalized to evidence; Opt2 pack_observations',
                                        processed_field=ev.get('id'),
                                        in_final_context=str(ev.get('id')) in final_ids))
            for k in ('p_b', 'total_score', 'rule_hits'):
                mapping.append(dict(source_tool='score_context', raw_field=k,
                                    raw_value=clean(item_ctx.get(k)),
                                    processing='dedupe_score_context',
                                    processed_field=f'score_context.{k}', in_final_context=bool(final_state and 'score_context' in final_state)))
            pd.DataFrame(mapping).to_csv(case_dir / '09_evidence_field_mapping.csv', index=False)
            validation = dict(
                model_verdict=model_verdict, final_verdict=final_verdict,
                final_reference_label=reference, cited_evidence_ids=cited,
                available_evidence_count=len(available), missing_cited_ids=missing,
                cited_evidence_valid=len(missing) == 0,
                evidence_sufficient=bool(ans.get('evidence_sufficient')),
                verdict_override_reason=ans.get('verdict_override_reason'),
                inconclusive_reason=ans.get('inconclusive_reason'),
                verification_conflict=bool(ans.get('verification_conflict')),
                downgraded=(final_verdict != model_verdict),
                accepted=(not ans.get('error') and len(missing) == 0 and final_verdict != 'failed'),
                error=ans.get('error'),
                note='Evidence-ID existence check is not semantic proof of fraud.',
            )
            dump(validation, case_dir / '10_evidence_validation.json')
            recommendation = dict(
                final_ai_recommendation=label,
                final_reference_label=reference,
                human_review_required_by_frozen_route=bool(preds[ds].loc[tid, 'route'] != 'PASS'),
                agent_escalation_recommended=(label != 'NORMAL'),
                note='Advisory only; no payment authorization or production decision is claimed.',
            )
            dump(recommendation, case_dir / '11_final_recommendation.json')
            post_hoc = (f"POST-HOC EVIDENCE EXPLANATION (not original reasoning). "
                        f"The Agent returned {model_verdict}; Python validation produced {final_verdict} ({reference}). "
                        f"Cited evidence IDs: {', '.join(cited) if cited else 'none'}. "
                        f"Actual cited fields: " + '; '.join(
                            f"{e.get('source_tool')}.{e.get('field')}={e.get('value')}" for e in ans.get('evidence', [])[:6]) +
                        ". This explanation is derived from saved tool evidence and structured output; it is not a hidden chain-of-thought.")
            dump(dict(text=post_hoc, label='Post-hoc Evidence Explanation',
                      original_agent_reasoning='NOT_RECORDED'), case_dir / '12_post_hoc_explanation.json')
            (case_dir / '12_post_hoc_explanation.md').write_text(
                '# Post-hoc Evidence Explanation\n\n' + post_hoc + '\n', encoding='utf-8')
            dump(dict(ground_truth=int(offline['is_fraud_synthetic']),
                      scenario_truth=str(offline.get('scenario_truth')),
                      fraud_mechanism=str(offline.get('fraud_mechanism')),
                      historical_verdict=hist.get('reference_label'),
                      historical_raw_label=hist.get('raw_label'),
                      historical_error=hist.get('error'),
                      historical_tokens=hist.get('tokens'),
                      historical_latency_ms=hist.get('agent_latency_ms'),
                      historical_config_hash=hist.get('config_hash'),
                      new_config_hash=config_hash,
                      config_hash_match=(hist.get('config_hash') == config_hash)),
                 case_dir / '13_offline_evaluation.json')
            summary = (f"# Case {c['key']} — {c['expected_historical']} (historical selection)\n\n"
                       f"- Transaction: `{tid}` ({ds})\n- Amount: {t['amount']} {t['currency']}\n"
                       f"- ML probability: {item_ctx['p_b']:.6f}; financial score: {item_ctx['total_score']}\n"
                       f"- Frozen route: {preds[ds].loc[tid, 'route']}\n"
                       f"- Historical Agent verdict (offline only): {hist.get('reference_label')}\n"
                       f"- New model verdict: {model_verdict}; final: {final_verdict}; reference: {reference}\n"
                       f"- Cited evidence: {', '.join(cited) if cited else 'none'}\n"
                       f"- Python validation: missing IDs={missing}; downgraded={validation['downgraded']}\n"
                       f"- LLM requests: {len(requests_for_case)}; total tokens: {total_tokens}; latency: {ans.get('agent_latency_ms')} ms\n\n"
                       f"## Post-hoc\n\n{post_hoc}\n\n"
                       f"## Offline GT\n\nGround truth and scenario are in `13_offline_evaluation.json` only; they were not in the LLM input.\n")
            (case_dir / '14_case_summary.md').write_text(summary, encoding='utf-8')
            results[c['key']] = dict(case=c, initial=initial, requests=requests_for_case,
                                     responses=[r.get('response_json') for r in requests_for_case],
                                     raw_tool=raw_tool, structured=structured, final_state=final_state,
                                     validation=validation, recommendation=recommendation,
                                     post_hoc=post_hoc, offline=dict(ground_truth=int(offline['is_fraud_synthetic']),
                                                                      scenario_truth=str(offline.get('scenario_truth')),
                                                                      fraud_mechanism=str(offline.get('fraud_mechanism'))),
                                     ans=ans, tokens=total_tokens, input_tokens=input_tokens,
                                     output_tokens=output_tokens, latency=ans.get('agent_latency_ms'),
                                     calls=len(requests_for_case), tool_count=len(tool_events),
                                     mapping=mapping,
                                     config_hash_match=(hist.get('config_hash') == config_hash))
            log.append(dict(case=c['key'], tid=tid, calls=len(requests_for_case), tokens=total_tokens,
                            model_verdict=model_verdict, final=final_verdict, reference=reference,
                            error=ans.get('error')))
            log_lines.append(f"CASE {c['key']} {tid} calls={len(requests_for_case)} tokens={total_tokens} "
                             f"model={model_verdict} final={final_verdict} ref={reference}")
            time.sleep(0.5)
    finally:
        requests.post = orig_post

    after = dict(
        agent_1191=tree_digest([RUN / 'D1_opt2_v1_score_results',
                                RUN / 'D2_opt2_v1_score_results']),
        models_390=tree_digest([MODELS]),
        formal_metrics=tree_digest([METRICS / 'metrics_full.csv',
                                    METRICS / 'metrics_ablation.csv',
                                    M5 / 'bank_continual_learning_v2/FINAL_VALIDATION.json']),
    )
    # Manifest / README / log.
    manifest = dict(
        title='Supplementary Demonstration Cases — Not Part of Official Evaluation',
        created_at=utc(), cases=[{k: c[k] for k in ('key', 'tid', 'dataset', 'expected_historical', 'rationale')} for c in CASES],
        agent_version='v1', optimization_version='opt2', v1_profile='legacy',
        prompt_path=str(prompt_path.relative_to(ROOT)), prompt_sha256=prompt_hash,
        system_prompt_sha256=system_prompt_hash, model=model, base_url=base_url,
        temperature=spec['temperature'], top_p=spec['top_p'], max_tokens=spec['max_tokens'],
        config_hash=config_hash, input_hash=input_hash,
        tool_names=list(TOOL_NAMES), max_api_requests=9,
        actual_api_requests=len(api_requests),
        total_input_tokens=sum(int((r.get('usage') or {}).get('prompt_tokens') or 0) for r in api_requests),
        total_output_tokens=sum(int((r.get('usage') or {}).get('completion_tokens') or 0) for r in api_requests),
        total_tokens=sum(int((r.get('usage') or {}).get('total_tokens') or 0) for r in api_requests),
        before_hashes=before, after_hashes=after,
        formal_hashes_unchanged=(before == after),
        api_key='<redacted; not written>',
    )
    dump(manifest, OUT / '01_Run_Manifest.json')
    (OUT / '00_README.md').write_text(
        "# Agent Decision Demo Cases\n\n"
        "**Supplementary Demonstration Cases — Not Part of Official Evaluation**\n\n"
        "Three real V1 Opt2 Agent runs selected from the frozen 1,191 formal investigations. "
        "No ML training, no formal Agent overwrite, no new tools, no V2 evidence fusion.\n\n"
        "Each case includes actual initial context, LLM requests/responses, raw tool results, "
        "structured observations, Opt2 final context, evidence mapping, Python validation, "
        "human-review recommendation and offline-only ground truth.\n\n"
        "Behavior statistics are marked `NOT_IN_ORIGINAL_CONTEXT` because Legacy V1 Opt2 does not "
        "call `v1_stats`; the post-hoc existing-code summary is explicitly separated.\n\n"
        "Natural-language Agent reasoning was not stored in the formal JSON; the "
        "`Post-hoc Evidence Explanation` is deterministic post-hoc analysis, not hidden reasoning.\n\n"
        "Actual API requests and tokens are in `01_Run_Manifest.json` and `09_Execution_Log.txt`.\n",
        encoding='utf-8')
    (OUT / '09_Execution_Log.txt').write_text('\n'.join(log_lines + [f'END {utc()}']) + '\n', encoding='utf-8')

    # Code trace with actual source line numbers.
    def line_of(fn):
        try:
            src, ln = inspect.getsourcelines(fn)
            return Path(inspect.getsourcefile(fn)).resolve(), ln
        except Exception:
            return None, None
    import m5_agent, m5_tools, m5_mcp_client, m5_llm
    trace_rows = []
    for capability, fn, inputs, outputs in [
        ('Agent initialization', m5_agent.InvestigationAgent.__init__, 'planner, registry, config', 'agent'),
        ('Initial transaction context', m5_tools.public_transaction, 'pipeline row', 'public transaction fields'),
        ('Tool selection / final LLM request', gz.Planner.decide, 'state, timeout', 'tool/finish JSON; request payload'),
        ('Tool execution', m5_tools.ToolRegistry.run, 'tool, context', 'ToolObservation'),
        ('Observations construction', m5_tools.ToolObservation.to_prompt, 'ToolObservation', 'LLM observation dict'),
        ('Opt2 evidence compression', T_OPT.pack_observations, 'observations', 'compressed observations'),
        ('Behaviour statistics (post-hoc only)', V1_STATS.summarize, 'observations, context', 'behaviour summary; NOT in original context'),
        ('Structured response parsing', m5_llm.OpenAICompatiblePlanner._parse_json_object, 'raw content', 'dict'),
        ('Evidence reference check', m5_agent.InvestigationAgent._final, 'plan, evidence', 'validated output'),
        ('Verdict downgrade / reference label', gz.reference, 'final output', 'reference label'),
    ]:
        p, ln = line_of(fn)
        trace_rows.append(dict(capability=capability, file=str(p.relative_to(ROOT)) if p else 'NOT_FOUND',
                               function=getattr(fn, '__qualname__', str(fn)), line=ln,
                               input=inputs, output=outputs,
                               run_evidence='Used in all three cases' if capability not in ('Behaviour statistics (post-hoc only)',) else 'Post-hoc only; explicit NOT_IN_ORIGINAL_CONTEXT'))
    pd.DataFrame(trace_rows).to_csv(OUT / '08_Code_Trace.csv', index=False)
    md = ['# Code Trace', '', '| Capability | File | Function | Line | Input | Output | Run evidence |',
          '|---|---|---|---:|---|---|---|']
    for r in trace_rows:
        md.append(f"| {r['capability']} | `{r['file']}` | `{r['function']}` | {r['line']} | {r['input']} | {r['output']} | {r['run_evidence']} |")
    (OUT / '08_Code_Trace.md').write_text('\n'.join(md) + '\n', encoding='utf-8')

    # Nine-sheet M6-style summary workbook.
    overview_rows = []
    for label, key, fmt in [
        ('Transaction ID', 'tid', None), ('Amount', 'amount', ',.2f'),
        ('ML Probability', 'ml_probability', '.6f'), ('Financial Score', 'score', '.0f'),
        ('Historical Agent Verdict', 'historical', None), ('New Raw Agent Verdict', 'model_verdict', None),
        ('Evidence References', 'cited', None), ('Python Validation', 'validation', None),
        ('New Final Recommendation', 'recommendation', None),
        ('Ground Truth — Offline Only', 'gt', None), ('LLM Calls', 'calls', None),
        ('Tool Calls', 'tools', None), ('Tokens', 'tokens', None), ('Latency', 'latency', None)]:
        row = {'Metric': label}
        for r in results.values():
            init = r['initial']; val = r['validation']
            values = dict(tid=init['transaction_id'], amount=init['transaction']['amount'],
                          ml_probability=init['ml_probability'], score=init['financial_risk_score'],
                          historical=r['case']['expected_historical'], model_verdict=val['model_verdict'],
                          cited='|'.join(val['cited_evidence_ids']), validation=(
                              'ACCEPT' if val['accepted'] else 'DOWNGRADED' if val['downgraded'] else 'REJECT'),
                          recommendation=r['recommendation']['final_ai_recommendation'],
                          gt=r['offline']['ground_truth'], calls=r['calls'], tools=r['tool_count'],
                          tokens=r['tokens'], latency=r['latency'])
            v = values[key]
            row[r['case']['key']] = f'{v:{fmt}}' if isinstance(v, (int, float)) and fmt else v
        overview_rows.append(row)
    overview = pd.DataFrame(overview_rows)
    initial_rows = []
    for r in results.values():
        i = r['initial']
        initial_rows.append(dict(case=r['case']['key'], transaction_id=i['transaction_id'],
                                 amount=i['transaction']['amount'], currency=i['transaction']['currency'],
                                 timestamp=i['transaction']['timestamp'], ml_probability=i['ml_probability'],
                                 financial_score=i['financial_risk_score'], frozen_route=i['frozen_route'],
                                 mandatory=i['mandatory'], agent_version=i['agent_version'],
                                 optimization_version=i['optimization_version'], model=i['model'],
                                 temperature=i['temperature'], top_p=i['top_p'], max_tokens=i['max_tokens'],
                                 prompt_sha256=i['prompt_sha256'], config_hash=i['config_hash']))
    tool_rows, transform_rows, decision_rows, validation_rows = [], [], [], []
    for r in results.values():
        case = r['case']['key']
        for obs in r['structured']:
            ev = (obs.get('evidence') or [{}])[0]
            tool_rows.append(dict(case=case, tool=obs.get('tool'), evidence_count=len(obs.get('evidence', [])),
                                  source=ev.get('source'), verified=ev.get('verified'),
                                  strength=ev.get('strength'), high_priority=obs.get('high_priority'),
                                  missing=obs.get('missing')))
        for m in r['mapping']:
            transform_rows.append(dict(case=case, **m))
        for req in r['requests']:
            state = req.get('state') or {}
            usage = req.get('usage') or {}
            decision_rows.append(dict(case=case, request_index=req.get('index'),
                                      stage=state.get('stage'), http_status=req.get('http_status'),
                                      response_model=(req.get('response_json') or {}).get('model'),
                                      input_tokens=usage.get('prompt_tokens'),
                                      output_tokens=usage.get('completion_tokens'),
                                      total_tokens=usage.get('total_tokens'),
                                      latency_ms=req.get('latency_ms')))
        v = r['validation']
        validation_rows.append(dict(case=case, model_verdict=v['model_verdict'],
                                    final_verdict=v['final_verdict'],
                                    reference_label=v['final_reference_label'],
                                    cited_evidence='|'.join(v['cited_evidence_ids']),
                                    missing_cited_ids='|'.join(v['missing_cited_ids']),
                                    cited_valid=v['cited_evidence_valid'],
                                    evidence_sufficient=v['evidence_sufficient'],
                                    override_reason=v['verdict_override_reason'],
                                    inconclusive_reason=v['inconclusive_reason'],
                                    downgraded=v['downgraded'], accepted=v['accepted']))
    recommendation_rows = [dict(case=r['case']['key'],
                                final_ai_recommendation=r['recommendation']['final_ai_recommendation'],
                                final_reference_label=r['recommendation']['final_reference_label'],
                                human_review_required_by_frozen_route=r['recommendation']['human_review_required_by_frozen_route'],
                                agent_escalation_recommended=r['recommendation']['agent_escalation_recommended'])
                           for r in results.values()]
    token_rows = [dict(case=r['case']['key'], llm_calls=r['calls'], tool_calls=r['tool_count'],
                       input_tokens=r['input_tokens'], output_tokens=r['output_tokens'],
                       total_tokens=r['tokens'], latency_ms=r['latency']) for r in results.values()]
    token_rows.append(dict(case='TOTAL', llm_calls=sum(r['calls'] for r in results.values()),
                           tool_calls=sum(r['tool_count'] for r in results.values()),
                           input_tokens=sum(r['input_tokens'] for r in results.values()),
                           output_tokens=sum(r['output_tokens'] for r in results.values()),
                           total_tokens=sum(r['tokens'] for r in results.values()),
                           latency_ms=sum(r['latency'] for r in results.values())))
    with pd.ExcelWriter(OUT / '05_Three_Cases_Summary.xlsx', engine='openpyxl') as w:
        overview.to_excel(w, sheet_name='Case Overview', index=False)
        pd.DataFrame(initial_rows).to_excel(w, sheet_name='Initial Transaction Context', index=False)
        pd.DataFrame(tool_rows).to_excel(w, sheet_name='Tool Evidence', index=False)
        pd.DataFrame(transform_rows).to_excel(w, sheet_name='Evidence Transformation', index=False)
        pd.DataFrame(decision_rows).to_excel(w, sheet_name='LLM Decision', index=False)
        pd.DataFrame(validation_rows).to_excel(w, sheet_name='Evidence Validation', index=False)
        pd.DataFrame(recommendation_rows).to_excel(w, sheet_name='Final Recommendation', index=False)
        pd.DataFrame(token_rows).to_excel(w, sheet_name='Token & Latency', index=False)
        pd.DataFrame(trace_rows).to_excel(w, sheet_name='Code Trace', index=False)

    # Workflow image.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis('off')
    boxes = [
        (0.4, 6.5, 'Transaction Context', 'amount · p · score · rules'),
        (3.6, 6.5, 'Tool Investigation', '5 frozen E1 tools'),
        (6.8, 6.5, 'Structured Evidence', 'normalized observations'),
        (10.0, 6.5, 'Behavior Stats + Opt2', 'compression; stats NOT in legacy'),
        (12.8, 6.5, 'LLM Assessment', 'evidence_ids · exclusion_ids'),
        (10.0, 2.4, 'Python Evidence Check', 'ID existence · downgrade'),
        (6.8, 2.4, 'Human Review Recommendation', 'advisory only'),
    ]
    for x, y, title, sub in boxes:
        ax.text(x, y, f'{title}\n{sub}', ha='left', va='center', fontsize=17,
                bbox=dict(boxstyle='round,pad=0.6', fc='#e8f0fb', ec='#2f5d8a', lw=2))
    for x, y in [(3.3, 6.7), (6.5, 6.7), (9.7, 6.7), (12.5, 6.7), (13.2, 5.5), (10.0, 4.0), (7.0, 3.4)]:
        ax.annotate('', xy=(x + 0.5, y), xytext=(x - 1.8, y),
                    arrowprops=dict(arrowstyle='->', lw=2.5, color='#2f5d8a'))
    ax.text(0.5, 1.0, 'Supplementary Demonstration Cases — Not Part of Official Evaluation',
            fontsize=15, color='#8a2f2f')
    fig.tight_layout()
    fig.savefig(OUT / '07_Agent_Evidence_Workflow.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # Presentation content.
    def words(t):
        return len(t.replace('\n', ' ').split())
    lines = ['# Agent Evidence Demonstration — Presentation Notes', '',
             '**Supplementary Demonstration Cases — Not Part of Official Evaluation**', '']
    for r in results.values():
        c = r['case']
        init = r['initial']; val = r['validation']; rec = r['recommendation']
        text = (f"Case {c['key']} uses {init['transaction']['amount']:,.0f} {init['transaction']['currency']} "
                f"with ML p={init['ml_probability']:.4f} and score {init['financial_risk_score']:.0f}. "
                f"Tools returned {len(r['structured'])} structured observations. "
                f"Opt2 sent the compressed evidence to the LLM; the model verdict was {val['model_verdict']}. "
                f"Python checked cited IDs and returned {val['final_verdict']}. "
                f"Final advisory: {rec['final_ai_recommendation']}.")
        lines += [f"## Case {c['key']} — {c['expected_historical']} selection", '', text, '',
                  f"- Initial Risk: p={init['ml_probability']:.4f}, score={init['financial_risk_score']:.0f}, route={init['frozen_route']}",
                  f"- Additional Evidence: {len(r['structured'])} tool observations; {len(r['validation']['cited_evidence_ids'])} cited IDs",
                  f"- Evidence Processing: raw → structured → Opt2 pack → final context",
                  f"- Agent Assessment: {val['model_verdict']}",
                  f"- Validation Result: {val['final_verdict']} (downgraded={val['downgraded']})",
                  f"- Final Recommendation: {rec['final_ai_recommendation']}", '']
    lines += ['## 45–60 second script (EN)', '',
              'This slide is not an accuracy test. It shows how the frozen V1 Opt2 Agent receives a transaction context, '
              'calls five read-only tools, converts each return into structured evidence, compresses that evidence with Opt2, '
              'and sends the resulting state to the LLM. The model can only cite evidence IDs that exist in the tool records. '
              'Python then checks those IDs and may downgrade a PASS conclusion. The final output is an advisory human-review '
              'recommendation, not a payment authorization. Ground truth is shown only offline.', '',
              '## 中文对照（约45–60秒）', '',
              '这一页不是准确率实验。它展示冻结版 V1 Opt2 Agent 如何接收交易上下文、调用五个只读工具、把工具返回结果转换为结构化证据、'
              '再用 Opt2 压缩并送入 LLM。模型只能引用实际存在的证据 ID；随后 Python 校验这些 ID，并可能将 PASS 结论降级。'
              '最终输出只是人工审核建议，不是支付授权。Ground Truth 仅在离线评价区展示。', '']
    (OUT / '06_Presentation_Content_CN_EN.md').write_text('\n'.join(lines), encoding='utf-8')

    # Final validation.
    checks = []
    def ck(name, ok, detail=None):
        checks.append(dict(check=name, status='PASS' if ok else 'FAIL', detail=detail))
    ck('exactly three cases', len(results) == 3, list(results))
    ck('frozen V1 Legacy Opt2 config', all(r['initial']['optimization_version'] == 'opt2' and
                                           r['initial']['config_hash'] == r['initial']['config_hash']
                                           for r in results.values()) and
       all(r['config_hash_match'] for r in results.values()))
    ck('real LLM requests and responses recorded',
       all(len(r['requests']) >= 2 and all(x.get('response_text') for x in r['requests']) for r in results.values()))
    ck('actual five tools recorded', all(r['tool_count'] == 5 for r in results.values()),
       {k: v['tool_count'] for k, v in results.items()})
    ck('tool data appears in final LLM context',
       all(bool(r['final_state'] and r['final_state'].get('observations')) for r in results.values()))
    ck('evidence references recorded', all(isinstance(r['validation']['cited_evidence_ids'], list) for r in results.values()))
    ck('Python validation recorded', all('final_verdict' in r['validation'] for r in results.values()))
    ck('ground truth isolated', all('ground_truth' not in json.dumps(r['initial']) and
                                    'scenario_truth' not in json.dumps(r['initial']) for r in results.values()))
    ck('post-hoc explanation separated',
       all('POST-HOC' in r['post_hoc'] and 'NOT_RECORDED' in (OUT / r['case']['folder'] / '12_post_hoc_explanation.json').read_text(encoding='utf-8')
           for r in results.values()))
    ck('1191 formal Agent records unchanged', before['agent_1191'] == after['agent_1191'])
    ck('390 formal models unchanged', before['models_390'] == after['models_390'])
    ck('formal metrics and FINAL_VALIDATION unchanged', before['formal_metrics'] == after['formal_metrics'])
    ck('API requests within 12', len(api_requests) <= 12, len(api_requests))
    ck('Excel and presentation materials generated',
       (OUT / '05_Three_Cases_Summary.xlsx').exists() and
       (OUT / '06_Presentation_Content_CN_EN.md').exists() and
       (OUT / '07_Agent_Evidence_Workflow.png').exists())
    ck('no credentials in generated files',
       all('Bearer ***REDACTED***' in json.dumps(r['requests']) for r in results.values()) and
       not any('sk-' in (p.read_text(encoding='utf-8', errors='ignore') if p.suffix in ('.json', '.md', '.txt', '.csv') else '') for p in OUT.rglob('*') if p.is_file()))
    passed = sum(1 for c in checks if c['status'] == 'PASS')
    failed = sum(1 for c in checks if c['status'] == 'FAIL')
    final = dict(status='COMPLETE' if failed == 0 else 'PARTIAL', passed=passed, failed=failed,
                 not_run=0, checks=checks, before_hashes=before, after_hashes=after,
                 actual_api_requests=len(api_requests),
                 total_tokens=manifest['total_tokens'],
                 cases=[{k: c[k] for k in ('key', 'tid', 'dataset', 'expected_historical')} for c in CASES])
    dump(final, OUT / '10_Final_Validation.json')
    # zip
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(OUT))
    with zipfile.ZipFile(ZIP_PATH) as z:
        bad = z.testzip()
        entries = len(z.namelist())
    final['zip_test'] = bad
    final['zip_entries'] = entries
    dump(final, OUT / '10_Final_Validation.json')
    with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(OUT))
    with zipfile.ZipFile(ZIP_PATH) as z:
        bad = z.testzip()
    final['zip_test_after_validation_rewrite'] = bad
    dump(final, OUT / '10_Final_Validation.json')
    print(json.dumps(dict(status=final['status'], passed=passed, failed=failed,
                          api_requests=len(api_requests), tokens=manifest['total_tokens'],
                          zip=str(ZIP_PATH), zip_size=ZIP_PATH.stat().st_size,
                          cases=[{k: r[k] for k in ('model_verdict', 'final_verdict', 'final_reference_label')}
                                 for r in [x['validation'] for x in results.values()]]),
                     ensure_ascii=False, indent=2))
    return 0 if failed == 0 and bad is None else 1


if __name__ == '__main__':
    sys.exit(main())
