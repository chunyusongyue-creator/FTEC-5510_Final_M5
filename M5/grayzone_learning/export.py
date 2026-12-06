"""Export the researcher audit workbook and the two label-free human review forms.

The audit workbook contains ground truth and is for evaluation only. It is never an
agent input; the agent only ever sees data/<dataset>/agent.jsonl.
"""
from common import *
import csv
import random
import re
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from runner import records, labels, VERSIONS, check_freeze, guard_keys
from runner import metrics as runner_metrics
from runner import batch_root
from batch_paths import (batch_metrics, batch_records, discover_batches, frozen_batch,
                         has_batch, label as batch_label)

BATCH = frozen_batch()          # the frozen experiment batch shown as primary everywhere

RESULTS.mkdir(parents=True, exist_ok=True)
CORE_FIELDS = ('transaction_id', 'account_id_hash', 'beneficiary_id_hash', 'device_id_hash',
               'event_time_utc', 'decision_time_utc', 'amount', 'currency')
VERDICT_DESC = {
    'v0': 'Original frozen M5 agent, unmodified prompt/tools/schema',
    'v1': 'Observation-first policy: own-baseline comparison, one-anomaly-is-not-fraud, batched tools',
    'v2': 'V1 + adversarial both-sided check, mandatory counter-evidence and compact targeted tool choice',
}


def cell(v):
    if isinstance(v, (dict, list, tuple)):
        v = json.dumps(v, ensure_ascii=False, default=str)
    if isinstance(v, str):
        if v.startswith(('=', '+', '-', '@')):
            v = "'" + v
        if len(v) > 32000:
            v = v[:31800] + '鈥?[full content in JSON trace]'
    return v


def sheet(wb, title, headers, rows):
    w = wb.create_sheet(title)
    w.append(headers)
    for r in rows:
        w.append([cell(r.get(k)) for k in headers])
    w.freeze_panes = 'C2'
    w.auto_filter.ref = w.dimensions
    w.row_dimensions[1].height = 32
    for c in w[1]:
        c.fill = PatternFill('solid', fgColor='17365D')
        c.font = Font(bold=True, color='FFFFFF')
        c.alignment = Alignment(wrap_text=True, vertical='center')
    for j, h in enumerate(headers, 1):
        long = any(t in h.lower() for t in ['evidence', 'reason', 'history', 'contribution',
                                            'trace', 'summary', 'rule_hits', 'missing',
                                            'interaction', 'analysis', 'diagnosis', 'notes'])
        width = 56 if long else 40 if 'transaction_id' in h else min(30, max(14, len(h) + 2))
        w.column_dimensions[get_column_letter(j)].width = width
        for r in range(2, w.max_row + 1):
            c = w.cell(r, j)
            c.alignment = Alignment(vertical='top', wrap_text=long)
            if r % 2 == 0:
                c.fill = PatternFill('solid', fgColor='F0F5FA')
            if h in ('p_b', 'raw_probability', 't_low', 't_high', 'distance_to_low', 'confidence'):
                c.number_format = '0.0000000000'
            if h in ('overall_accuracy', 'conditional_accuracy', 'decisive_coverage',
                     'fraud_recall', 'fpr', 'precision', 'f1', 'gray_rate', 'specificity'):
                c.number_format = '0.00%'
            if h.endswith('_correctness'):
                if c.value == 'CORRECT':
                    c.fill = PatternFill('solid', fgColor='D8EDE1')
                elif c.value == 'WRONG':
                    c.fill = PatternFill('solid', fgColor='FCE0DF')
                elif c.value == 'UNCERTAIN':
                    c.fill = PatternFill('solid', fgColor='FFF2CD')
    return w


def label_map(dataset):
    """Read the sealed evaluation labels directly (they exist only after the freeze gate opened)."""
    p = dataset_dir(dataset) / 'eval/labels.csv'
    if not p.exists():
        return {}
    with p.open(encoding='utf-8') as f:
        return {r['transaction_id']: int(r['is_fraud_synthetic']) for r in csv.DictReader(f)}


def error_diagnosis(r, q, y):
    """Deterministic, traceable diagnosis text; no ground truth enters any agent input."""
    a = (q or {}).get('agent', {})
    gt = 'FRAUD' if y else 'NORMAL'
    ref = r.get('reference')
    win = r.get('txn_count_window')
    same = r.get('same_payee_count_window')
    p = r.get('p_b')
    burst = (win or 0) >= 3 and (same or 0) >= 3
    if a.get('error'):
        e = str(a['error'])
        if 'Timeout' in e:
            return ('HARNESS/LATENCY: the frozen 20s per-transaction budget expired before a final answer; '
                    'no agent verdict exists, so the case is counted as abstention, not as a judgement error.')
        if 'Corrupt response body' in e:
            return ('HARNESS/TRANSPORT: the HTTP body was cut before valid JSON could be parsed; retried at the '
                    'transport layer, no verdict exists. Counted as abstention.')
        if 'hallucinated evidence' in e:
            return ('AGENT PROTOCOL: the final answer cited an evidence id that was never observed and was '
                    'rejected by the citation guard; counted as abstention.')
        if 'truncated by max_tokens' in e:
            return ('HARNESS/OUTPUT CAP: the answer exceeded the max_tokens cap and was unparseable; counted as '
                    'abstention.')
        return f'HARNESS: {e[:160]}'
    if ref == 'UNCERTAIN':
        return ('ABSTENTION: the agent declined to give a decisive advisory although cited evidence existed '
                f'(model verdict={a.get("model_verdict")}, override={a.get("verdict_override_reason")}).')
    if ref == gt:
        return 'CORRECT'
    if gt == 'NORMAL':
        return ('FALSE POSITIVE: declined a normal payment. Window had %s payment(s) with same-payee '
                'concentration %s (burst pattern present=%s) and calibrated p_b=%.3f. Root cause class: %s.'
                % (win, same, burst, p, 'over-weighted burst/velocity' if burst else
                   'treated one anomaly (new payee / amount vs median / partial name match) as fraud'))
    return ('FALSE NEGATIVE: passed a fraudulent payment. p_b=%.3f, window payments=%s, same-payee '
            'concentration=%s. Root cause class: %s.' % (p, win, same,
            'missed an orchestrated-outflow pattern' if burst else
            'low-salience single-payment fraud with no visible burst'))


def joined(dataset, include_gt=False):
    root = dataset_dir(dataset)
    if not (root / 'gray.jsonl').exists():
        return []
    history = {r['transaction_id']: r['tools'] for r in read_jsonl(root / 'history.jsonl')}
    y = label_map(dataset) if include_gt else {}
    versions = {v: {r['transaction_id']: r for r in records(dataset, v, BATCH)} for v in VERSIONS}
    out = []
    for g in read_jsonl(root / 'gray.jsonl'):
        tid = g['transaction_id']
        r = dict(g)
        r['history_tools_available'] = len(history.get(tid, []))
        r['history_source'] = 'MCP E1 synthetic history at the decision cutoff (not real bank evidence)'
        r['history_trace_file'] = f'data/{dataset}/history.jsonl'
        r['not_forced_review_because'] = ('no account block / sanctions / confirmed-fraud-list hit, no missing '
                                          'key field, not cold start, rule score below the frozen 30-point '
                                          'threshold')
        r['in_gray_zone_because'] = (f"frozen router reached REVIEW_AGENT: calibrated p_b={g['p_b']:.6f} is "
                                     f"inside [T_low={g['t_low']}, T_high={g['t_high']}] and no forced-review "
                                     'condition applied')
        if include_gt:
            r['ground_truth'] = 'FRAUD' if y[tid] else 'NORMAL'
        for v, rr in versions.items():
            q = rr.get(tid)
            a = q['agent'] if q else {}
            ref = q['reference_label'] if q else None
            r.update({
                f'{v}_reference': ref,
                f'{v}_raw_verdict': a.get('model_verdict'),
                f'{v}_validated_verdict': a.get('verdict'),
                f'{v}_confidence': a.get('confidence'),
                f'{v}_evidence_strength': a.get('strength'),
                f'{v}_supporting_evidence': a.get('cited_evidence_ids'),
                f'{v}_counter_evidence_ids': (q or {}).get('advisory_details', {}).get('counter_evidence_ids'),
                f'{v}_missing_information': (q or {}).get('advisory_details', {}).get('missing_information') or a.get('missing_fields'),
                f'{v}_risk_summary': (q or {}).get('advisory_details', {}).get('risk_summary'),
                f'{v}_tools_called': a.get('tool_calls'),
                f'{v}_tool_calls': len(a.get('tool_calls') or []),
                f'{v}_llm_calls': a.get('model_calls'),
                f'{v}_latency_ms': a.get('agent_latency_ms'),
                f'{v}_failure_reason': a.get('error'),
                f'{v}_fusion_decision': (q or {}).get('formal_decision', {}).get('decision_state'),
                f'{v}_status': ('PROVIDER_OUTAGE_NO_CREDIT'
                                if OUTAGE_RE.search(str(a.get('error', ''))) else
                                'REAL_LLM_RECORDED' if q else 'NOT_RUN'),
                f'{v}_trace_file': f'runs/{dataset}/{v}/rows/{tid}.json' if q else None,
            })
            if include_gt:
                r[f'{v}_correctness'] = ('NOT_RUN' if not q else
                                         'UNCERTAIN' if ref == 'UNCERTAIN' else
                                         'CORRECT' if ref == r['ground_truth'] else 'WRONG')
        r.update(human_only_label=None, ai_assisted_human_label=None, review_status='PENDING_HUMAN')
        out.append(r)
    return out

def human_forms(datasets):
    # The AI arm shows the registered human-assistance candidate (V1) where it has a prediction,
    # otherwise the formal candidate (V0). Which version supplied each advisory is recorded.
    frozen = read_json(RUNS / 'freeze.json') if (RUNS / 'freeze.json').exists() else None
    aux = read_json(RUNS / 'freeze_v1_advisor.json') if (RUNS / 'freeze_v1_advisor.json').exists() else None

    def advisory_source(dataset):
        order = (['v1', 'v0'] if aux else
                 [frozen['best'], 'v0'] if frozen else ['v0'])
        merged = {}
        for v in order:
            for r in records(dataset, v, BATCH):
                merged.setdefault(r['transaction_id'], r)
        return merged
    hcols = ['dataset', 'transaction_id', 'account_id_hash', 'beneficiary_id_hash', 'device_id_hash',
             'decision_time_utc', 'amount', 'currency', 'total_score', 'p_b', 't_low', 't_high',
             'route_reason', 'grayzone_reason', 'rule_hits', 'observed_history']
    for mode, filename in [('HUMAN_ONLY', 'Human_Only_Review.xlsx'),
                           ('AI_ASSISTED', 'AI_Assisted_Human_Review.xlsx')]:
        wb = Workbook()
        wb.remove(wb.active)
        intro = [
            {'item': 'Purpose', 'value': 'Blind review. Give FRAUD, NORMAL or UNCERTAIN per transaction. Do not consult the researcher audit workbook.'},
            {'item': 'Status', 'value': 'PENDING real human participation. No human label has been generated or simulated.'},
            {'item': 'Data access', 'value': 'Both arms see the same transaction fields, rule score, calibrated probability and all five E1 history tool outputs.'},
            {'item': 'AI arm', 'value': 'The AI-assisted arm additionally shows the frozen best agent advisory (label, cited evidence, counter-evidence, summary). The advisory is not a payment decision.'},
            {'item': 'Assignment', 'value': 'Identical transaction ids in both arms, randomised order, different reviewer per transaction, counterbalanced across reviewers.'},
            {'item': 'Ground truth', 'value': 'Absent by construction. Ground truth exists only in GrayZone_Full_Evaluation.xlsx, which reviewers must not see.'},
            {'item': 'Safety', 'value': 'An advisory never authorises approving or declining a payment, and never replaces M4 policy.'},
        ]
        sheet(wb, 'Instructions', ['item', 'value'], intro)
        for d in datasets:
            root = dataset_dir(d)
            rows = read_jsonl(root / 'gray.jsonl')
            hist = {r['transaction_id']: r['tools'] for r in read_jsonl(root / 'history.jsonl')}
            pred = advisory_source(d)
            out_rows = []
            for g in rows:
                tid = g['transaction_id']
                r = {k: g.get(k) for k in hcols if k != 'observed_history'}
                r['observed_history'] = [{'tool': v['tool'], 'data': v['data']} for v in hist.get(tid, [])]
                for k in OBSERVED_FIELDS:
                    r[k] = g.get(k)
                if mode == 'AI_ASSISTED':
                    q = pred.get(tid)
                    r.update(agent_reference=q['reference_label'] if q else None,
                             agent_raw_verdict=(q or {}).get('agent', {}).get('model_verdict'),
                             agent_evidence=(q or {}).get('agent', {}).get('cited_evidence_ids'),
                             agent_counter_evidence=(q or {}).get('advisory_details', {}).get('counter_evidence_ids'),
                             agent_risk_summary=(q or {}).get('advisory_details', {}).get('risk_summary'),
                             agent_advisory_version=q.get('version') if q else None,
                             agent_advisory_status='AVAILABLE' if q else 'PENDING_FROZEN_AGENT')
                r.update(review_mode=mode, reviewer_id=None, final_human_label=None, human_confidence=None,
                         review_duration_ms=None, reviewer_reasoning=None, review_status='PENDING')
                guard_keys(r)
                out_rows.append(r)
            random.Random(20261204 + (1 if mode == 'AI_ASSISTED' else 0)).shuffle(out_rows)
            headers = list(out_rows[0]) if out_rows else hcols
            w = sheet(wb, d, headers, out_rows)
            if out_rows:
                col = get_column_letter(headers.index('final_human_label') + 1)
                dv = DataValidation(type='list', formula1='"FRAUD,NORMAL,UNCERTAIN"', allow_blank=True)
                dv.errorTitle = 'Invalid label'
                dv.error = 'Select FRAUD, NORMAL or UNCERTAIN'
                dv.showErrorMessage = True
                w.add_data_validation(dv)
                dv.add(f'{col}2:{col}{w.max_row}')
        wb.save(RESULTS / filename)


def metrics_of(dataset, version):
    p = batch_root(BATCH) / dataset / version / 'metrics.json'
    if not p.exists():
        return {}
    m = read_json(p)
    return m.get('reference_label', {})


def split_metrics(dataset, version):
    """primary / after-retest / valid-only metric bundles written by evaluation.py."""
    out = {}
    for key, name in (('primary', 'metrics_primary.json'),
                      ('after_retest', 'metrics_after_retest.json'),
                      ('valid_llm_only', 'metrics_valid_llm_only.json')):
        p = batch_root(BATCH) / dataset / version / name
        out[key] = read_json(p) if p.exists() else {}
    return out


def failure_rows(dataset):
    p = DOCS / 'failure_audit.csv'
    if not p.exists():
        return []
    with p.open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if r['dataset'] == dataset]


def retest_rows(dataset):
    out = []
    for v in VERSIONS:
        for p in sorted((batch_root(BATCH) / dataset / v / 'retest' / 'rows').glob('*.json')):
            r = read_json(p)
            sel = r.get('selected_attempt')
            chosen = next((a for a in r['attempts'] if a['attempt'] == sel), None) if sel else None
            out.append(dict(dataset=dataset, version=v, transaction_id=r['transaction_id'],
                            original_category=r.get('original_category'),
                            original_error=r.get('original_error'),
                            attempts=len(r['attempts']), outcome=r.get('outcome'),
                            selected_attempt=sel,
                            selected_label=(chosen or {}).get('reference_label'),
                            selection_reason=r.get('selection_reason'),
                            protocol=r.get('protocol'),
                            attempt_log=[dict(attempt=a.get('attempt'),
                                              label=a.get('reference_label'),
                                              error=str(a.get('error'))[:160],
                                              model_calls=a.get('model_calls'),
                                              latency_ms=a.get('latency_ms'))
                                         for a in r['attempts']]))
    return out


OUTAGE_RE = re.compile(r'HTTP (401|402|403)')


def outage_versions(dataset):
    """Versions whose rows include provider-side rejections (never reached the model)."""
    out = {}
    for v in VERSIONS:
        rows = records(dataset, v, BATCH)
        hit = [r['transaction_id'] for r in rows
               if OUTAGE_RE.search(str(r['agent'].get('error', '')))]
        if hit:
            out[v] = hit
    return out


def segment_metrics(dataset, version, exclude):
    """Recompute metrics with the provider-outage rows removed, for transparent reporting."""
    if not exclude:
        return None
    y = {k: v for k, v in labels(dataset).items() if k not in set(exclude)}
    pred = {r['transaction_id']: r['reference_label'] for r in records(dataset, version, BATCH)
            if r['transaction_id'] not in set(exclude)}
    return runner_metrics(y, pred)


def export():
    wb = Workbook()
    wb.remove(wb.active)
    prepared = [d for d in DATASETS if (dataset_dir(d) / 'summary.json').exists()]
    summaries, full, details = [], {}, []
    outage_map = {d: outage_versions(d) for d in prepared}
    for d in DATASETS:
        root = dataset_dir(d)
        if d not in prepared:
            summaries.append(dict(dataset=d, status='NOT_GENERATED_UNTIL_FREEZE', notes='Independent set sealed; not generated or evaluated.'))
            continue
        s = read_json(root / 'summary.json')
        have_gt = (root / 'eval/labels.csv').exists() and (d == 'dataset1' or (RUNS / 'freeze.json').exists())
        full[d] = joined(d, have_gt)
        details.extend(read_jsonl(root / 'rules.jsonl'))
        ran = False
        for v in VERSIONS:
            mp = batch_root(BATCH) / d / v / 'metrics.json'
            man_p = batch_root(BATCH) / d / v / 'manifest.json'
            if not man_p.exists():
                continue
            ran = True
            if mp.exists():
                m = read_json(mp)
            else:                              # batch measured through evaluation.py only
                m = dict(reference_label={}, latency_ms={}, llm_calls=0, tool_calls=0,
                         failure_count=0, usage={}, cost_note='not aggregated')
            ref = m.get('reference_label') or {}
            out_ids = outage_map.get(d, {}).get(v, [])
            seg = segment_metrics(d, v, out_ids) or {}
            sp = split_metrics(d, v)
            prim, after, validm = sp['primary'], sp['after_retest'], sp['valid_llm_only']
            head = after or prim          # final numbers: technical failures settled by the retest
            summaries.append(dict(
                dataset=d, status='REAL_LLM_EVALUATED', seed=s['seed'], total=s['total'],
                pass_count=s['routes'].get('PASS', 0), review_human=s['routes'].get('REVIEW_HUMAN', 0),
                gray_count=s['gray_count'], gray_rate=s['gray_count'] / s['total'],
                fraud=s.get('fraud'), normal=s.get('normal'), agent_version=v,
                n_evaluated=head.get('n') or ref.get('n'), overall_accuracy=head.get('overall_accuracy'),
                conditional_accuracy=head.get('conditional_accuracy'),
                decisive_coverage=head.get('decisive_coverage'), fraud_recall=head.get('fraud_recall'),
                fpr=head.get('fpr'), precision=head.get('precision'), f1=head.get('f1'),
                balanced_accuracy=head.get('balanced_accuracy'),
                uncertain_rate=head.get('uncertain_rate'),
                accuracy_ci=head.get('bootstrap95') or [round(x, 4) for x in ref.get('accuracy_wilson95', [])],
                mean_latency_ms=round(m['latency_ms'].get('mean', 0), 1) if m.get('latency_ms') else None,
                p95_latency_ms=m.get('latency_ms', {}).get('p95'), p99_latency_ms=m.get('latency_ms', {}).get('p99'),
                llm_calls=m.get('llm_calls'), tool_calls=m.get('tool_calls'),
                failures=m.get('failure_count'),
                llm_failure_rate=head.get('execution_failure_rate'),
                retest_applied=after.get('retest_applied'),
                retest_still_failed=after.get('retest_still_failed'),
                first_pass_overall=prim.get('overall_accuracy'),
                first_pass_recall=prim.get('fraud_recall'),
                first_pass_fpr=prim.get('fpr'),
                prompt_tokens=m.get('usage', {}).get('prompt_tokens'),
                completion_tokens=m.get('usage', {}).get('completion_tokens'),
                cost_usd=None, cost_note=m.get('cost_note'),
                m1_version=M1_DATASET_VERSION, m3_version=MODEL_VERSION, t_low=T_LOW, t_high=T_HIGH,
                llm_model=read_json(batch_root(BATCH) / d / v / 'manifest.json')['spec']['model'],
                provider_outage_rows=len(out_ids),
                valid_llm_only_n=validm.get('n'),
                valid_llm_only_accuracy=validm.get('overall_accuracy'),
                valid_llm_only_recall=validm.get('fraud_recall'),
                notes=('E1-only advisory; not a formal payment decision. Primary numbers keep every '
                       'failure and abstention in the denominator.'
                       + (' Provider-side credit exhaustion removed %d case(s) from this run; they are shown '
                          'in the headline denominator as abstentions and excluded from the valid-LLM-only '
                          'columns.' % len(out_ids) if out_ids else ''))))
        if not ran:
            summaries.append(dict(dataset=d, status='BLOCKED_NO_API_CREDIT', seed=s['seed'], total=s['total'],
                                  gray_count=s['gray_count'], fraud=s.get('fraud'), normal=s.get('normal'),
                                  notes=('Grey zone extracted and MCP history verified offline, but no frozen-agent '
                                         'prediction could be produced: the configured DeepSeek key returns '
                                         'HTTP 402 Insufficient Balance. Ground truth stays sealed.')))

    sheet(wb, 'Summary', ['dataset', 'status', 'seed', 'total', 'pass_count', 'review_human', 'gray_count',
                          'gray_rate', 'fraud', 'normal', 'agent_version', 'n_evaluated',
                          'overall_accuracy', 'conditional_accuracy', 'decisive_coverage', 'fraud_recall',
                          'fpr', 'precision', 'f1', 'balanced_accuracy', 'uncertain_rate', 'accuracy_ci',
                          'mean_latency_ms', 'p95_latency_ms',
                          'p99_latency_ms', 'llm_calls', 'tool_calls', 'failures', 'llm_failure_rate',
                          'retest_applied', 'retest_still_failed', 'first_pass_overall',
                          'first_pass_recall', 'first_pass_fpr',
                          'prompt_tokens', 'completion_tokens', 'cost_usd', 'cost_note', 'm1_version',
                          'm3_version', 't_low', 't_high', 'llm_model', 'provider_outage_rows',
                          'valid_llm_only_n', 'valid_llm_only_accuracy', 'valid_llm_only_recall', 'notes'], summaries)

    base_headers = CORE_FIELDS + (
        'ground_truth', 'total_score', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8',
        'interaction_bonus', 'interaction_ids', 'rule_hits', 'rule_action', 'missing_reasons',
        'hard_control_hits', 'raw_probability', 'p_b', 't_low', 't_high', 'distance_to_low',
        'initial_state', 'route_step', 'route_reason', 'grayzone_reason', 'not_forced_review_because',
        'in_gray_zone_because', 'top_raw_logit_contributions', 'history_tools_available',
        'history_source', 'history_trace_file')
    agent_headers = []
    for v in VERSIONS:
        agent_headers += [f'{v}_reference', f'{v}_raw_verdict', f'{v}_validated_verdict', f'{v}_confidence',
                          f'{v}_evidence_strength', f'{v}_supporting_evidence', f'{v}_counter_evidence_ids',
                          f'{v}_missing_information', f'{v}_risk_summary', f'{v}_tools_called',
                          f'{v}_tool_calls', f'{v}_llm_calls', f'{v}_latency_ms', f'{v}_failure_reason',
                          f'{v}_fusion_decision', f'{v}_status', f'{v}_trace_file', f'{v}_correctness']
    for d, title in (('dataset1', 'Dataset1_GrayZone'), ('dataset2', 'Dataset2_GrayZone')):
        sheet(wb, title, base_headers + tuple(agent_headers) + ('human_only_label', 'ai_assisted_human_label',
                                                               'review_status'), full.get(d, []))
    sheet(wb, 'Rule_Score_Detail', ['dataset', 'transaction_id', 'rule_id', 'score', 'severity',
                                    'parameter_version', 'evidence', 'scene_cap', 'interaction_bonus',
                                    'total_score', 'source'], details)

    # Failure taxonomy: every technical failure AND every legitimate abstention, kept separate.
    audit = []
    for d in prepared:
        audit.extend(failure_rows(d))
    sheet(wb, 'Failure_Audit', ['dataset', 'transaction_id', 'version', 'ground_truth', 'category',
                               'technical_failure', 'retest_allowed', 'reached_model', 'has_conclusion',
                               'recorded_verdict', 'error_text', 'model_calls', 'tool_calls',
                               'latency_ms', 'finalize_outcome', 'p_b', 'route_reason', 'rationale'],
          audit)
    rt = []
    for d in prepared:
        rt.extend(retest_rows(d))
    sheet(wb, 'Retest_Log', ['dataset', 'version', 'transaction_id', 'original_category',
                             'original_error', 'attempts', 'outcome', 'selected_attempt',
                             'selected_label', 'selection_reason', 'protocol', 'attempt_log'], rt)

    rows = []
    best = read_json(RUNS / 'freeze.json')['best'] if (RUNS / 'freeze.json').exists() else None
    decisions = {d: read_json(batch_root(BATCH) / d / 'selection_decision.json')
                 for d in prepared if (batch_root(BATCH) / d / 'selection_decision.json').exists()}
    aux = read_json(RUNS / 'freeze_v1_advisor.json') if (RUNS / 'freeze_v1_advisor.json').exists() else {}
    for d in prepared:
        v0 = metrics_of(d, 'v0')
        dec = decisions.get(d, {})
        for v in VERSIONS:
            m = metrics_of(d, v)
            if not m:
                continue
            sp = split_metrics(d, v)
            prim, after = sp['primary'] or m, sp['after_retest']
            rows.append(dict(
                dataset=d, version=v, status='REAL_LLM_EVALUATED', n=prim['n'],
                prompt_policy=VERDICT_DESC.get(v), skills='none implemented; policy carried in the prompt file',
                investigation_strategy=('single batched call of all five E1 tools then finish' if v == 'v0'
                                        else 'own-baseline comparison, at most three targeted tools in one call'
                                        if v == 'v1' else 'targeted three-tool call, both-sided test, mandatory counter-evidence'),
                tool_permissions='five E1 history tools only; verification tools not enabled',
                llm_config=read_json(batch_root(BATCH) / d / v / 'manifest.json')['spec'],
                budget='max_steps=3, max_tool_calls=5, max_llm_calls=5, latency_budget_ms=20000 (identical for all versions)',
                overall_accuracy=prim['overall_accuracy'], conditional_accuracy=prim['conditional_accuracy'],
                decisive_coverage=prim['decisive_coverage'], fraud_recall=prim['fraud_recall'],
                fpr=prim['fpr'], precision=prim['precision'], f1=prim['f1'],
                balanced_accuracy=prim.get('balanced_accuracy'),
                uncertain_rate=prim.get('uncertain_rate'),
                execution_failure_rate=prim.get('execution_failure_rate'),
                retest_applied=after.get('retest_applied'),
                after_retest_accuracy=after.get('overall_accuracy'),
                after_retest_recall=after.get('fraud_recall'),
                after_retest_fpr=after.get('fpr'),
                delta_vs_v0_accuracy=(None if not v0 or v == 'v0' else round(prim['overall_accuracy'] - v0['overall_accuracy'], 4)),
                delta_vs_v0_recall=(None if not v0 or v == 'v0' else round((prim['fraud_recall'] or 0) - (v0['fraud_recall'] or 0), 4)),
                delta_vs_v0_fpr=(None if not v0 or v == 'v0' else round((prim['fpr'] or 0) - (v0['fpr'] or 0), 4)),
                advisory_flag_count=(prim.get('tp', 0) + prim.get('fp', 0)),
                false_alarm_per_100_reviews=(round(100 * prim['fp'] / (prim['tp'] + prim['fp']), 2)
                                             if (prim.get('tp', 0) + prim.get('fp', 0)) else None),
                missed_fraud_count=prim.get('fn_including_uncertain'),
                selection_status=('formal candidate under the pre-registered rule' if dec.get('best') == v else
                                  'eligible' if v in (dec.get('eligible') or []) else 'not eligible (recall or FPR worse than V0)'),
                auxiliary_candidate=(v == 'v1' and bool(aux)),
                frozen_best=(v == best),
                notes=('Primary metrics keep every failure and abstention in the denominator; '
                       'after-retest columns replace retested technical failures only.')))
    sheet(wb, 'Agent_Version_Comparison', ['dataset', 'version', 'status', 'n', 'prompt_policy', 'skills',
                                           'investigation_strategy', 'tool_permissions', 'llm_config', 'budget',
                                           'overall_accuracy', 'conditional_accuracy', 'decisive_coverage',
                                           'fraud_recall', 'fpr', 'precision', 'f1', 'balanced_accuracy',
                                           'uncertain_rate', 'execution_failure_rate', 'retest_applied',
                                           'after_retest_accuracy', 'after_retest_recall', 'after_retest_fpr',
                                           'delta_vs_v0_accuracy', 'delta_vs_v0_recall', 'delta_vs_v0_fpr',
                                           'advisory_flag_count', 'false_alarm_per_100_reviews',
                                           'missed_fraud_count',
                                           'selection_status', 'auxiliary_candidate', 'frozen_best', 'notes'], rows)

    errors = []
    agent_rows = {d: {v: {x['transaction_id']: x for x in records(d, v, BATCH)} for v in VERSIONS} for d in full}
    for d, cases in full.items():
        y = label_map(d)
        for r in cases:
            tid = r['transaction_id']
            for v in VERSIONS:
                if r.get(f'{v}_correctness') in (None, 'NOT_RUN'):
                    continue
                if r[f'{v}_correctness'] == 'CORRECT':
                    continue
                errors.append(dict(dataset=d, transaction_id=tid, version=v,
                                   ground_truth=r.get('ground_truth'), reference=r.get(f'{v}_reference'),
                                   raw_verdict=r.get(f'{v}_raw_verdict'),
                                   validated_verdict=r.get(f'{v}_validated_verdict'),
                                   correctness=r.get(f'{v}_correctness'),
                                   cited_evidence=r.get(f'{v}_supporting_evidence'),
                                   counter_evidence=r.get(f'{v}_counter_evidence_ids'),
                                   failure_reason=r.get(f'{v}_failure_reason'),
                                   p_b=r.get('p_b'), total_score=r.get('total_score'),
                                   window_payments=r.get('txn_count_window'),
                                   same_payee_window=r.get('same_payee_count_window'),
                                   first_payee=r.get('is_first_payee'),
                                   amount_vs_median=r.get('amount_vs_customer_median'),
                                   payee_age_days=r.get('beneficiary_age_days'),
                                   diagnosis=error_diagnosis(r, agent_rows[d][v].get(tid), y.get(tid))))
    sheet(wb, 'Error_Analysis', ['dataset', 'transaction_id', 'version', 'ground_truth', 'reference',
                                 'raw_verdict', 'validated_verdict', 'correctness', 'cited_evidence',
                                 'counter_evidence', 'failure_reason', 'p_b', 'total_score',
                                 'window_payments', 'same_payee_window', 'first_payee', 'amount_vs_median',
                                 'payee_age_days', 'diagnosis'], errors)

    human = []
    for d, cases in full.items():
        for r in cases:
            human.append(dict(dataset=d, transaction_id=r['transaction_id'],
                              ground_truth=r.get('ground_truth'),
                              frozen_best_reference=r.get(f'{best}_reference') if best else None,
                              human_only_label=None, ai_assisted_human_label=None,
                              reviewer_id=None, review_duration_ms=None, human_confidence=None,
                              review_status='PENDING_HUMAN'))
    sheet(wb, 'Human_Review_Comparison', ['dataset', 'transaction_id', 'ground_truth', 'frozen_best_reference',
                                          'human_only_label', 'ai_assisted_human_label', 'reviewer_id',
                                          'review_duration_ms', 'human_confidence', 'review_status'], human)
    # Every experiment batch, side by side, so a provider switch can never be read as a
    # within-batch improvement.
    batch_rows = []
    for b in discover_batches():
        for ds in prepared:
            if not has_batch(b, ds, 'v0'):
                continue
            for v in VERSIONS:
                if not has_batch(b, ds, v):
                    continue
                man = read_json(batch_root(b) / ds / v / 'manifest.json')
                after = batch_metrics(b, ds, v, 'metrics_after_retest.json')
                prim = batch_metrics(b, ds, v, 'metrics_primary.json')
                if not after:                      # batch measured without the split pass
                    m0 = batch_metrics(b, ds, v, 'metrics.json')
                    after = {**m0.get('reference_label', {}),
                             'retest_applied': 0}
                if not prim:
                    prim = after
                rows_ = batch_records(b, ds, v)
                batch_rows.append(dict(
                    batch=b, batch_description=batch_label(b), dataset=ds, version=v,
                    provider=man.get('provider') or man['spec'].get('provider'),
                    model=man['spec'].get('model'), endpoint=man['spec'].get('endpoint'),
                    latency_budget_ms=man['spec'].get('latency_budget_ms'),
                    scheduler=man.get('scheduler', 'serial'),
                    config_overrides=man['spec'].get('config_overrides'),
                    n=len(rows_),
                    failures=sum(1 for r in rows_ if r['agent'].get('error')),
                    primary_accuracy=prim.get('overall_accuracy'),
                    primary_recall=prim.get('fraud_recall'),
                    after_retest_accuracy=after.get('overall_accuracy'),
                    after_retest_recall=after.get('fraud_recall'),
                    after_retest_fpr=after.get('fpr'),
                    after_retest_precision=after.get('precision'),
                    after_retest_f1=after.get('f1'),
                    after_retest_coverage=after.get('decisive_coverage'),
                    retest_applied=after.get('retest_applied'),
                    is_frozen_batch=(b == BATCH),
                    usable_for_selection=(b == BATCH),
                    notes=('Frozen batch: all reported selection/independent metrics come from here.'
                           if b == BATCH else
                           'Retained for the record only. Different provider/model or different '
                           'implementation revision; never merged with the frozen batch.')))
    sheet(wb, 'Batch_Comparison', ['batch', 'batch_description', 'dataset', 'version', 'provider',
                                   'model', 'endpoint', 'latency_budget_ms', 'scheduler',
                                   'config_overrides', 'n', 'failures', 'primary_accuracy',
                                   'primary_recall', 'after_retest_accuracy', 'after_retest_recall',
                                   'after_retest_fpr', 'after_retest_precision', 'after_retest_f1',
                                   'after_retest_coverage', 'retest_applied', 'is_frozen_batch',
                                   'usable_for_selection', 'notes'], batch_rows)

    wb.save(RESULTS / 'GrayZone_Full_Evaluation.xlsx')
    human_forms(prepared)
    print(json.dumps({'datasets': prepared, 'gray_rows': {k: len(v) for k, v in full.items()},
                      'error_rows': len(errors), 'frozen_best': best}, ensure_ascii=False))


if __name__ == '__main__':
    export()


