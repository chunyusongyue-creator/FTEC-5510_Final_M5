"""Minimal offline tests for the token optimisation layer (no API, no data generation)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import token_opt as T  # noqa: E402

RUN = Path(__file__).resolve().parents[1] / 'run.py'
OFF = C.OFFICIAL_RESULTS / 'official_1001'


def _ctx():
    line = (OFF / 'D1_score_context.jsonl').read_text(encoding='utf-8').splitlines()[0]
    return json.loads(line)


def test_structure_and_values_preserved():
    a = _ctx()
    b = T.dedupe_score_context(a)
    assert b['total_score'] == a['total_score']
    assert b['scene_scores'] == a['scene_scores']
    assert b['rule_hits'] == a['rule_hits']
    assert b['interaction_ids'] == a['interaction_ids']
    assert b['interaction_bonus'] == a['interaction_bonus']
    assert b['missing_reasons'] == a['missing_reasons']
    # extras survive, only re-homed
    assert b['context']['country'] == a['transaction']['country']
    assert b['context']['history_txn_count'] == a['transaction']['history_txn_count']


def test_only_duplicates_are_dropped():
    a = _ctx()
    b = T.dedupe_score_context(a)
    assert 'transaction' not in b and 'p_b' not in b and 'transaction_id' not in b
    lost = set(a) - set(b) - {'transaction_id', 'transaction', 'p_b'}
    assert not lost, f'unexpected field removal: {lost}'
    moved = set(b['context'])
    assert moved <= set(a['transaction'])


def test_optimized_state_is_smaller_and_deterministic():
    ctx = _ctx()
    base = dict(transaction=ctx['transaction'], available_tools=[], observations=[])
    a = T.build_state(base, ctx, False)
    b = T.build_state(base, ctx, True)
    ta = json.dumps(a, ensure_ascii=False)
    tb = json.dumps(b, ensure_ascii=False)
    assert len(tb) < len(ta)
    assert json.dumps(T.build_state(base, ctx, True), ensure_ascii=False) == tb   # stable order
    assert T.estimate_tokens(tb) < T.estimate_tokens(ta)


def test_no_labels_or_future_fields_in_state():
    ctx = _ctx()
    st = json.dumps(T.build_state(dict(transaction={}), ctx, True), ensure_ascii=False)
    for bad in ('ground_truth', 'is_fraud_synthetic', 'y_true', 'scenario_truth'):
        assert bad not in st


def test_usage_record_preserves_na_and_derives_ratio():
    r = T.usage_record({'prompt_tokens': 1000, 'completion_tokens': 100, 'total_tokens': 1100,
                        'prompt_cache_hit_tokens': 640, 'prompt_cache_miss_tokens': 360,
                        'completion_tokens_details': {'reasoning_tokens': 42}},
                       run_id='official_1001', dataset='new_d1', round_no=1, system=None,
                       transaction_id='t', agent_version='v1-score', optimization_version='opt1',
                       stage='finalize', model='m', provider='p', latency_ms=1234.4, tool_calls=5,
                       status='ok')
    assert r['cached_input_ratio'] == 0.64 and r['reasoning_tokens'] == 42
    r2 = T.usage_record({}, run_id='x', dataset='new_d1', round_no=1, system=None,
                        transaction_id='t', agent_version='v0-score', optimization_version='opt1',
                        stage='plan', model='m', provider='p', latency_ms=1.0, tool_calls=0,
                        status='failed', error_type='ModelError')
    assert r2['prompt_tokens'] == 'NA' and r2['cached_input_ratio'] == 'NA'


def test_failure_and_retry_rows_are_kept_separately():
    rows = [
        dict(prompt_tokens=1000, completion_tokens=100, total_tokens=1100,
             prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=1000, latency_ms=10),
        dict(prompt_tokens='NA', completion_tokens='NA', total_tokens='NA',
             prompt_cache_hit_tokens='NA', prompt_cache_miss_tokens='NA', latency_ms=5),
    ]
    s = T.summarise(rows)
    assert s['prompt_tokens']['n'] == 1 and s['prompt_tokens']['mean'] == 1000


def test_pricing_is_not_fabricated():
    cfg = T.load_cost_table()
    assert cfg['status'] == 'NA' and cfg['entries'] == []


def test_token_cli_offline_benchmark():
    p = subprocess.run([sys.executable, '-B', str(RUN), 'token-benchmark', '--run-id', 'official_1001',
                        '--mode', 'offline', '--limit', '3'],
                       cwd=str(C.PROJECT), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-500:]
    bench = OFF / 'token_optimization' / 'benchmark'
    assert (bench / 'offline_pairs.csv').exists()
    check = json.loads((bench / 'structural_check.json').read_text(encoding='utf-8'))
    assert check['identical_facts'] is True
    summary = json.loads((bench / 'summary.json').read_text(encoding='utf-8'))
    assert summary['pairs'] == 12 and summary['method'] == 'estimated'


def test_real_mode_is_blocked_in_dsh():
    p = subprocess.run([sys.executable, '-B', str(RUN), 'token-benchmark', '--run-id', 'official_1001',
                        '--mode', 'real'], cwd=str(C.PROJECT), capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and 'operator' in (p.stderr + p.stdout)


# ---------------------------------------------------------------- opt2 lossless packing
def test_table_pack_roundtrip_on_real_traces():
    import json as J
    run = C.OFFICIAL_RESULTS / 'official_1001'
    traces = [J.loads(p.read_text(encoding='utf-8'))
              for p in sorted((run / 'D1_v1_score_results').glob('*.json'))]
    traces = [r for r in traces if not r.get('error') and r.get('tool_trace')]
    assert traces, 'need at least one successful real trace'
    big = [t for r in traces for t in r['tool_trace']
           if t['tool'] in ('device_history', 'recent_transactions', 'beneficiary_history')]
    assert big
    shrunk = 0
    for t in big:
        src = t['payload']
        packed = T.table_pack(src)
        assert T.table_unpack(packed) == src          # lossless
        a = len(J.dumps(src, ensure_ascii=False))
        b = len(J.dumps(packed, ensure_ascii=False))
        assert b <= a
        shrunk += a - b
    assert shrunk > 0, 'table packing should reduce characters on repeated-schema records'


def test_table_pack_keeps_values_exactly():
    src = [{'a': 1, 'b': 0.30000000000000004, 'c': None, 'd': True, 'e': '2026-01-01T00:00:00+00:00'},
           {'a': 2, 'b': 1.0, 'c': '', 'd': False, 'e': '2026-01-02T00:00:00+00:00'}]
    p = T.table_pack(src)
    assert p['columns'] == ['a', 'b', 'c', 'd', 'e']
    assert T.table_unpack(p) == src


def test_task_level_estimate_uses_all_three_turns():
    run = C.OFFICIAL_RESULTS / 'official_1001'
    summ = run / 'token_optimization' / 'benchmark' / 'task_level_summary.json'
    if not summ.exists():
        pytest.skip('run token_opt2.py first')
    s = json.loads(summ.read_text(encoding='utf-8'))
    assert s['turns_per_task'] == 3
    assert s['task_mean']['opt2'] < s['task_mean']['opt1'] < s['task_mean']['opt0']
    assert 0 < s['reduction']['opt2'] < 1


# ---------------------------------------------------------------- opt2 reaches the real request
def _real_trace():
    run = C.OFFICIAL_RESULTS / 'official_1001'
    for p in sorted((run / 'D1_v1_score_results').glob('*.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        if not r.get('error') and r.get('tool_trace'):
            return r
    pytest.skip('no successful real trace available')


def test_opt2_is_sent_to_the_model_and_stays_lossless(monkeypatch):
    import requests
    import investigate as I
    rec = _real_trace()
    ctx_line = None
    run = C.OFFICIAL_RESULTS / 'official_1001'
    for line in (run / 'D1_score_context.jsonl').read_text(encoding='utf-8').splitlines():
        c = json.loads(line)
        if c['transaction_id'] == rec['transaction_id']:
            ctx_line = c
            break
    assert ctx_line
    observations = [dict(tool=t['tool'], data=t['payload']) for t in rec['tool_trace']]
    captured = {}

    body = {'choices': [{'message': {'content': json.dumps(
        {'action': 'finish', 'verdict': 'inconclusive', 'evidence_ids': [],
         'exclusion_ids': [], 'confidence': 0.5})}, 'finish_reason': 'stop'}],
        'usage': {'total_tokens': 100}, 'model': 'mock'}

    class Resp:
        status_code = 200
        text = json.dumps(body)

        def json(self):
            return body

    def fake_post(url, **kw):
        captured['payload'] = kw['json']
        return Resp()

    monkeypatch.setattr(requests, 'post', fake_post)
    spec = dict(version='v1', model='mock', endpoint='https://example.invalid', temperature=0.0,
                top_p=1.0, max_tokens=1600, max_llm_calls=5, latency_budget_ms=120000, hashes={})
    sizes = {}
    for level in ('opt0', 'opt2'):
        budget = I.Budget(5, 1_000_000)
        agent, trace, box, planner = I.build_agent('v1', 'k', spec, ctx_line, {}, budget, False, level)
        planner.decide(dict(transaction_id=rec['transaction_id'], observations=observations), 30)
        user = captured['payload']['messages'][1]['content']
        sizes[level] = len(user)
        sent = json.loads(user)
        if level == 'opt2':
            packed_obs = sent['observations']
            assert 'columns' in json.dumps(packed_obs), 'opt2 must table-pack observations'
            assert T.table_unpack([dict(tool=o['tool'], data=T.table_unpack(o['data']))
                                   for o in packed_obs]) == observations
            assert 'transaction' not in sent['score_context']
        else:
            assert 'transaction' in sent['score_context']
    assert sizes['opt2'] < sizes['opt0'], 'opt2 request must be smaller'


def test_opt2_cannot_reuse_opt0_cache():
    import investigate as I
    rec = _real_trace()
    cfg = C.readj(C.OFFICIAL_RESULTS / 'official_1001' / 'config.json')
    h0 = C.config_hash(dict(cfg, agent='v1', token_opt='opt0'))
    h2 = C.config_hash(dict(cfg, agent='v1', token_opt='opt2'))
    assert h0 != h2
    record = dict(version='v1-score', input_hash='ih', config_hash=h0, mode='real_llm',
                  error=None, optimization_version='opt0')
    assert I._valid(record, 'v1', 'ih', h0, False, 'opt0') is True
    assert I._valid(record, 'v1', 'ih', h0, False, 'opt2') is False
    assert I._valid(dict(record, optimization_version='opt2', config_hash=h2),
                   'v1', 'ih', h2, False, 'opt2') is True
