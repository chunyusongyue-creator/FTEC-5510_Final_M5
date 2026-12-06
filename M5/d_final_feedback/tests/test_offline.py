"""Offline acceptance tests: no API, no full training, no reports written outside pytest temp."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import learn as L  # noqa: E402


def test_candidates_are_review_agent_and_unique():
    for ds, n in (('dataset1', 597), ('dataset2', 589)):
        d = C.candidates(ds)
        assert len(d) == n and d.transaction_id.is_unique
        assert ((d.p_b >= C.T_LOW) & (d.p_b <= C.T_HIGH)).all()


def test_score_context_matches_frozen_rules():
    rc = C.rule_context('dataset1')
    tid = next(iter(rc))
    c = rc[tid]
    assert c['total_score'] == min(100, sum(c['scene_scores'].values()) + c['interaction_bonus'])
    assert all(h['rule_id'].startswith('S') and h['score'] in (10, 20, 30) for h in c['rule_hits'])


def test_simulation_exact_counts_and_shared_initial_labels():
    gt = pd.Series([1] * 150 + [0] * 447, index=[f't{i}' for i in range(597)])
    v1 = pd.Series(['FRAUD'] * 150 + ['NORMAL'] * 447, index=gt.index)
    cfg = C.human_cfg()
    sim, stats = L.simulate(gt, v1, cfg['seed'], cfg)
    truth = gt.map({1: 'FRAUD', 0: 'NORMAL'})
    assert (sim.ground_truth == truth).all()
    # per-class accuracy follows the central configuration, deterministic rounding
    assert int(((sim.initial_human_label == truth) & (gt == 1)).sum()) == round(150 * cfg['p_correct_fraud'])
    assert int(((sim.initial_human_label == truth) & (gt == 0)).sum()) == round(447 * cfg['p_correct_normal'])
    # AI-assisted keeps the same initial labels for every "keep" case
    keep = sim.human_ai_agreement | (sim.v1_verdict == 'UNCERTAIN')
    assert (sim.assisted_human_label[keep] == sim.initial_human_label[keep]).all()
    # conditional counts respect the requested fractions
    row = stats.set_index('condition')
    assert row.loc['ai_right_human_wrong', 'applied'] == round(
        row.loc['ai_right_human_wrong', 'available'] * cfg['p_accept_ai_when_human_wrong'])
    assert row.loc['ai_wrong_human_right', 'applied'] == round(
        row.loc['ai_wrong_human_right', 'available'] * cfg['p_yield_when_human_right_ai_wrong'])


def test_stratified_nested_sampling():
    gt = pd.Series([1] * 150 + [0] * 447, index=[f't{i}' for i in range(597)])
    v1 = pd.Series(['FRAUD'] * 100 + ['NORMAL'] * 400 + ['UNCERTAIN'] * 90 + ['FAILED'] * 7, index=gt.index)
    sim, _ = L.simulate(gt, v1, 1001)
    frame = sim.copy()
    frame['stratum'] = [L.stratum(v, h) for v, h in zip(frame.v1_verdict, frame.initial_human_label)]
    samples, order = L.nested_samples(frame, C.SEED)
    L.check_nested(samples)
    assert [len(samples[r]) for r in (0.3, 0.5, 0.7, 1.0)] == [179, 298, 417, 597]
    # every stratum appears in the 100% sample and quotas are monotone
    assert sum(len(v) for v in order.values()) == 597
    for s in order:
        sizes = [len([i for i in samples[r] if frame.loc[i, 'stratum'] == s]) for r in (0.3, 0.5, 0.7)]
        assert sizes == sorted(sizes)


def test_gt_never_enters_model_features():
    x, cats = C.d_design(C.base_frame('dataset1').head(20),
                         {t: {'total_score': 0, 'scenes': {f'S{i}': 0 for i in range(1, 9)},
                              'hits': {}, 'interactions': [], 'bonus': 0}
                          for t in C.base_frame('dataset1').head(20).transaction_id},
                         [], [])
    assert not any(c in x.columns for c in ('is_fraud_synthetic', 'ground_truth', 'y_true'))


def test_budget_reservation_blocks_overrun():
    import investigate
    b = investigate.Budget(2, 100000)
    assert b.reserve() and b.reserve()
    assert not b.reserve()
    assert b.calls == 2


def test_learn_refuses_incomplete_investigation(monkeypatch):
    import shutil
    import learn
    scratch = Path(__file__).resolve().parents[1] / 'results' / '_pytest_refuse'
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / 'x').mkdir(parents=True)
    C.dumpj(scratch / 'x' / 'status.json', {'investigate': 'pending'})
    monkeypatch.setattr(C, 'RESULTS', scratch)
    try:
        with pytest.raises(SystemExit):
            learn.main(['--run-id', 'x'])
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ---------------------------------------------------------------- investigate fixes
def test_gz_runner_isolated_loaded_once():
    import investigate as I
    first = I._gz()
    second = I._gz()
    assert first is second and hasattr(first, 'M5_ROOT')
    # this package's own `common` must still be the active module after the legacy exec
    # our module is df_common now; any loaded common must be grayzone_learning's\n    assert sys.modules['df_common'].__file__.endswith(str(Path('d_final_feedback') / 'df_common.py'))\n    if 'common' in sys.modules:\n        assert 'grayzone_learning' in sys.modules['common'].__file__


def test_cache_reuses_only_valid_results():
    import investigate as I
    good = dict(version='v0-score', input_hash='h', config_hash='c', mode='real_llm', error=None)
    for bad in (dict(good, error='NameError: x'),
                dict(good, input_hash='other'),
                dict(good, config_hash='other'),
                dict(good, mode='fake_llm'),
                dict(good, version='v1-score')):
        assert not I._valid(bad, 'v0', 'h', 'c', False)
    assert I._valid(good, 'v0', 'h', 'c', False)


def test_budget_persists_and_counts_real_tokens():
    import shutil
    import investigate as I
    scratch = Path(__file__).resolve().parents[1] / 'results' / '_pytest_budget'
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    path = scratch / 'budget_state.json'
    b = I.Budget(10, 1_000_000, path)
    assert b.reserve()
    b.settle(1234)
    assert b.calls == 1 and b.tokens == 1234
    b2 = I.Budget(10, 1_000_000, path)
    assert b2.calls == 1 and b2.tokens == 1234      # not reset on resume
    shutil.rmtree(scratch, ignore_errors=True)


def test_real_v0_v1_prompt_branch_with_mocked_transport(monkeypatch):
    """Exercise the REAL planner branch (not FakeLLM) with a mocked HTTP transport."""
    import json as _json
    import requests
    import investigate as I

    captured = []

    body = {'choices': [{'message': {'content': _json.dumps(
        {'action': 'finish', 'verdict': 'inconclusive', 'evidence_ids': [],
         'exclusion_ids': [], 'confidence': 0.5})}, 'finish_reason': 'stop'}],
        'usage': {'total_tokens': 321}, 'model': 'mock'}

    class Resp:
        status_code = 200
        text = _json.dumps(body)

        def json(self):
            return body

    def fake_post(url, **kw):
        captured.append(kw['json'])
        return Resp()

    monkeypatch.setattr(requests, 'post', fake_post)
    gz = I._gz()
    from m5_tools import DEFAULT_TOOLS
    spec = dict(version='v0', model='mock', endpoint='https://example.invalid',
                temperature=0.0, top_p=1.0, max_tokens=1600, max_llm_calls=5,
                latency_budget_ms=120000, hashes={})
    budget = I.Budget(5, 1_000_000)
    ctx = {'total_score': 40, 'scene_scores': {'S1': 20}, 'rule_hits': [], 'interaction_bonus': 0}
    for version, must_have in (('v0', False), ('v1', True)):
        spec['version'] = version
        b = I.Budget(5, 1_000_000)
        agent, trace, box, planner = I.build_agent(version, 'test', spec, ctx,
                                                   {k: (lambda c: {}) for k in DEFAULT_TOOLS}, b, False)
        out = planner.decide({'observations': [], 'must_finish': False}, 30)
        system = captured[-1]['messages'][0]['content']
        user = captured[-1]['messages'][1]['content']
        assert ('Investigation policy (V1)' in system) is must_have
        assert 'score_context' in user and '"total_score": 40' in user
        assert b.tokens == 321 and b.calls == 1
        assert out['action'] == 'finish'
    # V0 and V1 must differ only by the prompt layer
    assert captured[0]['messages'][0]['content'] != captured[1]['messages'][0]['content']


def test_limit_run_is_partial_not_done():
    import shutil
    import investigate as I
    import prepare
    scratch_id = '_pytest_partial'
    out = Path(__file__).resolve().parents[1] / 'results' / scratch_id
    shutil.rmtree(out, ignore_errors=True)
    prepare.main(['--run-id', scratch_id, '--dataset', 'dataset1'])
    I.main(['--run-id', scratch_id, '--fake', '--limit', '2', '--concurrency', '2'])
    st = C.readj(out / 'status.json')
    assert st.get('investigate_fake') == 'partial' and st.get('investigate') != 'done'
    assert st['investigate_stats']['complete'] == 4 and st['investigate_stats']['expected'] == 1194
    shutil.rmtree(out, ignore_errors=True)


# ---------------------------------------------------------------- official pipeline gates
def test_official_stage_gates(monkeypatch):
    import shutil
    import official
    scratch = Path(__file__).resolve().parents[1] / 'results' / '_pytest_official'
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / 'g').mkdir(parents=True)
    C.dumpj(scratch / 'g' / 'status.json', {'prepare_D1': {}})
    monkeypatch.setattr(official, 'RESULTS', scratch)
    with pytest.raises(SystemExit):
        official.final_test('g')            # no learn_r2 yet
    with pytest.raises(SystemExit):
        official.m3_report('g')             # no final-test yet
    C.dumpj(scratch / 'g' / 'status.json', {'prepare_D1': {}, 'learn_r1': {}, 'learn_r2': {}})
    with pytest.raises(SystemExit):         # still no final_test
        official.m3_report('g')
    shutil.rmtree(scratch, ignore_errors=True)


def test_generate_rejects_used_seed(monkeypatch):
    import official
    monkeypatch.setitem(official.SEEDS, 'new_d1', 20261203)   # historical seed
    with pytest.raises(SystemExit):
        official.generate('_pytest_gen')


def test_learn_round2_requires_round1(monkeypatch):
    import shutil
    import official
    scratch = Path(__file__).resolve().parents[1] / 'results' / '_pytest_r2'
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / 'r').mkdir(parents=True)
    C.dumpj(scratch / 'r' / 'status.json', {'prepare_D2': {}})
    monkeypatch.setattr(official, 'RESULTS', scratch)
    with pytest.raises(SystemExit):
        official.learn_round('r', 2, 'D2', 'D3', ('D1', None))
    shutil.rmtree(scratch, ignore_errors=True)


def test_run_exposes_official_stages():
    src = (Path(__file__).resolve().parents[1] / 'run.py').read_text(encoding='utf-8')
    for stage in ('generate', 'prepare-r1', 'learn-r1', 'prepare-r2', 'learn-r2',
                  'final-test', 'm3-report', 'evaluate-agent'):
        assert f"'{stage}'" in src


# ---------------------------------------------------------------- system-level stage
def test_system_stage_requires_frozen_models(monkeypatch):
    import shutil
    import official_systems as S
    scratch = Path(__file__).resolve().parents[1] / 'results' / '_pytest_sys'
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / 's').mkdir(parents=True)
    C.dumpj(scratch / 's' / 'status.json', {'learn_r1': {}, 'learn_r2': {}})
    monkeypatch.setattr(S.O, 'RESULTS', scratch)
    with pytest.raises(SystemExit):
        S.prepare_system('s', 'D0_v1')          # final_test not recorded yet
    with pytest.raises(SystemExit):
        S.final_system_eval('s')
    with pytest.raises(SystemExit):
        S.prepare_system('s', 'NOT_A_SYSTEM')
    shutil.rmtree(scratch, ignore_errors=True)


def test_only_four_preregistered_systems():
    import official_systems as S
    assert list(S.SYSTEMS) == ['D0_noagent', 'D0_v1', 'G2R1_70_v1', 'G2R2_70_v1']
    assert S.SYSTEMS['D0_noagent']['investigate'] is False
    assert all(v['investigate'] for k, v in S.SYSTEMS.items() if k != 'D0_noagent')


def test_d3_is_never_used_for_training():
    """Final-test and system stages only read D3; only D1/D2 may enter feedback training."""
    import official, official_systems as S
    src = Path(official.__file__).read_text(encoding='utf-8')
    i = src.index('def learn_round')
    j = src.index('def final_test')
    body = src[i:j]
    assert 'new_d3' not in body and "'D3'" not in body
    assert 'new_d3' in src[j:]


# ---------------------------------------------------------------- module naming isolation
def test_common_rename_resolves_both_modules():
    """df_common is ours; plain `common` must be grayzone_learning's (M1_ROOT/DATASETS)."""
    import importlib
    import df_common
    assert hasattr(df_common, 'D_ROOT') and hasattr(df_common, 'T_LOW')
    gz = importlib.import_module('common')
    assert hasattr(gz, 'M1_ROOT') and hasattr(gz, 'DATASETS')
    assert 'grayzone_learning' in str(Path(gz.__file__).parent)
    assert 'd_final_feedback' in str(Path(df_common.__file__).parent)


def test_official_generate_uses_grayzone_datasets():
    """generate must mutate grayzone_learning's DATASETS (same object m1_source uses)."""
    src = (Path(__file__).resolve().parents[1] / 'official.py').read_text(encoding='utf-8')
    assert ('m1_source.DATASETS' in src) or ("import_module('common').DATASETS" in src)
    assert 'from df_common import DATASETS' not in src


# ---------------------------------------------------------------- feature schema
def test_design_matches_frozen_encoder_schema():
    import df_common as C
    import df_common as _C
    base = _C.PROJECT / 'M5' / 'official_datasets' / 'new_d1' / 'm1'
    if not (base / 'data/test/base_features.csv').exists():
        pytest.skip('official D1 not generated')
    rules = C.rule_rows(base / 'data/test/base_features.csv', base / 'decision_config_used.json')
    prov = pd.read_csv(base / 'history/feature_provenance.csv')
    df = pd.read_csv(base / 'data/test/base_features.csv', low_memory=False).merge(
        prov[['transaction_id', 'context_available_at_utc', 'warning_available_at_utc']],
        on='transaction_id')
    x, _ = C.d_design(df, rules)
    enc = C.d_encoder()
    assert set(enc.columns) <= set(x.columns)
    assert len(x.columns) == len(enc.columns)
    # rules that did not fire in this dataset must be present and exactly zero
    for c in ('hit_S7-R1', 'points_S7-R2', 'flag_INT-02'):
        if c in enc.columns:
            assert float(x[c].abs().sum()) == 0.0
