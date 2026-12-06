"""Minimal tests for the learn-r1/r2 admission gate (offline, no LLM)."""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import official as O  # noqa: E402


def _run(tmp: Path, *, valid=3, failed=1, missing=0, bad_hash=0):
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    ids = [f'T{i}' for i in range(valid + failed + missing + bad_hash)]
    pd.DataFrame({'transaction_id': ids}).to_csv(tmp / 'D1_agent_candidates.csv', index=False)
    d = tmp / 'D1_opt2_v1_score_results'
    d.mkdir()
    for i, tid in enumerate(ids):
        if i < valid:
            rec = dict(transaction_id=tid, version='v1-score', reference_label='NORMAL', error=None,
                       config_hash=O.V1_LEGACY_HASH, mode='real_llm', optimization_version='opt2')
        elif i < valid + failed:
            rec = dict(transaction_id=tid, version='v1-score', reference_label='UNCERTAIN',
                       error='ModelError: output truncated', config_hash=O.V1_LEGACY_HASH,
                       mode='real_llm', optimization_version='opt2')
        elif i < valid + failed + bad_hash:
            rec = dict(transaction_id=tid, version='v1-score', reference_label='NORMAL', error=None,
                       config_hash='wrong', mode='real_llm', optimization_version='opt2')
        else:
            continue                      # missing record
        (d / f'{tid}.json').write_text(json.dumps(rec), encoding='utf-8')
    C.dumpj(tmp / 'status.json', dict(prepare_D1={}, investigate='partial'))
    return tmp


def test_a_valid_plus_accepted_failures_is_ready():
    tmp = _run(C.RESULTS / '_t_gate_a')
    st = O.training_readiness(tmp, 'D1')
    assert st['ready'] is True and st['pending'] == 0
    assert (st['valid'], st['technical_failures']) == (3, 1)
    shutil.rmtree(tmp, ignore_errors=True)


def test_b_unfinished_task_blocks():
    tmp = _run(C.RESULTS / '_t_gate_b', valid=2, failed=1, missing=1)
    st = O.training_readiness(tmp, 'D1')
    assert st['ready'] is False and st['pending'] == 1
    shutil.rmtree(tmp, ignore_errors=True)


def test_c_fingerprint_mismatch_blocks():
    tmp = _run(C.RESULTS / '_t_gate_c', valid=2, failed=0, bad_hash=1)
    st = O.training_readiness(tmp, 'D1')
    assert st['ready'] is False and st['fingerprint_mismatch'] == 1
    shutil.rmtree(tmp, ignore_errors=True)


def test_d_failures_are_not_counted_as_ai_success():
    tmp = _run(C.RESULTS / '_t_gate_d', valid=4, failed=2)
    st = O.training_readiness(tmp, 'D1')
    assert st['valid'] == 4 and st['technical_failures'] == 2
    usage = O.v1_usage_stats(C.OFFICIAL_RESULTS / 'official_1001', 'D1')
    assert usage['technical_failures'] == 27
    assert usage['normal'] + usage['fraud'] + usage['uncertain_valid'] == 561
    shutil.rmtree(tmp, ignore_errors=True)


def test_learn_requires_explicit_acceptance(monkeypatch):
    tmp = _run(C.RESULTS / '_t_gate_e', valid=2, failed=1)
    monkeypatch.setattr(O, 'RESULTS', tmp.parent)
    with pytest.raises(SystemExit) as exc:
        O.learn_round('_t_gate_e', 1, 'D1', 'new_d2', None, True, False)
    assert 'technical failure' in str(exc.value)
    shutil.rmtree(tmp, ignore_errors=True)


def test_real_run_is_ready_and_parameters_unchanged():
    st = O.training_readiness(C.OFFICIAL_RESULTS / 'official_1001', 'D1')
    assert st['ready'] and st['expected'] == 588 and st['valid'] == 561
    assert st['technical_failures'] == 27 and st['pending'] == 0 and st['fingerprint_mismatch'] == 0
    cfg = C.human_cfg()
    assert (cfg['p_correct_fraud'], cfg['p_correct_normal'],
            cfg['p_accept_ai_when_human_wrong'],
            cfg['p_yield_when_human_right_ai_wrong']) == (0.7, 0.7, 0.7, 0.3)
