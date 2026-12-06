"""Per-transaction readiness + store-path tests (offline)."""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import official as O  # noqa: E402


def _mk(tmp: Path, ids, *, drop=(), dup=(), extra=(), bad_field=(), fail=()):
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    pd.DataFrame({'transaction_id': list(ids)}).to_csv(tmp / 'D1_agent_candidates.csv', index=False)
    d = tmp / 'D1_opt2_v1_score_results'
    d.mkdir()
    for tid in ids:
        if tid in drop:
            continue
        rec = dict(transaction_id=tid, version='v1-score', reference_label='NORMAL',
                   mode='real_llm', config_hash=O.V1_LEGACY_HASH, optimization_version='opt2',
                   error='ModelError: truncated' if tid in fail else None)
        if tid in bad_field:
            rec.pop('version')
        name = tid
        (d / f'{name}.json').write_text(json.dumps(rec), encoding='utf-8')
    for tid in dup:
        rec = dict(transaction_id=tid, version='v1-score', reference_label='NORMAL',
                   mode='real_llm', config_hash=O.V1_LEGACY_HASH, optimization_version='opt2',
                   error=None)
        (d / f'{tid}_copy.json').write_text(json.dumps(rec), encoding='utf-8')
    for tid in extra:
        rec = dict(transaction_id=tid, version='v1-score', reference_label='NORMAL',
                   mode='real_llm', config_hash=O.V1_LEGACY_HASH, optimization_version='opt2',
                   error=None)
        (d / f'{tid}.json').write_text(json.dumps(rec), encoding='utf-8')
    return tmp


def test_complete_set_is_ready():
    tmp = _mk(C.RESULTS / '_t_ready', ['T1', 'T2', 'T3'], fail=('T3',))
    st = O.training_readiness(tmp, 'D1')
    assert st['ready'] and (st['valid'], st['technical_failures']) == (2, 1)
    assert st['missing'] == st['duplicates'] == st['extra'] == st['field_errors'] == 0
    shutil.rmtree(tmp, ignore_errors=True)


def test_missing_record_blocks():
    tmp = _mk(C.RESULTS / '_t_missing', ['T1', 'T2'], drop=('T2',))
    st = O.training_readiness(tmp, 'D1')
    assert not st['ready'] and st['missing'] == 1 and not st['ids_ok']
    shutil.rmtree(tmp, ignore_errors=True)


def test_duplicate_record_blocks():
    tmp = _mk(C.RESULTS / '_t_dup', ['T1', 'T2'], dup=('T1',))
    st = O.training_readiness(tmp, 'D1')
    # the copied file's name does not match its record id -> identity error, still blocking
    assert not st['ready'] and (st['duplicates'] + st['field_errors']) >= 1
    shutil.rmtree(tmp, ignore_errors=True)


def test_extra_historical_record_blocks():
    tmp = _mk(C.RESULTS / '_t_extra', ['T1'], extra=('OLD1',))
    st = O.training_readiness(tmp, 'D1')
    assert not st['ready'] and st['extra'] == 1
    shutil.rmtree(tmp, ignore_errors=True)


def test_missing_required_field_blocks():
    tmp = _mk(C.RESULTS / '_t_field', ['T1', 'T2'], bad_field=('T2',))
    st = O.training_readiness(tmp, 'D1')
    assert not st['ready'] and st['field_errors'] == 1
    shutil.rmtree(tmp, ignore_errors=True)


def test_real_run_ready_and_store_is_new_namespace():
    out = C.OFFICIAL_RESULTS / 'official_1001'
    st = O.training_readiness(out, 'D1')
    assert st['ready'] and st['expected'] == 588 and st['valid'] == 561 and st['technical_failures'] == 27
    assert st['missing'] == st['duplicates'] == st['extra'] == 0
    assert O.store_dir(out).name == 'human_59c2b017ad_outcome_stratified-os2'


def test_final_test_reads_only_existing_store_models():
    src = (HERE / 'official.py').read_text(encoding='utf-8')
    block = src[src.index('def final_test('):src.index('def m3_report(')]
    assert "store / 'predictions'" in block and "store / 'models'" in block
    assert "frozen_d_probs('new_d3')" in block
    assert "out / 'predictions'" not in block
