"""Offline test of the dev-sample save/budget/log path (no API, mocks only)."""
import json
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import dev_sample as D  # noqa: E402
import investigate as I  # noqa: E402

TMP = C.RESULTS / '_t_devsave'


def setup_function():
    import shutil
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)


def teardown_function():
    import shutil
    shutil.rmtree(TMP, ignore_errors=True)


def test_success_record_and_jsonl_are_written():
    target = TMP / 'v2_score_results' / 'T1.json'
    usage = TMP / 'usage.jsonl'
    rec = dict(transaction_id='T1', agent_version='v2', reference_label='FRAUD',
               raw_label='supports_decline', error=None, tokens=1234, model_calls=2,
               config_hash='h')
    D._save_result(target, rec, usage, threading.Lock(), 'T1', 'v2')
    saved = json.loads(target.read_text(encoding='utf-8'))
    assert saved['reference_label'] == 'FRAUD' and saved['tokens'] == 1234
    lines = usage.read_text(encoding='utf-8').splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])          # every line must be valid JSON
    assert row['transaction_id'] == 'T1' and row['calls'] == 2 and row['tokens'] == 1234


def test_concurrent_saves_produce_one_valid_line_each():
    usage = TMP / 'usage.jsonl'
    lock = threading.Lock()

    def worker(i):
        tid = f'C{i}'
        D._save_result(TMP / 'v2_score_results' / f'{tid}.json',
                       dict(transaction_id=tid, error=None, tokens=i, model_calls=1,
                            reference_label='NORMAL'), usage, lock, tid, 'v2')

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = usage.read_text(encoding='utf-8').splitlines()
    assert len(lines) == 12
    assert all(isinstance(json.loads(x), dict) for x in lines)


def test_log_failure_does_not_lose_the_record():
    target = TMP / 'v2_score_results' / 'T9.json'
    rec = dict(transaction_id='T9', error=None, tokens=5, model_calls=1, reference_label='NORMAL')
    D._save_result(target, rec, TMP / 'no_such_dir' / 'usage.jsonl',
                   threading.Lock(), 'T9', 'v2')
    assert json.loads(target.read_text(encoding='utf-8'))['tokens'] == 5


def test_cache_hit_only_for_valid_same_config():
    target = TMP / 'v2_score_results' / 'T2.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(config_hash='h', error=None)), encoding='utf-8')
    assert D._cached_ok(target, 'h') is True
    assert D._cached_ok(target, 'other') is False
    target.write_text(json.dumps(dict(config_hash='h', error='HTTP 401')), encoding='utf-8')
    assert D._cached_ok(target, 'h') is False      # failures are retried, never cached


def test_budget_accumulates_without_reset():
    path = TMP / 'budget_state.json'
    C.dumpj(path, dict(calls=4072, tokens=20821615))
    b = I.Budget(5000, 25000000, path)
    assert (b.calls, b.tokens) == (4072, 20821615)
    assert b.reserve()
    b.settle(1000)
    b2 = I.Budget(5000, 25000000, path)
    assert b2.calls == 4073 and b2.tokens == 20822615
    assert b2.calls < 5000 and b2.tokens < 25000000


def test_dev_concurrency_is_reachable_from_cli_args():
    import run
    src = (HERE / 'run.py').read_text(encoding='utf-8')
    assert "--dev-concurrency" in src and "str(a.dev_concurrency)" in src
    dsrc = (HERE / 'dev_sample.py').read_text(encoding='utf-8')
    assert "'--concurrency', type=int, default=3" in dsrc
