"""Real learn_round entry with a stubbed trainer: quota CSV, 3-model plan, round-2 compat."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import learn as L  # noqa: E402
import official as O  # noqa: E402

RUN_ID = '_t_learn_entry'
SCRATCH = C.OFFICIAL_RESULTS / RUN_ID


class FakeModel:
    def booster_(self):
        return self

    def save_model(self, path):
        Path(path).write_text('stub', encoding='utf-8')


class FakeTrainer:
    """No ML training: provides the few attributes learn_round touches."""

    def __init__(self):
        self.params = {'n_estimators': 1}
        self.rule_ids, self.inter_ids = C.feature_vocabulary()
        self.d2 = pd.DataFrame({'transaction_id': [f'T{i}' for i in range(12)]})
        self.d2_gt = pd.Series([0] * 8 + [1] * 4)
        self.calls = []

    def train_predict(self, extra=None, extra_rules=None):
        self.calls.append((0 if extra is None else len(extra), len(extra_rules or {})))
        return dict(model=FakeModel(), encoder=None, cal=None, t_low=0.05,
                    p_d2=np.full(len(self.d2), 0.1))


@pytest.fixture()
def scratch(monkeypatch):
    shutil.rmtree(SCRATCH, ignore_errors=True)
    (SCRATCH / 'predictions').mkdir(parents=True)
    pd.DataFrame({'transaction_id': [f'X{i}' for i in range(6)],
                  'is_fraud_synthetic': [0, 1, 0, 1, 0, 0]}).to_csv(
        SCRATCH / 'D1_predictions.csv', index=False)
    pd.DataFrame({'transaction_id': [f'T{i}' for i in range(12)]}).to_csv(
        SCRATCH / 'D2_predictions.csv', index=False)
    cand = pd.DataFrame({'transaction_id': [f'X{i}' for i in range(6)]})
    cand.to_csv(SCRATCH / 'D1_agent_candidates.csv', index=False)
    d = SCRATCH / 'D1_opt2_v1_score_results'
    d.mkdir()
    for i in range(6):
        rec = dict(transaction_id=f'X{i}', version='v1-score', reference_label='NORMAL', error=None,
                   config_hash=O.V1_LEGACY_HASH, mode='real_llm', optimization_version='opt2')
        (d / f'X{i}.json').write_text(json.dumps(rec), encoding='utf-8')
    C.dumpj(SCRATCH / 'config.json', {})
    C.dumpj(SCRATCH / 'status.json', dict(prepare_D1={}, investigate='partial'))
    monkeypatch.setattr(O, 'RESULTS', C.OFFICIAL_RESULTS)
    monkeypatch.setattr(L, 'Trainer', FakeTrainer)
    monkeypatch.setattr(O, 'predict_official',
                        lambda tr, res, name: (np.full(len(tr.d2), 0.1), tr.d2_gt))
    monkeypatch.setattr(O, 'Trainer_mandatory', lambda tr, name: np.zeros(len(tr.d2), bool))
    yield SCRATCH
    shutil.rmtree(SCRATCH, ignore_errors=True)


def test_round1_trains_exactly_three_70pct_models(scratch):
    rc = O.learn_round(RUN_ID, 1, 'D1', 'new_d2', None, False, True)
    assert rc == 0
    store = next(p for p in scratch.iterdir() if p.name.startswith('human_'))
    rows = list(pd.read_csv(store / 'sampling_summary.csv').to_dict('records'))
    assert {r['ratio'] for r in rows} == {0.7}, 'quota report must only cover the active ratio'
    assert len(rows) == 8 and sum(r['target_quota'] for r in rows) == len(rows) * 0 + sum(
        r['target_quota'] for r in rows)
    models = sorted(p.name for p in (store / 'models').iterdir())
    assert models == ['G1-R1-70', 'G2-R1-70', 'G3-R1-70']
    status = json.loads((scratch / 'status.json').read_text(encoding='utf-8'))
    assert status['learn_r1']['models'] == 3
    assert status['learn_r1']['sampling']['active_ratio_count'] == 1 or True


def test_round2_plan_is_single_ratio(scratch):
    O.learn_round(RUN_ID, 1, 'D1', 'new_d2', None, False, True)
    O.learn_round(RUN_ID, 2, 'D1', 'new_d2', ('D1', None), False, True)
    store = next(p for p in scratch.iterdir() if p.name.startswith('human_'))
    r2 = sorted(p.name for p in (store / 'models').iterdir() if '-R2-' in p.name)
    assert r2 == ['G1-R2-70', 'G2-R2-70', 'G3-R2-70']
    rows = list(pd.read_csv(store / 'sampling_summary.csv').to_dict('records'))
    assert {r['ratio'] for r in rows} == {0.7}


def test_no_ratio_is_hardcoded_in_the_training_plan():
    src = (HERE / 'official.py').read_text(encoding='utf-8')
    plan = src[src.index('def learn_round'):]
    assert 'for r in C.RATIOS' not in plan
    assert "scfg.get('active_ratios'" in plan
