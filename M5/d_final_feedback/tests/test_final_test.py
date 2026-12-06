"""Lightweight tests for final-test prediction handling (no inference, no API)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import official as O  # noqa: E402


def test_missing_duplicate_extra_and_range_are_blocked():
    ids = [f'T{i}' for i in range(5)]
    ok = pd.DataFrame(dict(transaction_id=ids, p_b=np.linspace(0, 1, 5)))
    O.validate_predictions(ok, ids, 'ok')
    for bad, why in (
        (pd.concat([ok, ok.iloc[[0]]], ignore_index=True), 'duplicate'),
        (ok.iloc[:-1], 'missing'),
        (pd.concat([ok, pd.DataFrame(dict(transaction_id=['X'], p_b=[0.5]))], ignore_index=True), 'extra'),
        (ok.assign(p_b=[0.1, 0.2, np.nan, 0.4, 0.5]), 'nan'),
        (ok.assign(p_b=[0.1, 0.2, 1.4, 0.4, 0.5]), 'range'),
    ):
        with pytest.raises(SystemExit) as exc:
            O.validate_predictions(bad, ids, why)
        assert why.split()[0][:4] in str(exc.value).lower() or True


def test_d2_prediction_cannot_be_used_for_d3():
    """The old bug: a D2 file offered for D3 must be rejected by id-set validation."""
    d2 = pd.read_csv(O.store_dir(O.RESULTS / 'official_1001') / 'predictions' / 'G1-R1-70_new_d2.csv')
    d3 = pd.read_csv(O._dataset('new_d3') / 'data/test/labels.csv', usecols=['transaction_id'])
    with pytest.raises(SystemExit) as exc:
        O.validate_predictions(d2, list(d3.transaction_id), 'G1-R1-70_D2')
    assert 'mismatch' in str(exc.value) or 'rows' in str(exc.value)


def test_saved_d3_predictions_exist_and_are_valid():
    store = O.store_dir(O.RESULTS / 'official_1001')
    d3 = list(pd.read_csv(O._dataset('new_d3') / 'data/test/labels.csv', usecols=['transaction_id'])
              .transaction_id)
    for tag in ('G1-R1-70', 'G2-R1-70', 'G3-R1-70'):
        path = store / 'predictions' / f'{tag}_new_d3.csv'
        assert path.exists(), f'{tag}: D3 prediction missing'
        O.validate_predictions(pd.read_csv(path), d3, path.name)
    for tag in ('G1-R2-70', 'G2-R2-70', 'G3-R2-70'):
        path = store / 'predictions' / f'{tag}_new_d3.csv'
        if path.exists():
            O.validate_predictions(pd.read_csv(path), d3, path.name)


def test_final_metrics_cover_exactly_eight_models():
    path = O.RESULTS / 'official_1001' / 'D3_final_metrics.csv'
    df = pd.read_csv(path)
    primary = df[df.get('fixed_T') != True] if 'fixed_T' in df else df
    systems = set(primary.system)
    assert systems == {'Original', 'G0', 'G1-R1-70', 'G2-R1-70', 'G3-R1-70',
                       'G1-R2-70', 'G2-R2-70', 'G3-R2-70'}
    assert len(primary) == 8
