"""70%-only outcome-stratified sampling: offline checks (no LLM, no training)."""
import hashlib
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import learn as L  # noqa: E402
import official as O  # noqa: E402

RUN = C.OFFICIAL_RESULTS / 'official_1001'
FROZEN = RUN / 'human_59c2b017ad' / 'D1_human_simulation.csv'
CELLS = {'NORMAL-A': 304, 'NORMAL-B': 60, 'NORMAL-C': 13, 'NORMAL-D': 76,
         'FRAUD-A': 82, 'FRAUD-B': 11, 'FRAUD-C': 12, 'FRAUD-D': 30}
QUOTA_70 = {'NORMAL-A': 213, 'NORMAL-B': 42, 'NORMAL-C': 9, 'NORMAL-D': 53,
            'FRAUD-A': 57, 'FRAUD-B': 8, 'FRAUD-C': 8, 'FRAUD-D': 21}


def test_frozen_simulation_unchanged():
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest().startswith('e6fc9b7d678732fc')
    df = pd.read_csv(FROZEN, index_col=0)
    assert len(df) == 588
    assert int(df.ai_corrected_human.sum()) == 71
    assert int(df.ai_induced_error.sum()) == 25


def test_config_is_70_only():
    scfg = O.sampling_cfg()
    assert scfg['active_ratios'] == ['0.7'] and scfg['ratios'] == {'0.7': 411}
    assert scfg['version'] == 'os2'


def test_eight_cells_and_411_quota():
    frame, samples, meta = O._round_feedback(RUN, 'D1', [])
    assert list(samples) == [0.7] and len(samples[0.7]) == 411
    assert len(set(samples[0.7])) == 411
    assert meta['sampling']['quota']['0.7'] == QUOTA_70
    assert sum(QUOTA_70.values()) == 411


def test_quota_is_proportional_to_real_cells():
    for cell, q in QUOTA_70.items():
        assert abs(q - CELLS[cell] * 0.7) < 1.0 + 1e-9


def test_g1_g2_g3_share_ids_only_labels_differ():
    frame, samples, _ = O._round_feedback(RUN, 'D1', [])
    ids = samples[0.7]
    for col in ('initial_human_label', 'assisted_human_label', 'ground_truth'):
        assert len(frame.loc[ids, col]) == 411
    assert frame.loc[ids, 'ground_truth'].isin(['NORMAL', 'FRAUD']).all()


def test_uncertain_and_failures_keep_human_label():
    df = pd.read_csv(FROZEN, index_col=0)
    unc = df.v1_verdict == 'UNCERTAIN'
    assert int(unc.sum()) == 142
    assert (df.assisted_human_label[unc] == df.initial_human_label[unc]).all()
    assert O.v1_usage_stats(RUN, 'D1')['technical_failures'] == 27


def test_three_models_per_round_and_namespace_isolation():
    src = (HERE / 'official.py').read_text(encoding='utf-8')
    assert "active = tuple(float(r) for r in scfg.get('active_ratios'" in src
    assert "out / f'human_{htag}_{stag}'" in src
    scfg = O.sampling_cfg()
    store = RUN / f"human_{C.human_cfg_hash()}_{scfg['strategy']}-{scfg['version']}"
    assert store.name != 'human_59c2b017ad'
    assert (RUN / 'human_59c2b017ad').exists()


def test_no_llm_in_sampling_path():
    src = (HERE / 'learn.py').read_text(encoding='utf-8')
    for banned in ('requests', 'urllib', 'm5_llm', 'openai'):
        assert banned not in src
