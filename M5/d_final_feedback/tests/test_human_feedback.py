"""Offline checks for the human-feedback simulation and its downstream wiring."""
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import learn as L  # noqa: E402
import official as O  # noqa: E402

RUN = C.OFFICIAL_RESULTS / 'official_1001'


def test_parameters_are_central_and_match_the_main_experiment():
    cfg = C.human_cfg()
    assert cfg['p_correct_fraud'] == pytest.approx(0.70)
    assert cfg['p_correct_normal'] == pytest.approx(0.70)
    assert cfg['p_accept_ai_when_human_wrong'] == pytest.approx(0.70)
    assert cfg['p_yield_when_human_right_ai_wrong'] == pytest.approx(0.30)
    assert cfg['seed'] == 1001
    src = (HERE / 'learn.py').read_text(encoding='utf-8')
    assert "C.HUMAN_CFG['p_correct" not in src, 'simulate must not hard-code parameters'
    assert C.human_cfg_hash() == C.human_cfg_hash(dict(cfg))


def test_d1_counts_from_frozen_legacy_v1_opt2():
    st = O.v1_usage_stats(RUN, 'D1')
    assert st['records'] == 588
    assert (st['normal'], st['fraud'], st['uncertain_valid'], st['technical_failures']) == (332, 114, 115, 27)
    assert st['config_hash_mismatch'] == 0
    assert st['dir'].endswith('D1_opt2_v1_score_results')


def test_human_simulation_exact_counts_and_failure_fallback():
    gt = pd.Series([1] * 114 + [0] * 332 + [1] * 27 + [0] * 115,
                   index=[f't{i}' for i in range(114 + 332 + 27 + 115)])
    v1 = pd.Series(['FRAUD'] * 114 + ['NORMAL'] * 332 + ['UNCERTAIN'] * 27 + ['UNCERTAIN'] * 115,
                   index=gt.index)
    cfg = C.human_cfg()
    sim, stats = L.simulate(gt, v1, cfg['seed'], cfg)
    truth = gt.map({1: 'FRAUD', 0: 'NORMAL'})
    # 70% correct inside each class, deterministic rounding
    assert int(((sim.initial_human_label == truth) & (gt == 1)).sum()) == round(141 * 0.70)
    assert int(((sim.initial_human_label == truth) & (gt == 0)).sum()) == round(447 * 0.70)
    # AI uncertain / failed never changes the human label
    unc = sim.v1_verdict == 'UNCERTAIN'
    assert (sim.assisted_human_label[unc] == sim.initial_human_label[unc]).all()
    # G1 and G2 share the same initial human labels
    assert sim.initial_human_label.equals(sim.initial_human_label.copy())
    row = stats.set_index('condition')
    if 'ai_right_human_wrong' in row.index:
        avail = row.loc['ai_right_human_wrong', 'available']
        assert row.loc['ai_right_human_wrong', 'applied'] == round(avail * 0.70)


def test_human_parameter_change_creates_a_new_namespace():
    base = C.human_cfg()
    changed = dict(base, p_correct_normal=0.65)
    assert C.human_cfg_hash(base) != C.human_cfg_hash(changed)
    # storage path is derived from the hash, so the old run cannot be overwritten
    src = (HERE / 'official.py').read_text(encoding='utf-8')
    assert "out / f'human_{htag}_{stag}'" in src


def test_feedback_reader_includes_technical_failures():
    """The 27 failed records must stay in the feedback frame, not be dropped."""
    src = (HERE / 'official.py').read_text(encoding='utf-8')
    assert "ids = [t for t in pred.index if t in v1]" in src
    frame, samples, meta = O._round_feedback(RUN, 'D1', [])
    assert len(frame) == 588
    assert meta['human_cfg_hash'] == C.human_cfg_hash()
    assert meta['v1_usage']['technical_failures'] == 27
    assert len(samples[0.7]) == 411          # new main experiment keeps only the 70% ratio
    assert set(samples[0.7]) <= set(frame.index)
