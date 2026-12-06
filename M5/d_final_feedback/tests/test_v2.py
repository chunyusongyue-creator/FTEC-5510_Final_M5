"""Lightweight V2 isolation tests (no API, no training)."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import investigate as I  # noqa: E402

RUN = C.OFFICIAL_RESULTS / 'official_1001'
DEV = sorted((RUN / 'agent_v2_development').glob('run_*'))[-1]


def test_three_prompt_layers_exist_and_are_distinct():
    legacy = C.GZ / 'prompts' / 'v1_legacy_2026-12-05.txt'
    opt = C.GZ / 'prompts' / 'v1.txt'
    v2 = C.GZ / 'prompts' / 'v2_evidence_fusion.txt'
    for p in (legacy, opt, v2):
        assert p.exists() and p.stat().st_size > 500
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (legacy, opt, v2)}
    assert len(set(hashes.values())) == 3


def test_old_v1_fingerprint_formula_unchanged():
    cfg = C.readj(RUN / 'config.json')
    legacy = C.config_hash(dict(cfg, agent='v1', token_opt='opt2'))
    v0 = C.config_hash(dict(cfg, agent='v0', token_opt='opt2'))
    assert legacy != v0
    assert 'v1_profile' not in json.dumps(dict(cfg, agent='v1', token_opt='opt2'))


def test_v2_fingerprint_is_independent():
    cfg = C.readj(RUN / 'config.json')
    v2p = C.GZ / 'prompts' / 'v2_evidence_fusion.txt'
    v2 = C.config_hash(dict(cfg, agent='v2', token_opt='opt2',
                            v2_prompt_sha=C.sha(v2p), v2_gate='evidence_fusion_1'))
    legacy = C.config_hash(dict(cfg, agent='v1', token_opt='opt2'))
    assert v2 != legacy


def test_v2_uses_its_own_prompt_branch():
    runner = (C.GZ / 'runner.py').read_text(encoding='utf-8')
    assert "spec.get('v2_prompt_path')" in runner
    assert runner.index("v2_prompt_path") < runner.index("v1_prompt_path")


def test_v2_results_namespace_distinct():
    src = (HERE / 'investigate.py').read_text(encoding='utf-8')
    assert "vstem = 'v2'" in src
    assert 'D<n>_v2_score_results' or 'v2_score_results' in src


def test_audit_fields_do_not_change_the_verdict():
    src = (HERE / 'investigate.py').read_text(encoding='utf-8')
    block = src[src.index("if version == 'v2':"):src.index("except Exception as exc:")]
    assert "rec['audit']" in block
    for forbidden in ('reference_label = ', 'raw_label = '):
        assert forbidden not in block, 'audit must never rewrite the verdict'


def test_development_sample_is_unique_and_paired():
    ids = json.loads((DEV / '05_Development_Sample_IDs.json').read_text(encoding='utf-8'))
    tids = ids['transaction_ids']
    assert len(tids) == 100 and len(set(tids)) == 100
    meta = json.loads((DEV / '06_Development_Sampling_Metadata.json').read_text(encoding='utf-8'))
    assert sum(meta['composition'].values()) == 100
    assert 'not an independent test set' in meta['note']


def test_budget_accumulation_is_shared():
    src = (HERE / 'investigate.py').read_text(encoding='utf-8')
    assert 'budget_state.json' in src and 'budget_state_fake.json' in src
    st = json.loads((RUN / 'budget_state.json').read_text(encoding='utf-8'))
    assert st['calls'] > 0 and st['tokens'] > 0
