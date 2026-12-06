"""Shared paths/utilities for the D-model V0/V1 investigation + feedback study.

Read-only w.r.t. M1/M2/M3/M4/MCP. Nothing here calls an LLM.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
GZ = PROJECT / 'M5' / 'grayzone_learning'
M1 = PROJECT / 'M1' / '7_Member1_Final_Handoff'
M3_OLD = PROJECT / 'M3_v2_DELIVERY'
D_ROOT = PROJECT / 'M3_score_v3' / 'D'
ROUTES = PROJECT / 'M5' / 'm3_score_followup' / 'routes_v1'
FEEDBACK = PROJECT / 'M5' / 'feedback'
RESULTS = HERE / 'results'
OFFICIAL_RESULTS = PROJECT / 'M5' / 'official_results'
sys.dont_write_bytecode = True
for p in (str(GZ), str(PROJECT / 'M5'), str(GZ.parent), str(GZ), str(PROJECT / 'M4'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

T_LOW = 0.052322803335413934
T_HIGH = 1.0
RULE_THRESHOLD_DISABLED = 101          # D's experimental router: no 30-point soft gate
SEED = 1001
RATIOS = (0.3, 0.5, 0.7, 1.0)
MAIN_RATIO = 0.7

HUMAN_CFG_PATH = HERE / 'configs' / 'human_feedback.json'
HUMAN_CFG_DEFAULTS = dict(seed=1001, p_correct_fraud=0.70, p_correct_normal=0.70,
                          p_accept_ai_when_human_wrong=0.70,
                          p_yield_when_human_right_ai_wrong=0.30)


def human_cfg() -> dict:
    """Load the single, editable human-feedback configuration (no duplicated constants)."""
    cfg = dict(HUMAN_CFG_DEFAULTS)
    if HUMAN_CFG_PATH.exists():
        loaded = json.loads(HUMAN_CFG_PATH.read_text(encoding='utf-8-sig'))
        cfg.update({k: v for k, v in loaded.items() if k != 'note'})
    return cfg


def human_cfg_hash(cfg: dict | None = None) -> str:
    cfg = cfg or human_cfg()
    body = {k: v for k, v in cfg.items() if k != 'note'}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:10]


HUMAN_CFG = human_cfg()


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def readj(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def dumpj(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str),
                 encoding='utf-8')


def run_dir(run_id: str) -> Path:
    d = RESULTS / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def delivery():
    """Frozen M3 delivery helpers (feature builder + Encoder + scoring)."""
    if str(M3_OLD) not in sys.path:
        sys.path.insert(0, str(M3_OLD))
    spec = importlib.util.spec_from_file_location('df_delivery', M3_OLD / 'delivery.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def d_encoder():
    e = readj(D_ROOT / 'encoder.json')
    enc = delivery().Encoder()
    enc.columns, enc.cats, enc.maps = e['columns'], e['cats'], e['maps']
    return enc


def d_apply_cal(raw, cal):
    import numpy as np
    z = np.log(np.clip(raw, cal['clip'], 1 - cal['clip']) / (1 - np.clip(raw, cal['clip'], 1 - cal['clip'])))
    return 1 / (1 + np.exp(-(cal['coef'] * z + cal['intercept'])))


# ---------------------------------------------------------------- candidates
def dataset_name(dataset: str) -> str:
    return {'dataset1': 'D1', 'dataset2': 'D2', 'dataset3': 'D3'}[dataset]


def candidates(dataset: str) -> 'object':
    """D-model REVIEW_AGENT candidates (597 for D1) with calibrated p_b from the D predictions."""
    import pandas as pd
    tag = dataset_name(dataset)
    cand = pd.read_csv(ROUTES / f'{tag}_agent_candidates.csv')
    cand = cand[cand['D_route'] == 'REVIEW_AGENT'][['transaction_id']].copy()
    pred = pd.read_csv(ROUTES / f'{tag}_predictions.csv')
    cols = [c for c in ('transaction_id', 'D_p', 'rule_total', 'ground_truth') if c in pred.columns]
    out = cand.merge(pred[cols], on='transaction_id', how='left', validate='one_to_one')
    if out['D_p'].isna().any():
        raise ValueError(f'{dataset}: missing D probability for some candidates')
    return out.rename(columns={'D_p': 'p_b', 'ground_truth': 'gt_eval_only'})


def base_frame(dataset: str):
    """Test-split base features + provenance timestamps required by the frozen M3 input contract."""
    import pandas as pd
    root = GZ / 'data' / dataset / 'm1'
    d = pd.read_csv(root / 'data/test/base_features.csv', low_memory=False)
    prov = pd.read_csv(root / 'history/feature_provenance.csv', low_memory=False)
    cols = ['transaction_id', 'context_available_at_utc', 'warning_available_at_utc']
    return d.merge(prov[cols], on='transaction_id', validate='one_to_one')


def labels(dataset: str):
    import pandas as pd
    root = GZ / 'data' / dataset / 'm1'
    return pd.read_csv(root / 'data/test/labels.csv')[['transaction_id', 'is_fraud_synthetic']]


def rule_context(dataset: str):
    """Per-transaction rule score detail from the frozen M1 policy engine (real output)."""
    import importlib.util
    root = GZ / 'data' / dataset / 'm1'
    cfg = readj(root / 'decision_config_used.json')
    snap_src = M1 / 'code' / 'generator_snapshot' / 'src'
    if str(snap_src) not in sys.path:
        sys.path.insert(0, str(snap_src))
    from payment_risk.scenario_audit import load_csv
    spec = importlib.util.spec_from_file_location('df_rules', M1 / 'code' / 'policy_v1.2' / 'rules.py')
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    rows = {}
    for r in load_csv(root / 'data/test/base_features.csv'):
        res = rules.evaluate(r, cfg)
        rows[r['transaction_id']] = dict(
            total_score=res['total_score'], scene_scores=res['scene_scores'],
            rule_hits=[dict(rule_id=h['rule_id'], score=h['score'], evidence=h['evidence'])
                       for h in res['rule_hits']],
            interaction_ids=res['interaction_ids'], interaction_bonus=res['interaction_bonus'],
            missing_reasons=res['missing_reasons'], rule_action=res['action'])
    return rows


def input_payload(row: dict, ctx: dict, agent_input_keys) -> dict:
    """Agent input: original whitelisted fields + the shared score context. No labels, no GT."""
    payload = {k: row[k] for k in agent_input_keys if k in row}
    payload['score_context'] = ctx
    return payload


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# ---------------------------------------------------------------- D training design
SCENES = ('S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8')


def rule_rows(base_csv: Path, cfg_path: Path):
    """Frozen M1 rule detail for an arbitrary split file (train/validation)."""
    import importlib.util
    snap_src = M1 / 'code' / 'generator_snapshot' / 'src'
    if str(snap_src) not in sys.path:
        sys.path.insert(0, str(snap_src))
    from payment_risk.scenario_audit import load_csv
    cfg = readj(cfg_path)
    spec = importlib.util.spec_from_file_location('df_rules2', M1 / 'code' / 'policy_v1.2' / 'rules.py')
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    out = {}
    for r in load_csv(base_csv):
        res = rules.evaluate(r, cfg)
        hits = {h['rule_id']: h['score'] for h in res['rule_hits']}
        out[r['transaction_id']] = dict(total_score=res['total_score'],
                                        scenes=res['scene_scores'], hits=hits,
                                        interactions=res['interaction_ids'],
                                        bonus=res['interaction_bonus'],
                                        missing_reasons=res['missing_reasons'],
                                        action=res['action'])
    return out


def feature_vocabulary(rule_ids=None, interaction_ids=None):
    """Rule/interaction vocabulary required by the frozen D encoder (authoritative)."""
    cols = d_encoder().columns
    hits = [c[4:] for c in cols if c.startswith('hit_')]
    flags = [c[5:] for c in cols if c.startswith('flag_')]
    return (sorted(hits) if rule_ids is None else rule_ids,
            sorted(flags) if interaction_ids is None else interaction_ids)


def d_design(df, rules: dict, rule_ids: list | None = None, interaction_ids: list | None = None):
    """D feature design: frozen initial_context features + rule_total + rule_Sx + per-rule hit/points/flag + bonus."""
    import numpy as np
    import pandas as pd
    x, cats = delivery().features(delivery().validate_input(
        df.drop(columns=[c for c in ('is_fraud_synthetic', 'ground_truth') if c in df.columns]).copy()),
        'initial_context')
    rule_ids, interaction_ids = feature_vocabulary(rule_ids, interaction_ids)
    idx = df['transaction_id'].tolist()
    extra = pd.DataFrame(index=df.index)
    extra['rule_total'] = [rules[t]['total_score'] for t in idx]
    for s in SCENES:
        extra[f'rule_{s}'] = [rules[t]['scenes'][s] for t in idx]
    for rid in rule_ids:
        extra[f'hit_{rid}'] = [rules[t]['hits'].get(rid, 0) for t in idx]
        extra[f'points_{rid}'] = [1.0 if rid in rules[t]['hits'] else 0.0 for t in idx]
    for iid in interaction_ids:
        extra[f'flag_{iid}'] = [1.0 if iid in rules[t]['interactions'] else 0.0 for t in idx]
    extra['interaction_bonus'] = [rules[t]['bonus'] for t in idx]
    return pd.concat([x.reset_index(drop=True), extra.reset_index(drop=True)], axis=1), cats
