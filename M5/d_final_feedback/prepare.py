"""prepare: verify D candidates/scores/probabilities and write the frozen D1 candidate set.

No API calls. Reuses the frozen M1 rule engine and the D model artefacts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402

SOURCE_FILES = [
    C.D_ROOT / 'booster.txt', C.D_ROOT / 'encoder.json', C.D_ROOT / 'calibration.json',
    C.D_ROOT / 'thresholds.json', C.ROUTES / 'D1_agent_candidates.csv',
    C.ROUTES / 'D1_predictions.csv', C.M3_OLD / 'evidence/training_account_split.csv',
    C.M1 / 'code/policy_v1.2/rules.py', C.M1 / 'code/policy_v1.2/config.json',
]


def build_context(ds: str) -> tuple[pd.DataFrame, dict]:
    cand = C.candidates(ds)
    ctx = C.rule_context(ds)
    base = C.base_frame(ds).set_index('transaction_id')
    rows = []
    for r in cand.itertuples(index=False):
        c = ctx[r.transaction_id]
        b = base.loc[r.transaction_id]
        rows.append(dict(
            transaction_id=r.transaction_id, p_b=float(r.p_b), total_score=int(c['total_score']),
            scene_scores=c['scene_scores'], rule_hits=c['rule_hits'],
            interaction_ids=c['interaction_ids'], interaction_bonus=c['interaction_bonus'],
            missing_reasons=c['missing_reasons'],
            transaction=dict(amount=float(b['amount']), currency=str(b['currency']),
                             timestamp=str(b['decision_time_utc']),
                             beneficiary_id=str(b['beneficiary_id_hash']),
                             device_id=str(b['device_id_hash']),
                             country=str(b.get('ip_country', '')),
                             history_txn_count=float(b['history_txn_count'])),
        ))
    return cand, {x['transaction_id']: x for x in rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', default='d_final_1001')
    ap.add_argument('--dataset', default='dataset1')
    a = ap.parse_args(argv)
    out = C.run_dir(a.run_id)
    cand, ctx = build_context(a.dataset)
    # integrity checks -------------------------------------------------
    assert cand.transaction_id.is_unique, 'duplicate candidate ids'
    assert len(cand) == 597, f'expected 597 D1 candidates, got {len(cand)}'
    assert ((cand.p_b >= C.T_LOW) & (cand.p_b <= C.T_HIGH)).all(), 'candidate outside [T_low,T_high]'
    for tid, c in ctx.items():
        scored_sum = sum(c['scene_scores'].values()) + c['interaction_bonus']
        assert c['total_score'] == min(100, scored_sum), f'{tid}: total_score inconsistent with scenes+bonus'
        for h in c['rule_hits']:
            assert h['rule_id'].startswith('S'), f'{tid}: unexpected rule id'
    cand.to_csv(out / 'D1_candidates.csv', index=False)
    with (out / 'D1_score_context.jsonl').open('w', encoding='utf-8') as f:
        for tid in cand.transaction_id:
            f.write(json.dumps(ctx[tid], ensure_ascii=False) + '\n')
    # budget estimate ---------------------------------------------------
    history = Path(C.RESULTS) / 'd_final_1001' / 'api_usage.jsonl'
    est = dict(tasks=len(cand) * 2, agents=['v0-score', 'v1-score'],
               est_llm_calls=len(cand) * 2 * 3, est_calls_note='<=3 LLM turns per task (2 plan + 1 finalize)',
               est_input_tokens=len(cand) * 2 * 12000, est_output_tokens=len(cand) * 2 * 700,
               hard_budget_suggest=dict(max_api_calls=len(cand) * 2 * 3 + 60,
                                        max_tokens=(len(cand) * 2 * 13000)))
    C.dumpj(out / 'config.json', dict(
        run_id=a.run_id, dataset=a.dataset, model='D', t_low=C.T_LOW, t_high=C.T_HIGH,
        rule_threshold=C.RULE_THRESHOLD_DISABLED, seed=C.SEED, ratios=C.RATIOS, main_ratio=C.MAIN_RATIO,
        human_cfg=C.HUMAN_CFG, agents=['v0-score', 'v1-score'], budget=est,
        note='Research only; M1/M2/M3/M4 unchanged; no LLM in this stage.'))
    C.dumpj(out / 'source_hashes.json', {str(p.relative_to(C.PROJECT)): C.sha(p) for p in SOURCE_FILES})
    C.dumpj(out / 'status.json', dict(prepare='done', investigate='pending', evaluate='pending',
                                     learn='pending', report='pending', candidates=len(cand)))
    print(json.dumps(dict(candidates=len(cand), fraud=int(cand.gt_eval_only.sum()),
                          band=int(((cand.p_b >= C.T_LOW) & (cand.p_b <= C.T_HIGH)).sum()),
                          est_tasks=est['tasks'], est_llm_calls=est['est_llm_calls'],
                          out=str(out)), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
