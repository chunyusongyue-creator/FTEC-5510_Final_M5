"""Official three-dataset, two-round AI-assisted feedback pipeline.

Stages (all offline except `investigate`):
    generate    build New D1/D2/D3 from the frozen M1 generator (seeds 20261211/12/13)
    prepare-r1  D-score New D1, route, build the shared score context + candidate list
    evaluate-agent  agent metrics for a completed round
    learn-r1    12 feedback models on New D1 feedback -> predictions on New D2
    prepare-r2  D-score New D2 on the frozen common pool (same for all groups)
    learn-r2    cumulative D1+D2 feedback -> 12 models -> predictions on New D3
    final-test  Original M3, G0 and the 24 feedback models on New D3
    m3-report   ML-only report for Original M3 vs D on all three datasets

No LLM call happens outside `investigate`, which reuses M5/d_final_feedback/investigate.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402
import learn as L  # noqa: E402

OFFICIAL = C.PROJECT / 'M5' / 'official_datasets'
RESULTS = C.PROJECT / 'M5' / 'official_results'
SEEDS = {'new_d1': 20261211, 'new_d2': 20261212, 'new_d3': 20261213}
RATIOS = C.RATIOS
TAGS = L.RATIO_TAGS


# ---------------------------------------------------------------- stage: generate
def _dataset(name: str) -> Path:
    return OFFICIAL / name / 'm1'


def generate(run_id: str) -> int:
    used = set()
    for p in (C.GZ / 'data').glob('*/summary.json'):
        try:
            used.add(int(json.loads(p.read_text(encoding='utf-8'))['seed']))
        except Exception:  # noqa: BLE001
            pass
    for name, seed in SEEDS.items():
        if seed in used:
            raise SystemExit(f'seed {seed} already used by a historical dataset; stop')
    import sys as _sys
    from pathlib import Path as _Path
    _old_common = _sys.modules.pop('common', None)
    _old_path = list(_sys.path)
    try:
        _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / 'grayzone_learning'))
        from adapters import m1_source
    finally:
        _sys.path[:] = _old_path
        if _old_common is not None:
            _sys.modules['common'] = _old_common
        else:
            _sys.modules.pop('common', None)
    import importlib
    DATASETS = m1_source.DATASETS
    ids = {}
    for name, seed in SEEDS.items():
        DATASETS[name] = {'seed': seed, 'role': 'official_test'}
        target = OFFICIAL / name
        if (_dataset(name) / 'data/test/base_features.csv').exists():
            print(f'{name}: already generated, reusing')
        else:
            m1_source.generate_dataset(name, overwrite=False)
            target.mkdir(parents=True, exist_ok=True)
            src = C.GZ / 'data' / name / 'm1'
            if (target / 'm1').exists():
                shutil.rmtree(target / 'm1')
            shutil.move(str(src), str(target / 'm1'))
        root = _dataset(name)
        db = OFFICIAL / name / 'hist.db'
        if not db.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location('official_db_builder', C.PROJECT / 'MCP' / 'build_db.py')
            builder = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(builder)
            builder.build(root / 'history', db)
        files = ['data/test/base_features.csv', 'data/test/context_features.csv',
                 'data/test/labels.csv', 'results/test/A_v1.2_initial_decisions.csv',
                 'config_used.json', 'decision_config_used.json']
        missing = [f for f in files if not (root / f).exists()]
        if missing:
            raise SystemExit(f'{name}: missing {missing}')
        lab = pd.read_csv(root / 'data/test/labels.csv')
        base = pd.read_csv(root / 'data/test/base_features.csv', usecols=['transaction_id'])
        if len(base) != 6000 or not base.transaction_id.is_unique:
            raise SystemExit(f'{name}: expected 6000 unique rows, got {len(base)}')
        ids[name] = set(base.transaction_id)
        files = files + ['../hist.db']
        hashes = {f: C.sha(root / f) for f in files}
        C.dumpj(target / 'DATASET_MANIFEST.json', dict(
            dataset=name, seed=seed, rows=len(base), fraud=int(lab.is_fraud_synthetic.sum()),
            generator='M1 frozen generator_snapshot (seed-only change)',
            policy='M1 policy_v1.2', files=hashes,
            hist_db=str(db), note='Official research data; no model-based selection.'))
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if ids[a] & ids[b]:
                raise SystemExit(f'id overlap between {a} and {b}')
    for other in ('dataset1', 'dataset2', 'dataset3'):
        p = C.GZ / 'data' / other / 'm1/data/test/base_features.csv'
        if p.exists():
            prev = set(pd.read_csv(p, usecols=['transaction_id']).transaction_id)
            for n in names:
                if ids[n] & prev:
                    raise SystemExit(f'id overlap {n} with historical {other}')
    C.dumpj(RESULTS / run_id / 'dataset_manifest.json',
            dict(seeds=SEEDS, datasets={n: dict(rows=len(ids[n])) for n in names}))
    print(json.dumps({'generated': names, 'seeds': SEEDS}, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- D scoring
def _rules(name: str) -> dict:
    root = _dataset(name)
    return C.rule_rows(root / 'data/test/base_features.csv', root / 'decision_config_used.json')


def _design(name: str, rules: dict):
    root = _dataset(name)
    base = pd.read_csv(root / 'data/test/base_features.csv', low_memory=False)
    prov = pd.read_csv(root / 'history/feature_provenance.csv')
    base = base.merge(prov[['transaction_id', 'context_available_at_utc',
                            'warning_available_at_utc']], on='transaction_id', validate='one_to_one')
    x, cats = C.d_design(base, rules)   # vocabulary from the frozen encoder
    return base, x, cats


def frozen_d_probs(name: str) -> dict:
    """Probabilities from the frozen D artefacts (booster + encoder + Platt + threshold)."""
    frame = score_d(name)
    thr = float(C.readj(C.D_ROOT / 'thresholds.json')['thresholds']['B']['t_low'])
    return dict(p=frame.set_index('transaction_id').p_b, t_low=thr,
                route=frame.set_index('transaction_id').route)


def score_d(name: str, rules: dict | None = None) -> pd.DataFrame:
    """Frozen D probability + route for one official dataset."""
    import lightgbm as lgb
    rules = rules or _rules(name)
    base, x, _ = _design(name, rules)
    enc = C.d_encoder()
    raw = lgb.Booster(model_file=str(C.D_ROOT / 'booster.txt')).predict(enc.transform(x), num_threads=2)
    p = C.d_apply_cal(raw, C.readj(C.D_ROOT / 'calibration.json'))
    mandatory = np.array([bool(rules[t]['missing_reasons']) for t in base.transaction_id]) | \
        (base.history_txn_count.to_numpy() < 20)
    agent = (p >= C.T_LOW) & (p <= C.T_HIGH) & ~mandatory
    decision = np.array(['PASS'] * len(base), dtype=object)
    decision[mandatory] = 'REVIEW_HUMAN'
    decision[agent] = 'REVIEW_AGENT'
    out = pd.DataFrame(dict(transaction_id=base.transaction_id, p_b=p, route=decision,
                            mandatory=mandatory, total_score=[rules[t]['total_score'] for t in base.transaction_id]))
    lab = pd.read_csv(_dataset(name) / 'data/test/labels.csv')[['transaction_id', 'is_fraud_synthetic']]
    return out.merge(lab, on='transaction_id')


def _ensure_config(out: Path, run_id: str) -> None:
    cfg_path = out / 'config.json'
    if cfg_path.exists():
        return
    C.dumpj(cfg_path, dict(
        run_id=run_id, pipeline='official', model='D', t_low=C.T_LOW, t_high=C.T_HIGH,
        rule_threshold=C.RULE_THRESHOLD_DISABLED, seed=C.SEED, ratios=list(C.RATIOS),
        main_ratio=C.MAIN_RATIO, human_cfg=C.HUMAN_CFG,
        datasets={k: v for k, v in SEEDS.items()},
        note='Official pipeline config; agents V0-score/V1-score share score context and ML probability.'))


def _frame_with_prov(name: str):
    """Base features + provenance timestamps (required by the frozen M3 input contract)."""
    root = _dataset(name)
    base = pd.read_csv(root / 'data/test/base_features.csv', low_memory=False)
    prov = pd.read_csv(root / 'history/feature_provenance.csv')
    return base.merge(prov[['transaction_id', 'context_available_at_utc',
                            'warning_available_at_utc']], on='transaction_id', validate='one_to_one')


def prepare_round(run_id: str, round_no: int, name: str) -> int:
    out = RESULTS / run_id
    out.mkdir(parents=True, exist_ok=True)
    _ensure_config(out, run_id)
    pred = score_d(name)
    tag = f'D{round_no}'
    pred.to_csv(out / f'{tag}_predictions.csv', index=False)
    cand = pred[pred.route == 'REVIEW_AGENT'].reset_index(drop=True)
    cand[['transaction_id', 'p_b', 'total_score']].rename(columns={'p_b': 'D_p'}).assign(
        D_route='REVIEW_AGENT').to_csv(out / f'{tag}_agent_candidates.csv', index=False)
    rules = _rules(name)
    with (out / f'{tag}_score_context.jsonl').open('w', encoding='utf-8') as f:
        base = pd.read_csv(_dataset(name) / 'data/test/base_features.csv', low_memory=False).set_index('transaction_id')
        for tid in cand.transaction_id:
            r = rules[tid]
            b = base.loc[tid]
            f.write(json.dumps(dict(transaction_id=tid, p_b=float(pred.set_index('transaction_id').loc[tid, 'p_b']),
                                    total_score=r['total_score'], scene_scores=r['scenes'],
                                    rule_hits=[dict(rule_id=k, score=v) for k, v in r['hits'].items()],
                                    interaction_ids=r['interactions'], interaction_bonus=r['bonus'],
                                    missing_reasons=r['missing_reasons'],
                                    transaction=dict(amount=float(b['amount']), currency=str(b['currency']),
                                                     timestamp=str(b['decision_time_utc']),
                                                     beneficiary_id=str(b['beneficiary_id_hash']),
                                                     device_id=str(b['device_id_hash']),
                                                     country=str(b.get('ip_country', '')),
                                                     history_txn_count=float(b['history_txn_count']))),
                               ensure_ascii=False) + '\n')
    st = out / 'status.json'
    status = json.loads(st.read_text(encoding='utf-8')) if st.exists() else {}
    status[f'prepare_{tag}'] = dict(dataset=name, candidates=int(len(cand)),
                                    fraud=int(cand.is_fraud_synthetic.sum()),
                                    routes=pred.route.value_counts().to_dict())
    C.dumpj(st, status)
    print(json.dumps({tag: status[f'prepare_{tag}']}, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- feedback helpers
def sampling_cfg() -> dict:
    p = C.HERE / 'configs' / 'sampling.json'
    return C.readj(p) if p.exists() else dict(strategy='v1_verdict', version='sv0', seed=C.SEED)


V1_LEGACY_HASH = '9cda27d457fef7eb8b0a8f1bce52d685021c8c1b04b2ca6af7ea5e3f32eef93c'


def v1_source_dir(out: Path, tag: str) -> Path:
    """Frozen Legacy-V1 opt2 results. Overridable only for a different declared profile."""
    import os
    prof = os.environ.get('M5_V1_PROFILE', 'legacy')
    if prof == 'opt':
        return out / f'{tag}_v1_v1opt_score_results'
    return out / f'{tag}_opt2_v1_score_results'


def _v1_verdicts(out: Path, tag: str) -> dict:
    src = v1_source_dir(out, tag)
    d = {}
    for p in sorted(src.glob('*.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        d[r['transaction_id']] = r['reference_label']
    return d


def v1_usage_stats(out: Path, tag: str) -> dict:
    """Separate valid judgements from technical failures; never merge the two."""
    src = v1_source_dir(out, tag)
    stats = dict(dir=str(src), records=0, normal=0, fraud=0, uncertain_valid=0,
                 technical_failures=0, config_hash_mismatch=0, hash_expected=V1_LEGACY_HASH)
    for p in sorted(src.glob('*.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        stats['records'] += 1
        if r.get('config_hash') != V1_LEGACY_HASH:
            stats['config_hash_mismatch'] += 1
        label = str(r.get('reference_label', '')).upper()
        if r.get('error'):
            stats['technical_failures'] += 1          # stored as UNCERTAIN but counted apart
        elif label == 'NORMAL':
            stats['normal'] += 1
        elif label == 'FRAUD':
            stats['fraud'] += 1
        elif label == 'UNCERTAIN':
            stats['uncertain_valid'] += 1
    return stats


def _round_feedback(out: Path, tag: str, rounds: list[tuple[str, Path]]) -> tuple[pd.DataFrame, dict, dict]:
    """Simulated labels + nested samples for one round; returns frame, samples, stats."""
    pred = pd.read_csv(out / f'{tag}_predictions.csv').set_index('transaction_id')
    v1 = _v1_verdicts(out, tag)
    ids = [t for t in pred.index if t in v1]
    frame = pd.DataFrame(dict(ground_truth=pred.loc[ids, 'is_fraud_synthetic'].astype(int),
                              v1_verdict=[v1[t] for t in ids]), index=ids)
    cfg = C.human_cfg()
    sim, stats = L.simulate(frame.ground_truth, frame.v1_verdict, cfg.get('seed', C.SEED), cfg)
    frame = sim.copy()
    scfg = sampling_cfg()
    if scfg['strategy'] == 'outcome_stratified':
        frame['cell'] = [L.outcome_cell(str(g), h, a) for g, h, a in
                         zip(frame.ground_truth, frame.initial_human_label,
                             frame.assisted_human_label)]
        active = tuple(float(r) for r in scfg.get('active_ratios', list(C.RATIOS)))
        samples, smeta = L.outcome_stratified_samples(frame, scfg['seed'], active,
                                                      {float(k): v for k, v in scfg['ratios'].items()})
        frame['stratum'] = frame['cell']
    else:
        frame['stratum'] = [L.stratum(v, h) for v, h in
                            zip(frame.v1_verdict, frame.initial_human_label)]
        samples, smeta = L.nested_samples(frame, scfg['seed'])
        smeta = dict(cells={k: len(v) for k, v in
                            frame.stratum.value_counts().items()})
    L.check_nested(samples)
    return frame, samples, dict(order={k: int(v) for k, v in
                                          frame.stratum.value_counts().items()},
                                sampling=dict(strategy=scfg['strategy'], version=scfg['version'],
                                              seed=scfg['seed'], cells=smeta.get('cells'),
                                              quota=smeta.get('quota'),
                                              totals=smeta.get('totals')),
                                human_cfg=cfg, human_cfg_hash=C.human_cfg_hash(cfg),
                                v1_usage=v1_usage_stats(out, tag),
                                technical_failures_kept=int(sum(1 for t in ids
                                                               if v1[t] == 'UNCERTAIN')))


def _train_group(tr: L.Trainer, extra: pd.DataFrame, rules: dict):
    return tr.train_predict(extra if len(extra) else None, rules)




def training_readiness(out: Path, tag: str, versions: tuple[str, ...] = ('v1',)) -> dict:
    """Per-transaction admission check for feedback training.

    Every expected candidate must appear exactly once, either as a real fingerprinted judgement or
    as a recorded terminal technical failure. Missing / duplicated / extra / mis-labelled records
    block training. Counts alone are never accepted.
    """
    empty = dict(ready=False, expected=0, valid=0, technical_failures=0, pending=0,
                 fingerprint_mismatch=0, missing=0, duplicates=0, extra=0, field_errors=0,
                 ids_ok=False, reason='')
    cand = out / f'{tag}_agent_candidates.csv'
    if not cand.exists():
        return dict(empty, reason=f'missing {cand.name}')
    expected_ids = [str(x).strip() for x in pd.read_csv(cand).transaction_id]
    if len(expected_ids) != len(set(expected_ids)):
        return dict(empty, expected=len(expected_ids), reason='duplicate ids in candidate list')
    expected = set(expected_ids)
    src = v1_source_dir(out, tag)
    if not src.exists():
        return dict(empty, expected=len(expected), reason=f'missing results directory {src.name}')

    seen: dict[str, int] = {}
    valid = failed = 0
    mismatch_ids, bad_field_ids = [], []
    required = ('transaction_id', 'version', 'reference_label', 'mode', 'config_hash',
                'optimization_version')
    for f in sorted(src.glob('*.json')):
        try:
            r = json.loads(f.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            bad_field_ids.append(f.stem)
            continue
        tid = str(r.get('transaction_id', '')).strip()
        if not tid or tid != f.stem:
            bad_field_ids.append(f.stem)          # identity mismatch between file name and record
            continue
        if any(k not in r for k in required):
            bad_field_ids.append(tid)
            continue
        seen[tid] = seen.get(tid, 0) + 1
        if r.get('config_hash') != V1_LEGACY_HASH or r.get('mode') != 'real_llm':
            mismatch_ids.append(tid)
            continue
        if r.get('error'):
            if not str(r.get('error')).strip():
                bad_field_ids.append(tid)
            else:
                failed += 1
            continue
        label = str(r.get('reference_label', '')).upper()
        if label in ('NORMAL', 'FRAUD', 'UNCERTAIN'):
            valid += 1
        else:
            bad_field_ids.append(tid)
    dup_ids = [t for t, n in seen.items() if n > 1]
    missing_ids = sorted(expected - set(seen))
    extra_ids = sorted(set(seen) - expected)
    pending = len(missing_ids) + len(dup_ids) + len(bad_field_ids)
    ok = (pending == 0 and not mismatch_ids and not extra_ids)
    return dict(ready=ok, expected=len(expected), valid=valid, technical_failures=failed,
                pending=pending, fingerprint_mismatch=len(mismatch_ids),
                missing=len(missing_ids), duplicates=len(dup_ids), extra=len(extra_ids),
                field_errors=len(bad_field_ids), ids_ok=(not missing_ids and not extra_ids),
                reason='ok' if ok else (
                    'fingerprint mismatch' if mismatch_ids else
                    'extra records' if extra_ids else
                    f'{pending} task(s) missing/invalid'))


def store_dir(out: Path) -> Path:
    """Single directory of the active (human config x sampling strategy) experiment."""
    scfg = sampling_cfg()
    return out / f"human_{C.human_cfg_hash()}_{scfg['strategy']}-{scfg['version']}"


def learn_round(run_id: str, round_no: int, train_tag: str, target_name: str,
                prev: tuple[str, Path] | None, quick: bool = False,
                accept_failures: bool = False) -> int:
    out = RESULTS / run_id
    cfg = C.human_cfg()
    htag = C.human_cfg_hash(cfg)
    scfg = sampling_cfg()
    stag = f"{scfg['strategy']}-{scfg['version']}"
    store = out / f'human_{htag}_{stag}'          # independent directory per human-parameter set
    store.mkdir(parents=True, exist_ok=True)
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    need = f'prepare_{train_tag}'
    if need not in st:
        raise SystemExit(f'run {need} first')
    readiness = training_readiness(out, train_tag)
    accepted = bool(accept_failures)
    if not readiness['ready']:
        raise SystemExit(f"learn blocked: {readiness['reason']} "
                         f"(expected={readiness['expected']}, valid={readiness['valid']}, "
                         f"terminal failures={readiness['technical_failures']})")
    if readiness['technical_failures'] and not accepted:
        raise SystemExit(f"learn blocked: {readiness['technical_failures']} terminal technical "
                         "failure(s) present; re-run with --accept-technical-failures to confirm "
                         "you accept them as human-fallback records (they are never counted as AI success)")
    if round_no == 2:
        prev_ready = training_readiness(out, 'D1')
        if not prev_ready['ready']:
            raise SystemExit(f"round 2 blocked: round-1 data not ready ({prev_ready['reason']})")
    if round_no == 2 and 'learn_r1' not in st:
        raise SystemExit('round 2 requires round 1 to be saved first')
    frame, samples, meta = _round_feedback(out, train_tag, [])
    # report only the ratios this run actually sampled (the main experiment ships 70% only)
    active = sorted(samples)
    (store / 'sampling_summary.csv').write_text(
        'ratio,cell,target_quota,actual\n' + ''.join(
            f'{r},{c},{meta["sampling"]["quota"][str(r)][c]},'
            f'{sum(1 for t in samples[r] if frame.loc[t, "cell"] == c)}\n'
            for r in active for c in L.OUTCOME_CELLS), encoding='utf-8')
    simulation_path = store / f'{train_tag}_human_simulation.csv'
    frame.to_csv(simulation_path)
    C.dumpj(store / 'sampling_config.json',
            dict(sampling=meta['sampling'], human_cfg=cfg, human_cfg_hash=htag,
                 human_simulation_sha256=C.sha(simulation_path),
                 caveat='outcome_stratified uses ground-truth-derived cells: offline controlled '
                        'experiment only, not production sample selection.'))
    (store / f'{train_tag}_feedback_ids.json').write_text(
        json.dumps({TAGS[r]: ids for r, ids in samples.items()}, ensure_ascii=False), encoding='utf-8')
    tr = L.Trainer()
    (store / 'predictions').mkdir(parents=True, exist_ok=True)
    tname = train_tag.lower().replace('d1', 'new_d1').replace('d2', 'new_d2')
    base = _frame_with_prov(tname).set_index('transaction_id')
    rules = _rules(train_tag.lower().replace('d1', 'new_d1').replace('d2', 'new_d2'))
    prev_frame, prev_samples = None, None
    if prev is not None:
        ptag, _ = prev
        prev_simulation_path = store / f'{ptag}_human_simulation.csv'
        prev_ids_path = store / f'{ptag}_feedback_ids.json'

        if not prev_simulation_path.exists() or not prev_ids_path.exists():
            raise SystemExit(
                'Round 2 requires Round 1 feedback from the same experiment namespace'
            )

        prev_frame = pd.read_csv(prev_simulation_path, index_col=0)
        prev_raw = json.loads(prev_ids_path.read_text(encoding='utf-8'))
        prev_samples = {}

        for key, value in prev_raw.items():
            ratio = float(key)
            if ratio > 1:
                ratio /= 100.0
            if ratio in prev_samples:
                raise ValueError(f'Duplicate feedback ratio: {ratio}')
            prev_samples[ratio] = value

        for ratio in samples:
            if ratio not in prev_samples:
                raise SystemExit(f'Missing Round 1 feedback ratio: {ratio}')
        prev_base = _frame_with_prov(ptag.lower().replace('d1', 'new_d1')).set_index('transaction_id')
        prev_rules = _rules(ptag.lower().replace('d1', 'new_d1'))
    target_pred = pd.read_csv(out / f'{target_name}_predictions.csv') if (out / f'{target_name}_predictions.csv').exists() else None
    results = []
    scfg = sampling_cfg()
    active = tuple(float(r) for r in scfg.get('active_ratios', list(RATIOS)))
    combos = [(g, c, r) for g, c in (('G1', 'initial_human_label'), ('G2', 'assisted_human_label'),
                                     ('G3', 'ground_truth')) for r in active]
    if quick:
        combos = [('G2', 'assisted_human_label', active[-1])]
    for grp, col, r in combos:
            frames, rs = [], {}
            ids = samples[r]
            sub = base.loc[ids].reset_index()
            sub['is_fraud_synthetic'] = [1 if frame.loc[i, col] == 'FRAUD' else 0 for i in ids]
            frames.append(sub)
            rs.update({i: rules[i] for i in ids})
            if prev is not None:
                pids = prev_samples[r]
                psub = prev_base.loc[pids].reset_index()
                psub['is_fraud_synthetic'] = [1 if prev_frame.loc[i, col] == 'FRAUD' else 0 for i in pids]
                frames.append(psub)
                rs.update({i: prev_rules[i] for i in pids})
            extra = pd.concat(frames, ignore_index=True)
            tag = f'{grp}-R{round_no}-{TAGS[r]}'
            res = tr.train_predict(extra, rs)
            folder = store / 'models' / tag
            folder.mkdir(parents=True, exist_ok=True)
            res['model'].booster_.save_model(str(folder / 'booster.txt'))
            C.dumpj(folder / 'calibration.json', dict(kind='platt_on_clipped_logit', clip=1e-6,
                                                       coef=float(res['cal'].coef_[0, 0]),
                                                       intercept=float(res['cal'].intercept_[0])))
            C.dumpj(folder / 'thresholds.json', dict(thresholds={'B': {'t_low': res['t_low'], 't_high': C.T_HIGH}}))
            C.dumpj(folder / 'training_config.json', dict(group=grp, ratio=r, round=round_no,
                                                           feedback_ids=list(map(str, ids)) +
                                                           (list(map(str, prev_samples[r])) if prev else []),
                                                           params=tr.params))
            p_target, gt_target = predict_official(tr, res, target_name)
            pd.DataFrame({'transaction_id': gt_target.index, 'p_b': p_target}).to_csv(
                store / 'predictions' / f'{tag}_{target_name}.csv', index=False)
            mandatory_t = Trainer_mandatory(tr, target_name)
            results.append(dict(model=tag, group=grp, ratio=r, round=round_no,
                                t_low=res['t_low'], n_feedback=int(len(extra)),
                                **L.ml_eval(p_target, res['t_low'], gt_target.to_numpy()),
                                **L.route_eval(p_target, res['t_low'], gt_target.to_numpy(), mandatory_t)))
    pd.DataFrame(results).to_csv(store / f'learn_r{round_no}_metrics.csv', index=False)
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    st[f'learn_r{round_no}'] = dict(models=len(results), target=target_name,
                                    feedback_meta=meta, seed=C.SEED,
                                    human_cfg_hash=htag, store=str(store.relative_to(out)),
                                    readiness=readiness, technical_failures_accepted=accepted)
    C.dumpj(out / 'status.json', st)
    print(json.dumps({'round': round_no, 'models': len(results), 'target': target_name}))
    return 0



# ---------------------------------------------------------------- frozen model loading
def encoder_from_json(path: Path):
    """Rebuild the exact training-time encoder from the saved columns/cats/maps."""
    e = C.readj(path)
    enc = C.delivery().Encoder()
    enc.columns, enc.cats, enc.maps = e['columns'], e['cats'], e['maps']
    return enc


def _feedback_inputs(tag: str, store: Path):
    """Rebuild exactly the (frame, rules) that learn_round fed to the encoder for this model."""
    grp = tag.split('-')[0]
    rnd = int(tag.split('-')[1].replace('R', ''))
    ratio_tag = tag.rsplit('-', 1)[1]                      # '70'
    col = {'G1': 'initial_human_label', 'G2': 'assisted_human_label', 'G3': 'ground_truth'}[grp]
    frames, rules = [], {}
    for ptag, dname in ((['D1'] if rnd == 1 else ['D1', 'D2'])):
        pass
    for ptag in (['D1'] if rnd == 1 else ['D1', 'D2']):
        dname = {'D1': 'new_d1', 'D2': 'new_d2'}[ptag]
        sim = pd.read_csv(store / f'{ptag}_human_simulation.csv', index_col=0)
        fid = json.loads((store / f'{ptag}_feedback_ids.json').read_text(encoding='utf-8'))
        sel = fid[ratio_tag] if isinstance(fid, dict) else fid
        base = _frame_with_prov(dname).set_index('transaction_id')
        sub = base.loc[sel].reset_index()
        sub['is_fraud_synthetic'] = [1 if sim.loc[t, col] == 'FRAUD' else 0 for t in sel]
        frames.append(sub)
        rules.update({t: r for t, r in _rules(dname).items() if t in set(sel)})
    return pd.concat(frames, ignore_index=True), rules


def rebuild_training_encoder(tag: str, booster, store: Path):
    """Reconstruct the encoder exactly as learn.py:236 fitted it, and prove compatibility."""
    tr = L.Trainer()
    extra, extra_rules = _feedback_inputs(tag, store)
    fit = pd.concat([tr.fit, extra], ignore_index=True)
    rules = dict(tr.rules_tr)
    rules.update(extra_rules)
    x, cats = C.d_design(fit, rules, tr.rule_ids, tr.inter_ids)
    enc = C.delivery().Encoder().fit(x.iloc[:len(tr.fit)], cats)
    # compatibility is proven by reproducing the model's own saved D2 predictions, not by
    # trusting a header count (LightGBM stores generic Column_N names for matrix input)
    d2_path = next((c for c in (store / 'predictions' / f'{tag}_new_d2.csv',
                                store / 'predictions' / f'{tag}_D2.csv') if c.exists()), None)
    if d2_path is not None:
        ref = pd.read_csv(d2_path).set_index('transaction_id').p_b
        base_d2, x_d2, _, _ = _official_frame(tr, 'new_d2')
        raw = booster.predict(enc.transform(x_d2), num_threads=2)
        z = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
        cal = C.readj(store / 'models' / tag / 'calibration.json')
        p_d2 = 1 / (1 + np.exp(-(cal['coef'] * z + cal['intercept'])))
        got = pd.Series(p_d2, index=base_d2.transaction_id).loc[ref.index]
        delta = float(np.max(np.abs(got.to_numpy() - ref.to_numpy())))
        if delta > 1e-6:
            raise SystemExit(f'{tag}: encoder incompatible — rebuilt D2 predictions differ from '
                             f'the saved ones by {delta:.3g}; refusing to run D3 inference')
        C.dumpj(store / 'models' / tag / 'encoder_verification.json',
                dict(columns=len(enc.columns), booster_num_feature=int(booster.num_feature()),
                     d2_reproduction_max_abs_delta=delta, status='verified'))
    C.dumpj(store / 'models' / tag / 'encoder_rebuilt.json',
            dict(columns=enc.columns, cats=enc.cats, maps=enc.maps,
                 note='rebuilt with the same fit rows + feedback rows as learn.py:236; '
                      'column count verified against booster.num_feature()'))
    return enc


def load_saved_model(tag: str, store: Path) -> dict:
    import lightgbm as lgb
    folder = store / 'models' / tag
    for name in ('booster.txt', 'calibration.json', 'thresholds.json'):
        if not (folder / name).exists():
            raise SystemExit(f'{tag}: missing saved artefact {name}; refusing to guess')
    cal = C.readj(folder / 'calibration.json')
    booster = lgb.Booster(model_file=str(folder / 'booster.txt'))
    enc_path = folder / 'encoder.json'
    enc = encoder_from_json(enc_path) if enc_path.exists() else rebuild_training_encoder(
        tag, booster, store)
    return dict(tag=tag, folder=folder, booster=booster, encoder=enc, cal=cal,
                t_low=float(C.readj(folder / 'thresholds.json')['thresholds']['B']['t_low']))


def validate_predictions(df, expected_ids, label: str) -> None:
    """Strict identity/domain checks; never silently drop or reorder rows."""
    if 'transaction_id' not in df or 'p_b' not in df:
        raise SystemExit(f'{label}: missing transaction_id/p_b columns')
    ids = df.transaction_id.astype(str)
    if ids.duplicated().any():
        raise SystemExit(f'{label}: duplicate transaction_id')
    if len(df) != len(expected_ids):
        raise SystemExit(f'{label}: {len(df)} rows, expected {len(expected_ids)}')
    if set(ids) != set(expected_ids):
        miss = len(set(expected_ids) - set(ids)); extra = len(set(ids) - set(expected_ids))
        raise SystemExit(f'{label}: id set mismatch (missing={miss}, extra={extra})')
    vals = pd.to_numeric(df.p_b, errors='coerce').to_numpy()
    if not np.isfinite(vals).all() or (vals < 0).any() or (vals > 1).any():
        raise SystemExit(f'{label}: probabilities must be finite and within [0,1]')


def model_predictions(tag: str, name: str, store: Path, expected_ids) -> tuple[pd.Series, float]:
    """Reuse a saved prediction only if it is verifiably for this model and dataset."""
    path = store / 'predictions' / f'{tag}_{name}.csv'
    if path.exists():
        df = pd.read_csv(path)
        validate_predictions(df, expected_ids, path.name)
        return df.set_index('transaction_id').p_b.loc[expected_ids], \
            load_saved_model(tag, store)['t_low']
    res = load_saved_model(tag, store)
    tr = L.Trainer()
    base, x, _, _ = _official_frame(tr, name)
    raw = res['booster'].predict(res['encoder'].transform(x), num_threads=2)
    z = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
    p = 1 / (1 + np.exp(-(res['cal']['coef'] * z + res['cal']['intercept'])))
    out = pd.DataFrame(dict(transaction_id=base.transaction_id, p_b=p))
    validate_predictions(out, expected_ids, f'{tag}_{name}(fresh)')
    out.to_csv(path, index=False)          # new file, never overwrites an existing one
    return out.set_index('transaction_id').p_b.loc[expected_ids], res['t_low']


# ---------------------------------------------------------------- target scoring
def _official_frame(tr, name: str):
    """Design matrix for an official dataset using the trainer's frozen rule vocabulary."""
    rules = _rules(name)
    base = pd.read_csv(_dataset(name) / 'data/test/base_features.csv', low_memory=False)
    prov = pd.read_csv(_dataset(name) / 'history/feature_provenance.csv')
    base = base.merge(prov[['transaction_id', 'context_available_at_utc',
                            'warning_available_at_utc']], on='transaction_id', validate='one_to_one')
    x, _ = C.d_design(base, rules, tr.rule_ids, tr.inter_ids)
    gt = pd.read_csv(_dataset(name) / 'data/test/labels.csv').set_index('transaction_id').is_fraud_synthetic
    return base, x, rules, gt


def predict_official(tr, res, name: str):
    base, x, _, gt = _official_frame(tr, name)
    raw = res['model'].predict_proba(res['encoder'].transform(x))[:, 1]
    z = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
    p = 1 / (1 + np.exp(-(res['cal'].coef_[0, 0] * z + res['cal'].intercept_[0])))
    return p, gt.loc[base.transaction_id]


def Trainer_mandatory(tr, name: str):
    rules = _rules(name)
    base = pd.read_csv(_dataset(name) / 'data/test/base_features.csv', memory_map=False,
                       usecols=['transaction_id', 'history_txn_count'])
    miss = np.array([bool(rules[t]['missing_reasons']) for t in base.transaction_id])
    return miss | (base.history_txn_count.to_numpy() < 20)


# ---------------------------------------------------------------- stage: final-test (D3)
def final_test(run_id: str) -> int:
    out = RESULTS / run_id
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    if 'learn_r2' not in st:
        raise SystemExit('final-test requires both feedback rounds to be frozen first')
    tr = L.Trainer()
    store = store_dir(out)
    gt = pd.read_csv(_dataset('new_d3') / 'data/test/labels.csv').set_index('transaction_id').is_fraud_synthetic
    mandatory = Trainer_mandatory(tr, 'new_d3')
    rows, preds = [], {}
    # Original M3 (frozen delivery model, original threshold) and G0 (D, no feedback)
    p_orig, _ = original_scores('new_d3')
    p_orig = p_orig.loc[gt.index].to_numpy()
    preds['Original'] = p_orig
    g0 = frozen_d_probs('new_d3')          # frozen D artefacts only, never retrained here
    p_d, thr_d = g0['p'].loc[gt.index].to_numpy(), g0['t_low']
    preds['G0'] = p_d
    for tag, p, t in (('Original', p_orig, 0.1700167392413466), ('G0', p_d, thr_d)):
        rows.append(dict(system=tag, t_low=t, **L.ml_eval(p, t, gt.to_numpy()),
                         **L.route_eval(p, t, gt.to_numpy(), mandatory)))
        rows.append(dict(system=tag, t_low=C.T_LOW, fixed_T=True, **L.ml_eval(p, C.T_LOW, gt.to_numpy()),
                         **L.route_eval(p, C.T_LOW, gt.to_numpy(), mandatory)))
    # explicit model set: the three R1 models are inferred on D3 from their saved artefacts;
    # R2 models reuse their own saved D3 predictions. D2 predictions are never used here.
    expected_ids = list(gt.index)
    for tag in ('G1-R1-70', 'G2-R1-70', 'G3-R1-70',
                'G1-R2-70', 'G2-R2-70', 'G3-R2-70'):
        p_series, thr = model_predictions(tag, 'new_d3', store, expected_ids)
        p = p_series.to_numpy()
        preds[tag] = p
        rows.append(dict(system=tag, t_low=thr, **L.ml_eval(p, thr, gt.to_numpy()),
                         **L.route_eval(p, thr, gt.to_numpy(), mandatory)))
        rows.append(dict(system=tag, t_low=C.T_LOW, fixed_T=True,
                         **L.ml_eval(p, C.T_LOW, gt.to_numpy()),
                         **L.route_eval(p, C.T_LOW, gt.to_numpy(), mandatory)))
    pd.DataFrame(rows).to_csv(out / 'D3_final_metrics.csv', index=False)
    pd.DataFrame(dict(transaction_id=gt.index, ground_truth=gt.to_numpy(), **preds)).to_csv(
        out / 'D3_all_predictions.csv', index=False)
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    st['final_test'] = dict(systems=len(preds), expected_systems=8, models=sorted(preds),
                            rows=len(gt), rows_metrics=len(rows),
                            store=str(store.relative_to(out)))
    C.dumpj(out / 'status.json', st)
    print(json.dumps(st['final_test']))
    return 0


# ---------------------------------------------------------------- Original M3 inference
def _original():
    sys.path.insert(0, str(C.M3_OLD))
    import importlib.util
    spec = importlib.util.spec_from_file_location('official_orig', C.M3_OLD / 'delivery.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def original_scores(name: str):
    mod = _original()
    root = _dataset(name)
    base = pd.read_csv(root / 'data/test/base_features.csv', low_memory=False)
    prov = pd.read_csv(root / 'history/feature_provenance.csv')
    base = base.merge(prov[['transaction_id', 'context_available_at_utc',
                            'warning_available_at_utc']], on='transaction_id', validate='one_to_one')
    out = mod.score_frame(base)
    return out.set_index('transaction_id').p_b, base


# ---------------------------------------------------------------- stage: M3 ML-only report
def m3_report(run_id: str) -> int:
    out = RESULTS / run_id
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    if 'final_test' not in st:
        raise SystemExit('m3-report is generated only after every feedback model is frozen (final-test done)')
    dest = out / 'M3_ML_only'
    dest.mkdir(parents=True, exist_ok=True)
    tr = L.Trainer()
    g0 = tr.train_predict()
    rows, pred_rows = [], []
    for name in ('new_d1', 'new_d2', 'new_d3'):
        po, base = original_scores(name)
        pd_, gt = predict_official(tr, g0, name)
        gt = gt.loc[po.index]
        mandatory = Trainer_mandatory(tr, name)
        for tag, p, thr in (('Original_M3', po.to_numpy(), 0.1700167392413466),
                            ('D_frozen', pd_, g0['t_low'])):
            m = L.ml_eval(p, thr, gt.to_numpy())
            r = L.route_eval(p, thr, gt.to_numpy(), mandatory)
            rows.append(dict(dataset=name, seed=SEEDS[name], model=tag, t_low=thr,
                             n=len(gt), fraud=int(gt.sum()), **m, **r))
        rules = _rules(name)
        pred_rows.append(pd.DataFrame(dict(
            dataset=name, dataset_seed=SEEDS[name], transaction_id=po.index,
            ground_truth=gt.to_numpy(),
            total_score=[rules[t]['total_score'] for t in po.index],
            **{f'S{i}': [rules[t]['scenes'][f'S{i}'] for t in po.index] for i in range(1, 9)},
            original_probability=po.to_numpy(), original_ml_prediction=(po.to_numpy() >= 0.1700167392413466).astype(int),
            original_route=['REVIEW_HUMAN' if mandatory[i] else ('REVIEW_AGENT' if po.to_numpy()[i] >= 0.1700167392413466 else 'PASS')
                            for i in range(len(po))],
            d_probability=pd_, d_ml_prediction=(pd_ >= g0['t_low']).astype(int),
            d_route=['REVIEW_HUMAN' if mandatory[i] else ('REVIEW_AGENT' if pd_[i] >= g0['t_low'] else 'PASS')
                     for i in range(len(pd_))],
            original_model_version='M3-V2-INITIAL-1', d_model_version='M3-SCORE-V3-D',
            original_threshold=0.1700167392413466, d_threshold=g0['t_low'])))
    summary = pd.DataFrame(rows)
    summary.to_csv(dest / 'M3_ML_Test_Summary.csv', index=False)
    full = pd.concat(pred_rows, ignore_index=True)
    full.to_csv(dest / 'M3_ML_Test_Predictions.csv', index=False, encoding='utf-8-sig')
    # merged metrics from raw rows (recomputed from probabilities, not averaged)
    merged = []
    for tag in ('Original_M3', 'D_frozen'):
        sub = full[full.original_probability.notna()]
        p = (sub.original_probability if tag == 'Original_M3' else sub.d_probability).to_numpy()
        y = sub.ground_truth.to_numpy()
        thr = 0.1700167392413466 if tag == 'Original_M3' else g0['t_low']
        merged.append(dict(model=tag, n=len(sub), **L.ml_eval(p, thr, y)))
    pd.DataFrame(merged).to_csv(dest / 'M3_ML_Merged.csv', index=False)
    try:
        from openpyxl import Workbook
        wb = Workbook(); wb.remove(wb.active)
        for title, df in (('Summary', summary), ('Merged', pd.DataFrame(merged)),
                          ('Predictions_head', full.head(200))):
            ws = wb.create_sheet(title); ws.append(list(df.columns))
            for row in df.itertuples(index=False):
                ws.append(list(row))
        wb.save(dest / 'M3_ML_Test_Summary.xlsx')
    except Exception as exc:  # noqa: BLE001
        print('xlsx skipped:', exc)
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    st['m3_report'] = dict(rows=len(full), files=['M3_ML_Test_Summary.xlsx', 'M3_ML_Test_Predictions.csv'])
    C.dumpj(out / 'status.json', st)
    print(json.dumps(st['m3_report']))
    return 0
