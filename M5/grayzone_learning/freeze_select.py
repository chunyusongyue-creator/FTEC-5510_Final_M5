"""Apply the pre-registered agent-selection rule and write runs/freeze.json.

Why this exists as a separate entry point
-----------------------------------------
``runner.py freeze`` implements the rule but assumes at least one candidate clears the
gate: ``max()`` over an empty eligibility list raises. The gate itself is unchanged and is
reproduced verbatim below. The only addition is the degenerate case that the original code
could not express: when *no* candidate preserves V0's fraud recall and FPR, the rule's
intent -- keep the incumbent -- is applied explicitly and recorded as an outcome.

Rule (from configs/gz_config.json and runner.freeze, unchanged):
    eligible = candidate with fraud_recall >= V0 fraud_recall AND fpr <= V0 fpr
    best     = max(eligible) by (overall_accuracy, decisive_coverage, earlier version)

Usage: python freeze_select.py v0 v1 v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import RUNS, SEED_DATASET2, read_json, utc_now, write_json  # noqa: E402
from runner import (VERSIONS, batch_root, code_hashes, complete, find_batch,  # noqa: E402
                    records, metrics)

AUXILIARY = {
    'v1': ('Registered human-review assistant candidate. It cannot replace V0 under the formal '
           'rule (its fraud recall is below V0), but it was pre-registered for a separate, '
           'explicitly exploratory comparison of advisory precision / reviewer burden. It never '
           'bypasses the M4 formal decision path.'),
}


def atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    write_json(tmp, value)
    tmp.replace(path)


def bundle_metrics(dataset: str, version: str, batch: str, basis: str) -> dict:
    """Prefer the post-retest bundle (evaluation.py) when asked for it."""
    root = batch_root(batch) / dataset / version
    name = 'metrics_after_retest.json' if basis == 'after_retest' else 'metrics_primary.json'
    p = root / name
    if p.exists():
        return read_json(p)
    m = read_json(root / 'metrics.json')['reference_label']
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('versions', nargs='+', choices=VERSIONS)
    ap.add_argument('--batch', default=None)
    ap.add_argument('--basis', choices=['after_retest', 'primary'], default='after_retest')
    ap.add_argument('--auxiliary', nargs='*', default=['v1'],
                    help='versions registered as auxiliary human-advisor candidates')
    a = ap.parse_args(argv)
    versions = list(dict.fromkeys(a.versions))
    if 'v0' not in versions:
        raise SystemExit('V0 is mandatory in the selection')
    if (RUNS / 'freeze.json').exists():
        raise SystemExit('Already frozen; refusing to overwrite a frozen selection')

    batch = a.batch or find_batch('dataset1', 'v0')
    # Every development version that was ever started in this batch must appear in the comparison.
    started = [v for v in VERSIONS if (batch_root(batch) / 'dataset1' / v / 'manifest.json').exists()]
    missing = [v for v in started if v not in versions]
    if missing:
        raise SystemExit(f'Include every started development version: missing {missing}')
    for v in versions:
        if not complete('dataset1', v, batch):
            raise SystemExit(f'{v} is incomplete in batch {batch}; refusing to select on partial data')

    metrics_by_version = {v: bundle_metrics('dataset1', v, batch, a.basis) for v in versions}
    base = metrics_by_version['v0']
    eligible = [v for v, m in metrics_by_version.items()
                if (m['fraud_recall'] or 0) >= (base['fraud_recall'] or 0)
                and (m['fpr'] if m['fpr'] is not None else 1) <= (base['fpr'] if base['fpr'] is not None else 1)]
    best = (max(eligible, key=lambda v: (metrics_by_version[v]['overall_accuracy'],
                                         metrics_by_version[v]['decisive_coverage'],
                                         -VERSIONS.index(v)))
            if eligible else 'v0')

    auxiliary = [v for v in a.auxiliary if v in versions and v != best]
    specs = {v: read_json(batch_root(batch) / 'dataset1' / v / 'manifest.json')['spec']
             for v in dict.fromkeys([best, *auxiliary])}
    for v, s in specs.items():
        if s['hashes'] != code_hashes(v):
            raise SystemExit(f'Source changed since the {v} measurement; cannot freeze')
    configs = {(s['model'], s['endpoint'], s['max_tokens'], s['latency_budget_ms']) for s in specs.values()}
    if len(configs) != 1:
        raise SystemExit('Unfair model/budget configuration between frozen versions')

    payload = dict(
        best=best,
        batch=batch,
        hashes=code_hashes(),
        specs=specs,
        auxiliary=auxiliary,
        auxiliary_reason={v: AUXILIARY.get(v, 'registered auxiliary candidate') for v in auxiliary},
        seed=SEED_DATASET2,
        metric_basis=a.basis,
        selection=('Max overall advisory accuracy among versions not worsening V0 Recall or '
                   'FPR; coverage then earlier version tie-break; 80% target not hard requirement'),
        development_metrics=metrics_by_version,
        candidates=versions,
        eligible=eligible,
        retained_v0_because=(None if eligible else
                            'no candidate preserved V0 fraud recall and FPR simultaneously; '
                            'the pre-registered gate therefore retains V0'),
        created=utc_now(),
    )
    atomic(RUNS / 'freeze.json', payload)
    print(json.dumps({'best': best, 'batch': batch, 'basis': a.basis, 'eligible': eligible,
                      'auxiliary': auxiliary, 'candidates': versions,
                      'retained_v0_because': payload['retained_v0_because'],
                      'metrics': {v: {'overall_accuracy': round(m['overall_accuracy'], 4),
                                      'conditional_accuracy': round(m['conditional_accuracy'], 4),
                                      'decisive_coverage': round(m['decisive_coverage'], 4),
                                      'fraud_recall': round(m['fraud_recall'], 4),
                                      'fpr': round(m['fpr'], 4),
                                      'precision': round(m['precision'], 4),
                                      'f1': round(m['f1'], 4)} for v, m in metrics_by_version.items()}},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
