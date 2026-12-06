"""Report first-execution metrics, post-retest metrics, and paired comparisons per batch.

Never overwrites `runner.evaluate`'s `metrics.json`. Writes, per (dataset, version):

* `metrics_primary.json`      first execution: a technical failure that was later retested is
                              scored with its ORIGINAL outcome (archived attempt) or as an
                              abstention, so the first pass is never improved retroactively.
* `metrics_after_retest.json` current rows: retested technical failures replaced by whatever the
                              retest produced; anything still failing stays an abstention.
* `metrics_valid_llm_only.json` sensitivity view excluding provider-outage rows only.

Usage: python evaluation.py dataset1 [--batch NAME]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import RUNS, dataset_dir, read_json, utc_now, write_json  # noqa: E402
from runner import VERSIONS, batch_root, find_batch, metrics, records  # noqa: E402
from audit_failures import classify  # noqa: E402


def truth(dataset: str) -> dict[str, int]:
    with (dataset_dir(dataset) / 'eval/labels.csv').open(encoding='utf-8') as f:
        return {r['transaction_id']: int(r['is_fraud_synthetic']) for r in csv.DictReader(f)}


def archived_attempts(dataset: str, version: str, batch: str) -> dict[str, dict]:
    out = {}
    for p in sorted((batch_root(batch) / dataset / version / 'retest' / 'attempts').glob('*.json')):
        r = read_json(p)
        tid = r['transaction_id']
        out.setdefault(tid, r)          # earliest archived attempt wins
    return out


def mcnemar(a: dict[str, str], b: dict[str, str], y: dict[str, int]) -> dict:
    ok = lambda d, k: d[k] == ('FRAUD' if y[k] else 'NORMAL')
    improved = sum(not ok(a, k) and ok(b, k) for k in y)
    worsened = sum(ok(a, k) and not ok(b, k) for k in y)
    n = improved + worsened
    p = (min(1.0, 2 * sum(math.comb(n, k) * 0.5 ** n for k in range(min(improved, worsened) + 1)))
         if n else 1.0)
    return dict(corrected=improved, new_errors=worsened, discordant=n, exact_p=round(p, 4))


def bootstrap(labels: dict[str, str], y: dict[str, int], reps: int = 2000, seed: int = 20261204):
    ids = sorted(y)
    rng = random.Random(seed)
    accs = []
    for _ in range(reps):
        s = [rng.choice(ids) for _ in ids]
        accs.append(sum(labels[k] == ('FRAUD' if y[k] else 'NORMAL') for k in s) / len(ids))
    accs.sort()
    return [round(accs[int(.025 * reps)], 4), round(accs[int(.975 * reps) - 1], 4)]


def bundle(dataset: str, version: str, batch: str, labels: dict[str, str], y: dict[str, int]) -> dict:
    m = metrics(y, labels)
    m['bootstrap95'] = bootstrap(labels, y)
    rows = records(dataset, version, batch)
    m['uncertain_rate'] = (m['fraud_uncertain'] + m['normal_uncertain']) / m['n']
    m['execution_failure_rate'] = sum(1 for r in rows if r['agent'].get('error')) / m['n']
    m['advisory_flag_count'] = m['tp'] + m['fp']
    m['false_alarms_per_100_flags'] = (round(100 * m['fp'] / m['advisory_flag_count'], 2)
                                       if m['advisory_flag_count'] else None)
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=['dataset1', 'dataset2'])
    ap.add_argument('--batch', default=None)
    a = ap.parse_args(argv)
    y = truth(a.dataset)
    decision_versions = {}
    for v in VERSIONS:
        try:
            batch = find_batch(a.dataset, v, a.batch)
        except RuntimeError:
            continue                     # this version was never run on this dataset
        rows = records(a.dataset, v, batch)
        if not rows:
            continue
        after = {r['transaction_id']: r['reference_label'] for r in rows}
        arch = archived_attempts(a.dataset, v, batch)
        primary = dict(after)
        for tid, old in arch.items():
            if tid in primary:
                primary[tid] = old.get('reference_label', 'UNCERTAIN')
        outage = {r['transaction_id'] for r in rows
                  if classify(r)['category'] in ('provider_outage_402', 'provider_outage_429',
                                                 'provider_auth_401_403', 'provider_5xx')}
        valid = {k: after[k] for k in after if k not in outage}
        valid_y = {k: y[k] for k in y if k not in outage}
        packs = {
            'metrics_primary.json': bundle(a.dataset, v, batch, primary, y),
            'metrics_after_retest.json': dict(bundle(a.dataset, v, batch, after, y),
                                              retest_applied=len(arch),
                                              retest_still_failed=sum(
                                                  1 for r in rows if r['agent'].get('error'))),
            'metrics_valid_llm_only.json': dict(bundle(a.dataset, v, batch, valid, valid_y),
                                                excluded_rows=len(outage),
                                                note='sensitivity view only; never used for selection'),
        }
        for name, payload in packs.items():
            write_json(batch_root(batch) / a.dataset / v / name, payload)
        decision_versions[v] = dict(batch=batch,
                                    retest_applied=len(arch),
                                    primary={k: round(packs['metrics_primary.json'][k], 4) for k in
                                             ('overall_accuracy', 'conditional_accuracy', 'decisive_coverage',
                                              'fraud_recall', 'fpr', 'precision', 'f1')},
                                    after_retest={k: round(packs['metrics_after_retest.json'][k], 4) for k in
                                                  ('overall_accuracy', 'conditional_accuracy', 'decisive_coverage',
                                                   'fraud_recall', 'fpr', 'precision', 'f1')},
                                    mcnemar_vs_primary=mcnemar(primary, after, y))
    out = dict(dataset=a.dataset, generated=utc_now(), versions=decision_versions)
    write_json(batch_root(a.batch or find_batch(a.dataset, 'v0')) / a.dataset / 'evaluation_splits.json', out)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
