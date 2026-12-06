"""Final paired comparison and generalisation gap for the frozen batch.

Writes runs/<batch>/dataset2/paired_final.json and prints a compact table.
"""
from __future__ import annotations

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
from runner import batch_root, check_freeze, records  # noqa: E402


def truth(dataset: str) -> dict[str, int]:
    with (dataset_dir(dataset) / 'eval/labels.csv').open(encoding='utf-8') as f:
        return {r['transaction_id']: int(r['is_fraud_synthetic']) for r in csv.DictReader(f)}


def boot_ci(labels, y, reps=4000, seed=20261205):
    ids = sorted(y)
    rng = random.Random(seed)
    accs = []
    for _ in range(reps):
        s = [rng.choice(ids) for _ in ids]
        accs.append(sum(labels[k] == ('FRAUD' if y[k] else 'NORMAL') for k in s) / len(ids))
    accs.sort()
    return [round(accs[int(.025 * reps)], 4), round(accs[int(.975 * reps) - 1], 4)]


def mcnemar(a, b, y):
    ok = lambda d, k: d[k] == ('FRAUD' if y[k] else 'NORMAL')
    improved = sum(not ok(a, k) and ok(b, k) for k in y)
    worsened = sum(ok(a, k) and not ok(b, k) for k in y)
    n = improved + worsened
    p = (min(1.0, 2 * sum(math.comb(n, k) * .5 ** n for k in range(min(improved, worsened) + 1)))
         if n else 1.0)
    return dict(v1_corrected=improved, v1_new_errors=worsened, discordant=n, exact_p=round(p, 4))


def main() -> int:
    frozen = check_freeze()
    batch = frozen['batch']
    out = {}
    for ds in ('dataset1', 'dataset2'):
        y = truth(ds)
        lab = {}
        for v in ('v0', frozen['best'], *frozen.get('auxiliary', [])):
            lab[v] = {r['transaction_id']: r['reference_label'] for r in records(ds, v, batch)}
        acc = {v: sum(lab[v][k] == ('FRAUD' if y[k] else 'NORMAL') for k in y) / len(y) for v in lab}
        rec = {}
        for v in lab:
            tp = sum(1 for k in y if y[k] and lab[v][k] == 'FRAUD')
            fp = sum(1 for k in y if not y[k] and lab[v][k] == 'FRAUD')
            fn = sum(1 for k in y if y[k] and lab[v][k] in ('NORMAL', 'UNCERTAIN'))
            pos = sum(1 for k in y if y[k])
            rec[v] = dict(accuracy=round(acc[v], 4), recall=round(tp / pos, 4) if pos else None,
                          fpr=round(fp / (len(y) - pos), 4) if len(y) > pos else None,
                          ci=boot_ci(lab[v], y))
        entry = dict(n=len(y), fraud=sum(y.values()), normal=len(y) - sum(y.values()), versions=rec)
        if 'v0' in lab and 'v1' in lab:
            entry['v0_vs_v1'] = mcnemar(lab['v0'], lab['v1'], y)
        out[ds] = entry
    gap = {}
    for v in out['dataset1']['versions']:
        a = out['dataset1']['versions'][v]['accuracy']
        b = out['dataset2']['versions'][v]['accuracy']
        gap[v] = dict(dev=a, independent=b, gap_pp=round(100 * (b - a), 2))
    payload = dict(batch=batch, generated=utc_now(), per_dataset=out, generalisation_gap=gap,
                   frozen_best=frozen['best'], auxiliary=frozen.get('auxiliary', []))
    write_json(batch_root(batch) / 'paired_final.json', payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
