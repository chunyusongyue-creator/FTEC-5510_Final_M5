"""Unseal Dataset-2 ground truth once every frozen prediction is recorded.

`runner.labels()` unseals on the legacy path only, so it cannot see a named batch. This module
performs the same check against the frozen batch: V0, the frozen best, and every registered
auxiliary version must be complete before the evaluation labels are materialised. It refuses
otherwise, and records provenance next to the file.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402

from common import RUNS, dataset_dir, m1_dir, read_json, read_jsonl, sha256_file, utc_now, write_json  # noqa: E402
from runner import batch_root, check_freeze, complete, records  # noqa: E402


def main() -> int:
    dataset = 'dataset2'
    frozen = check_freeze()
    batch = frozen.get('batch', 'deepseek_official')
    required = list(dict.fromkeys(['v0', frozen['best'], *frozen.get('auxiliary', [])]))
    missing = [v for v in required if not complete(dataset, v, batch)]
    if missing:
        raise SystemExit(f'REFUSED: predictions incomplete for {missing} in batch {batch}; labels stay sealed')
    root = dataset_dir(dataset)
    out = root / 'eval/labels.csv'
    if not out.exists():
        raw = pd.read_csv(m1_dir(dataset) / 'data/test/labels.csv',
                          usecols=['transaction_id', 'is_fraud_synthetic'])
        ids = [x['transaction_id'] for x in read_jsonl(root / 'agent.jsonl')]
        raw.set_index('transaction_id').loc[ids].reset_index().to_csv(out, index=False)
        write_json(root / 'eval/labels_provenance.json', dict(
            unsealed_utc=utc_now(), batch=batch, complete_versions=required,
            rows=len(ids), source='data/dataset2/m1/data/test/labels.csv (M1 frozen generator)',
            rule='unsealed only after every frozen prediction was recorded',
            labels_sha256=sha256_file(out)))
        print(f'unsealed {len(ids)} labels -> {out}')
    else:
        print(f'labels already unsealed: {out}')
    counts = pd.read_csv(out).is_fraud_synthetic.value_counts().to_dict()
    print({'fraud': int(counts.get(1, 0)), 'normal': int(counts.get(0, 0))})
    return 0


if __name__ == '__main__':
    sys.exit(main())
