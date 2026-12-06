"""Batch-aware path helpers shared by the exporter.

The study now contains several *batches* (one per provider/model/configuration family):
`deepseek_official` (first run, legacy layout), `api_codeduo_...` (second provider, incomplete)
and `deepseek_official_r2` (the frozen batch). They are never merged: every sheet that shows
predictions also shows which batch produced them.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import RUNS, read_json  # noqa: E402
from runner import LEGACY_BATCH, batch_root, records  # noqa: E402

BATCH_LABELS = {
    'deepseek_official': 'DeepSeek official (first run; 20 s budget, pre-concurrency code)',
    'api_codeduo_ai_deepseek_v4_1_flash': 'CodeDuo proxy / deepseek-v4.1-flash (incomplete: V0+V1 done, V2 partial)',
    'deepseek_official_r2': 'DeepSeek official (frozen batch; concurrent scheduler, 45 s budget on retest)',
}


def frozen_batch() -> str:
    p = RUNS / 'freeze.json'
    return read_json(p).get('batch', LEGACY_BATCH) if p.exists() else LEGACY_BATCH


def discover_batches() -> list[str]:
    out = []
    if (RUNS / 'dataset1').exists():
        out.append(LEGACY_BATCH)
    # Non-legacy batches live at runs/<batch>/<dataset>/<version>/manifest.json
    for p in sorted(RUNS.glob('*/dataset*/v*/manifest.json')):
        out.append(p.parent.parent.parent.name)
    return sorted(set(out), key=lambda b: (b != LEGACY_BATCH, b))


def has_batch(batch: str, dataset: str, version: str) -> bool:
    return (batch_root(batch) / dataset / version / 'manifest.json').exists()


def batch_records(batch: str, dataset: str, version: str) -> list[dict]:
    return records(dataset, version, batch) if has_batch(batch, dataset, version) else []


def batch_metrics(batch: str, dataset: str, version: str, kind: str = 'metrics_after_retest.json'):
    p = batch_root(batch) / dataset / version / kind
    return read_json(p) if p.exists() else {}


def label(batch: str) -> str:
    return BATCH_LABELS.get(batch, batch)
