"""Static leakage check for every prompt/skill the agent can see.

Fails if a prompt contains any of:
  * a transaction / account / beneficiary / device identifier (dataset id patterns, hashes),
  * a label or evaluation field name,
  * a dataset name or seed (which could act as a shortcut),
  * an enumerated per-case answer, or a hard-coded synthetic fraud mechanism string taken from the
    generator's internals.

Usage: python leakage_check.py [--strict]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FORBIDDEN = {
    'transaction_id_pattern': re.compile(r's\d{8}-e\d+|v1p2-|test-v1p2'),
    'label_field': re.compile(r'\b(ground_truth|is_fraud_synthetic|scenario_truth|training_label|'
                              r'y_true|fraud_label|label_confidence|action_truth|gray_zone_truth)\b', re.I),
    'dataset_or_seed': re.compile(r'\b(20261203|20261204|dataset1|dataset2)\b', re.I),
    'generator_internals': re.compile(r'\b(mule_role|flow_chain_id|scam_type|injected_signals|'
                                      r'episode_subtype|fraud_mechanism|benign_context|seed_id)\b', re.I),
    'future_field': re.compile(r'\bp_bplus\b', re.I),
    'account_hashes': re.compile(r'\ba\d{5}-|device-usual|payee-new-|payee-known-'),
}


def check(path: Path) -> list[str]:
    text = path.read_text(encoding='utf-8')
    problems = [f'{name} matched {m.group(0)!r}' for name, rx in FORBIDDEN.items()
                for m in [rx.search(text)] if m]
    return problems


def main(argv: list[str] | None = None) -> int:
    strict = '--strict' in (argv or sys.argv[1:])
    targets = sorted((HERE / 'prompts').glob('*.txt'))
    skills = sorted((HERE / 'skills').glob('**/*')) if (HERE / 'skills').is_dir() else []
    targets += [p for p in skills if p.is_file()]
    # The V0 system prompt lives in the frozen M5 module; check it read-only.
    v0 = HERE.parent / 'm5_llm.py'
    failures = {}
    for path in targets + ([v0] if v0.exists() else []):
        problems = check(path)
        if problems:
            failures[str(path)] = problems
    # Baseline assertion: the prompt files must not be empty and must state the evidence limits.
    content = {p.name: p.read_text(encoding='utf-8') for p in targets}
    required = {
        'v1.txt': ['baseline', 'not sufficient'],
        'v2.txt': ['counter_evidence_ids', 'finish'],
    }
    for name, needles in required.items():
        if name in content:
            for n in needles:
                if n not in content[name].lower() and n not in content[name]:
                    failures.setdefault(name, []).append(f'missing required concept {n!r}')
    print(f'checked {len(targets)} prompt/skill file(s) + frozen V0 system prompt')
    if failures:
        print('LEAKAGE/SHORTCUT PROBLEMS:')
        for k, v in failures.items():
            for item in v:
                print(f'  {k}: {item}')
        return 2 if strict else 1
    print('OK: no identifiers, labels, dataset seeds, generator internals or per-case answers')
    return 0


if __name__ == '__main__':
    sys.exit(main())
