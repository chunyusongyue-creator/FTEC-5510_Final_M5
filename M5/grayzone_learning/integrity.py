"""SHA-256 snapshot / verification of every project file outside ``M5/``.

Rules enforced by this module:
  * ``5510 final`` is snapshotted recursively with the ``M5`` subtree excluded.
  * ``M3_v2_DELIVERY`` is snapshotted in full (it is the frozen M3 v2 package).
  * The original M5 files (top level, non-recursive) are snapshotted separately so
    that V0-era sources cannot be silently overwritten.

Usage:
    python -m integrity snapshot
    python -m integrity verify
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import (
    CONFIGS, DESKTOP, DOCS, GZ_ROOT, M3_ROOT, M5_ROOT, PROJECT_ROOT,
    read_json, sha256_file, utc_now, write_json,
)

BASELINE = DOCS / 'ORIGINAL_FILE_MANIFEST.json'
M5_BASELINE = DOCS / 'M5_ORIGINAL_FILE_MANIFEST.json'
# Explicitly tolerated, pre-existing user configuration files outside M5. They are
# NOT part of the frozen project content, are never written by this study, and are
# pinned by first-seen SHA-256 so that later modification is still detected.
ALLOWLIST = DOCS / 'INTEGRITY_ALLOWLIST.json'

# Directory trees that are part of the project and must not change.
TREES = {
    'project_root': PROJECT_ROOT,   # includes M1 data/code, MCP, harness_runs, reports
    'm3_v2_delivery': M3_ROOT,
}
SKIP_TOP = {'M5'}                  # M5 changes are expected (except original files)


def _walk_project() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for label, root in TREES.items():
        root = Path(root)
        if not root.is_dir():
            raise SystemExit(f'missing snapshot root: {root}')
        for path in sorted(root.rglob('*')):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if label == 'project_root' and rel.parts and rel.parts[0] in SKIP_TOP:
                continue
            key = f'{label}::{rel.as_posix()}'
            out[key] = {'sha256': sha256_file(path), 'size': path.stat().st_size}
    return out


def _walk_m5_original() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(Path(M5_ROOT).iterdir()):
        if path.is_file():
            out[path.name] = {'sha256': sha256_file(path), 'size': path.stat().st_size}
    return out


def snapshot() -> dict:
    payload = {
        'created_utc': utc_now(),
        'rule': ('Every file under 5510 final (excluding M5/**) and every file under '
                 'M3_v2_DELIVERY. M5 original top-level files are hashed separately.'),
        'tree_roots': {k: str(v) for k, v in TREES.items()},
        'file_count': 0,
        'files': {},
    }
    payload['files'] = _walk_project()
    payload['file_count'] = len(payload['files'])
    write_json(BASELINE, payload)
    m5 = {'created_utc': utc_now(), 'm5_root': str(M5_ROOT),
          'note': 'Original M5 sources must remain byte-identical; new work lives in M5/grayzone_learning.',
          'file_count': 0, 'files': _walk_m5_original()}
    m5['file_count'] = len(m5['files'])
    write_json(M5_BASELINE, m5)
    return {'baseline': str(BASELINE), 'files': payload['file_count'],
            'm5_baseline': str(M5_BASELINE), 'm5_files': m5['file_count']}


def verify() -> dict:
    baseline = read_json(BASELINE)
    current = _walk_project()
    old = baseline['files']
    added = sorted(set(current) - set(old))
    removed = sorted(set(old) - set(current))
    changed = sorted(k for k in (set(current) & set(old))
                     if current[k]['sha256'] != old[k]['sha256'])
    allow = read_json(ALLOWLIST)['entries'] if ALLOWLIST.is_file() else {}
    allowed_added, allowed_modified, added_disallowed, credential_revisions = [], [], [], []
    for key in added:
        pin = allow.get(key)
        if pin and pin.get('sha256') == current[key]['sha256']:
            allowed_added.append(key)
        elif pin and current[key]['sha256'] in pin.get('history_sha256', []):
            # The file currently matches a superseded (recorded) revision of an allowlisted
            # credential file: reported, and treated as drift rather than silently accepted.
            credential_revisions.append(key)
            allowed_modified.append(key)
        elif pin:
            allowed_modified.append(key)
        else:
            added_disallowed.append(key)
    allowlisted_missing = sorted(k for k in allow if k not in current)
    m5_baseline = read_json(M5_BASELINE)
    m5_now = _walk_m5_original()
    m5_old = m5_baseline['files']
    m5_added = sorted(set(m5_now) - set(m5_old))
    m5_removed = sorted(set(m5_old) - set(m5_now))
    m5_changed = sorted(k for k in (set(m5_now) & set(m5_old))
                        if m5_now[k]['sha256'] != m5_old[k]['sha256'])
    outside_clean = not (added_disallowed or removed or changed or allowed_modified)
    report = {
        'verified_utc': utc_now(),
        'baseline_created_utc': baseline['created_utc'],
        'outside_m5': {
            'files_in_baseline': len(old),
            'files_now': len(current),
            'added': added,
            'removed': removed,
            'changed': changed,
            'added_count': len(added),
            'removed_count': len(removed),
            'changed_count': len(changed),
            # Pre-existing, user-supplied non-project configuration (credentials file).
            'added_allowed': allowed_added,
            'allowed_modified': allowed_modified,
            'credential_reverted_to_old_revision': credential_revisions,
            'allowlisted_missing': allowlisted_missing,
            'added_disallowed': added_disallowed,
            'clean': outside_clean,
        },
        'm5_original_sources': {
            'files_in_baseline': len(m5_old),
            'files_now': len(m5_now),
            'added': m5_added,
            'removed': m5_removed,
            'changed': m5_changed,
            'clean': not (m5_added or m5_removed or m5_changed),
        },
    }
    report['clean'] = report['outside_m5']['clean'] and report['m5_original_sources']['clean']
    return report


# Only these exact keys may ever be re-pinned. No pattern, no directory, no wildcard: a path
# must be spelled out here by name, and it must be a user-supplied configuration file that is
# NOT part of the frozen project content. Project sources (M1/M2/M3/M4/MCP, root files, original
# M5 sources) can never appear in this list.
REPINNABLE = {
    'project_root::.env': 'user-supplied API credential file; edited by the user to switch provider',
}


def record_credential(key: str, reason: str) -> dict:
    """Append the current SHA-256 of an allowlisted credential file to its revision history.

    This is deliberately narrow and auditable:
      * the key must be spelled out in REPINNABLE (no wildcard, no glob, no directory),
      * a written reason is mandatory,
      * every previous hash is preserved in `history_sha256`, so nothing is erased,
      * it never touches ORIGINAL_FILE_MANIFEST.json, so no project baseline is rebuilt.
    """
    if key not in REPINNABLE:
        raise SystemExit(f'REFUSED: {key!r} is not a re-pinnable credential file. '
                         f'Allowed: {sorted(REPINNABLE)}')
    if not reason.strip():
        raise SystemExit('REFUSED: --reason is required')
    current = _walk_project()
    if key not in current:
        raise SystemExit(f'REFUSED: {key} is not present on disk')
    allow = read_json(ALLOWLIST)
    entry = allow['entries'].get(key, {})
    old = entry.get('sha256')
    new = current[key]['sha256']
    history = list(entry.get('history_sha256', []))
    if old and old != new and old not in history:
        history.append(old)
    entry.update(sha256=new, size=current[key]['size'], recorded_utc=utc_now(),
                 kind='user_credential_file', repinnable_by=key,
                 reason=reason.strip(), history_sha256=history,
                 revision=int(entry.get('revision', 1)) + (0 if old == new else 1))
    allow['entries'][key] = entry
    write_json(ALLOWLIST, allow)
    return {'key': key, 'old_sha256': old, 'new_sha256': new,
            'revision': entry['revision'], 'history_sha256': history, 'reason': entry['reason']}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['snapshot', 'verify', 'record-credential'])
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--key', default=None, help='exact key, e.g. project_root::.env')
    ap.add_argument('--reason', default='', help='why this credential file legitimately changed')
    args = ap.parse_args(argv)
    if args.command == 'record-credential':
        result = record_credential(args.key or '', args.reason)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    result = snapshot() if args.command == 'snapshot' else verify()
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if (args.command == 'snapshot' or result.get('clean')) else 1


if __name__ == '__main__':
    sys.exit(main())
