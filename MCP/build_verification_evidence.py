"""Add label-independent synthetic bank-verification tables to the frozen SQLite DB.

Design constraints:
  * The original accounts/beneficiaries/devices/events tables are never dropped or updated.
  * The generator reads only linkage/time fields from `events`; it never reads labels,
    M3 probabilities, rule scores, context_features, or any ground-truth field.
  * Random choices come from SHA-256(seed, split, transaction_id, purpose), so the
    evidence content is deterministic and reproducible without Python hash randomization.
  * Every record is synthetic research data, not real bank production evidence.

Run after the base DB exists:
    python MCP/build_verification_evidence.py
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from verification import (
    DECLARED_LEVEL, DEFAULT_SEED, EVIDENCE_TYPES, GENERATED_AT_UTC,
    GENERATOR_VERSION, PROVENANCE, SOURCE_SYSTEMS, TABLE_COLUMNS,
    VERIFICATION_TABLES, integrity_reference, table_schema,
)

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE / 'data' / 'bank_history.sqlite3'
DEFAULT_MANIFEST = HERE / 'data' / 'bank_history.manifest.json'
INPUT_FIELDS = (
    'transaction_id', 'account_id_hash', 'split', 'decision_time_utc',
    'device_id_hash', 'beneficiary_id_hash',
)
EXCLUDED_FIELDS = (
    'y_true', 'is_fraud_synthetic', 'training_label', 'truth_for_evaluation',
    'generator_truth', 'p_b', 'p_bplus', 'total_score', 'rule_action',
    'customer_warning_response', 'customer_contact_context',
)


def _unit(*parts: object) -> float:
    text = '|'.join(str(p) for p in parts)
    digest = hashlib.sha256(text.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') / 2**64


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec='milliseconds')


def _parse(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def _provenance(seed: int) -> str:
    return f'{PROVENANCE};generator={GENERATOR_VERSION};seed={seed};label_blind=true'


def _event_id(prefix: str, split: str, txid: str, suffix: str = '') -> str:
    base = f'{prefix}-{split[:3].upper()}-{txid}'
    return base + (f'-{suffix}' if suffix else '')


def _source_event(prefix: str, split: str, txid: str, kind: str) -> str:
    return f'{prefix}-{split[:3].upper()}-{txid}-{kind}'


def _device_rows(tx: dict, seed: int) -> list[dict]:
    if not tx.get('device_id_hash'):
        return []
    decision = _parse(tx['decision_time_utc'])
    tool = 'get_device_auth_evidence'
    r = lambda purpose: _unit(seed, GENERATOR_VERSION, tx['split'], tx['transaction_id'], tool, purpose)
    rows = []
    # One available event; a small share is deliberately future-only and must be invisible.
    for idx, future in enumerate((False, True)):
        if future and r('future-bucket') >= 0.10:
            continue
        observed = decision + timedelta(minutes=5 + 25 * r('future-observed')) if future else \
            decision - timedelta(minutes=1 + 40 * r('observed'))
        available = observed + timedelta(seconds=1 + 90 * r('available'))
        draw = r('status' + str(idx))
        if draw < 0.86:
            status, auth_status = 'success', 'success'
            method = ('device_binding_plus_biometric' if r('method') < 0.65 else
                      'device_binding_plus_app_otp' if r('method2') < 0.70 else
                      'device_binding_only')
            auth_method = ('biometric' if 'biometric' in method else
                           'app_otp' if 'otp' in method else 'device_binding')
            valid_until = _iso(available + timedelta(hours=24))
        elif draw < 0.94:
            status, auth_status = 'failed', 'failed'
            method, auth_method = 'device_binding_only', 'device_binding'
            valid_until = _iso(available + timedelta(minutes=5))
        else:
            status, auth_status = 'challenge', 'challenge'
            method, auth_method = 'device_binding_only', 'device_binding'
            valid_until = _iso(available + timedelta(minutes=5))
        level = DECLARED_LEVEL[(tool, method)] if status == 'success' else 'E1'
        row = {
            'evidence_id': _event_id('DEVICE-AUTH', tx['split'], tx['transaction_id'],
                                     'future' if future else 'primary'),
            'transaction_id': tx['transaction_id'],
            'account_id_hash': tx['account_id_hash'],
            'split': tx['split'],
            'device_id_hash': tx['device_id_hash'],
            'auth_status': auth_status,
            'verification_status': status,
            'verification_method': method,
            'auth_method': auth_method,
            'observed_at': _iso(observed),
            'available_at': _iso(available),
            'valid_until': valid_until,
            'source_system': SOURCE_SYSTEMS[tool],
            'source_event_id': _source_event('DEV-AUTH', tx['split'], tx['transaction_id'],
                                             'future' if future else 'primary'),
            'evidence_type': EVIDENCE_TYPES[tool],
            'evidence_level': level,
            'provenance': _provenance(seed),
            'integrity_reference': '',
            'is_synthetic': 1,
        }
        row['integrity_reference'] = integrity_reference('device_auth_events', row)
        rows.append(row)
    return rows


def _beneficiary_rows(tx: dict, seed: int) -> list[dict]:
    if not tx.get('beneficiary_id_hash'):
        return []
    decision = _parse(tx['decision_time_utc'])
    tool = 'get_beneficiary_verification'
    r = lambda purpose: _unit(seed, GENERATOR_VERSION, tx['split'], tx['transaction_id'], tool, purpose)
    observed = decision - timedelta(minutes=5 + 120 * r('observed'))
    available = min(decision - timedelta(seconds=1 + 30 * r('available')),
                    observed + timedelta(minutes=1))
    draw = r('status')
    if draw < 0.82:
        status, match = 'verified', 'match'
        method = ('branch_verified' if r('method') < 0.25 else
                  'callback_verified' if r('method2') < 0.40 else
                  'bank_account_name_lookup')
        level = DECLARED_LEVEL[(tool, method)]
    elif draw < 0.92:
        status, match = 'mismatch', 'mismatch'
        method, level = 'bank_account_name_lookup', 'E1'
    else:
        status, match = 'pending', 'partial'
        method, level = 'bank_account_name_lookup', 'E1'
    valid_until = decision + timedelta(days=30)
    if r('expired') < 0.08:
        valid_until = decision - timedelta(hours=1)
    row = {
        'evidence_id': _event_id('BENEFICIARY-VERIFY', tx['split'], tx['transaction_id']),
        'transaction_id': tx['transaction_id'],
        'account_id_hash': tx['account_id_hash'],
        'split': tx['split'],
        'beneficiary_id_hash': tx['beneficiary_id_hash'],
        'verification_status': status,
        'account_holder_match': match,
        'verification_method': method,
        'observed_at': _iso(observed),
        'available_at': _iso(available),
        'valid_until': _iso(valid_until),
        'source_system': SOURCE_SYSTEMS[tool],
        'source_event_id': _source_event('BEN-VERIFY', tx['split'], tx['transaction_id'], 'primary'),
        'evidence_type': EVIDENCE_TYPES[tool],
        'evidence_level': level,
        'provenance': _provenance(seed),
        'integrity_reference': '',
        'is_synthetic': 1,
    }
    row['integrity_reference'] = integrity_reference('beneficiary_verifications', row)
    return [row]


def _customer_rows(tx: dict, seed: int) -> list[dict]:
    decision = _parse(tx['decision_time_utc'])
    tool = 'get_customer_confirmation'
    r = lambda purpose: _unit(seed, GENERATOR_VERSION, tx['split'], tx['transaction_id'], tool, purpose)
    rows = []
    if r('has_tx_confirmation') < 0.65:
        observed = decision - timedelta(minutes=1 + 15 * r('observed'))
        available = observed + timedelta(seconds=1 + 20 * r('available'))
        draw = r('status')
        if draw < 0.82:
            status, channel, method = 'confirmed', 'in_app_biometric', 'in_app_biometric_confirmation'
            if r('branch') < 0.15:
                channel, method = 'branch_staff', 'branch_staff_confirmation'
            elif r('otp') < 0.35:
                channel, method = 'in_app_otp', 'in_app_otp_confirmation'
        elif draw < 0.92:
            status, channel, method = 'declined', 'in_app_biometric', 'in_app_biometric_confirmation'
        else:
            status, channel, method = 'pending', 'in_app_otp', 'in_app_otp_confirmation'
        level = DECLARED_LEVEL[(tool, method)] if status == 'confirmed' else 'E1'
        valid_until = decision + timedelta(minutes=10) if status == 'confirmed' else decision
        if status == 'confirmed' and r('expired') < 0.05:
            valid_until = decision - timedelta(minutes=1)
        rows.append({
            'evidence_id': _event_id('CUSTOMER-CONFIRM', tx['split'], tx['transaction_id'], 'tx'),
            'transaction_id': tx['transaction_id'],
            'account_id_hash': tx['account_id_hash'],
            'split': tx['split'],
            'confirmation_status': status,
            'verification_status': status,
            'confirmation_channel': channel,
            'verification_method': method,
            'is_transaction_specific': 1,
            'observed_at': _iso(observed),
            'available_at': _iso(available),
            'valid_until': _iso(valid_until),
            'source_system': SOURCE_SYSTEMS[tool],
            'source_event_id': _source_event('CUST-CONFIRM', tx['split'], tx['transaction_id'], 'tx'),
            'evidence_type': EVIDENCE_TYPES[tool],
            'evidence_level': level,
            'provenance': _provenance(seed),
            'integrity_reference': '',
            'is_synthetic': 1,
        })
    # A separate account-login event; it must never be treated as transaction confirmation.
    if r('has_login') < 0.20:
        observed = decision - timedelta(minutes=2 + 20 * r('login-observed'))
        available = observed + timedelta(seconds=1 + 10 * r('login-available'))
        rows.append({
            'evidence_id': _event_id('CUSTOMER-LOGIN', tx['split'], tx['transaction_id'], 'login'),
            'transaction_id': tx['transaction_id'],
            'account_id_hash': tx['account_id_hash'],
            'split': tx['split'],
            'confirmation_status': 'authenticated',
            'verification_status': 'authenticated',
            'confirmation_channel': 'app_login',
            'verification_method': 'account_login_only',
            'is_transaction_specific': 0,
            'observed_at': _iso(observed),
            'available_at': _iso(available),
            'valid_until': _iso(decision + timedelta(minutes=30)),
            'source_system': SOURCE_SYSTEMS[tool],
            'source_event_id': _source_event('CUST-LOGIN', tx['split'], tx['transaction_id'], 'login'),
            'evidence_type': EVIDENCE_TYPES[tool],
            'evidence_level': 'E1',
            'provenance': _provenance(seed),
            'integrity_reference': '',
            'is_synthetic': 1,
        })
    for row in rows:
        row['integrity_reference'] = integrity_reference('customer_confirmations', row)
    return rows


def build(db_path: Path = DEFAULT_DB, manifest_path: Path = DEFAULT_MANIFEST,
          seed: int = DEFAULT_SEED, commit: bool = True) -> dict:
    db_path, manifest_path = db_path.resolve(), manifest_path.resolve()
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        base_tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {'accounts', 'beneficiaries', 'devices', 'events', 'metadata'}
        if not required.issubset(base_tables):
            raise RuntimeError('Base M1 history tables missing; run MCP/build_db.py first')
        # Only the three extension tables are replaced; original history tables stay intact.
        for table in VERIFICATION_TABLES.values():
            con.execute(f'DROP TABLE IF EXISTS {table}')
        con.executescript(table_schema())
        for table in VERIFICATION_TABLES.values():
            con.execute(f'DELETE FROM {table}')
        count_before = {t: con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in required
                        if t != 'metadata'}
        events = con.execute(
            'SELECT transaction_id,account_id_hash,split,decision_time_utc,'
            'device_id_hash,beneficiary_id_hash FROM events WHERE is_scored=1 '
            'ORDER BY split, transaction_id').fetchall()
        tables = {
            'device_auth_events': [],
            'beneficiary_verifications': [],
            'customer_confirmations': [],
        }
        for row in events:
            tx = dict(row)
            tables['device_auth_events'].extend(_device_rows(tx, seed))
            tables['beneficiary_verifications'].extend(_beneficiary_rows(tx, seed))
            tables['customer_confirmations'].extend(_customer_rows(tx, seed))
        counts = {}
        for table, rows in tables.items():
            cols = TABLE_COLUMNS[table]
            placeholders = ','.join('?' for _ in cols)
            cmd = f'INSERT INTO {table} ({",".join(cols)}) VALUES ({placeholders})'
            with con:
                con.executemany(cmd, [[row[c] for c in cols] for row in rows])
            counts[table] = len(rows)
        metadata = {
            'version': GENERATOR_VERSION,
            'seed': seed,
            'generated_at_utc': GENERATED_AT_UTC,
            'generator': 'MCP/build_verification_evidence.py',
            'input_tables': ['events'],
            'input_fields': list(INPUT_FIELDS),
            'excluded_fields': list(EXCLUDED_FIELDS),
            'independence_note': (
                'Label-blind deterministic extension. It uses only transaction/account/split '
                'linkage and decision time plus SHA-256(seed, split, transaction_id, purpose). '
                'It does not read y_true, training labels, M3 p_b/p_bplus, rule scores, '
                'context_features or any enriched/post-decision field.'),
            'source_systems': SOURCE_SYSTEMS,
            'tables': VERIFICATION_TABLES,
            'row_counts': counts,
            'is_synthetic': True,
            'not_real_bank_evidence': True,
            'm4_approval_status': 'NOT_APPROVED_FOR_PRODUCTION_PASS',
            'evidence_grade_note': (
                'Declared E2/E3 is a candidate level only. The default M5 policy keeps all '
                'records at E1/unverified; simulated M4 approval is an explicit laboratory mode.'),
        }
        with con:
            con.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)",
                        ('verification_evidence', json.dumps(metadata, ensure_ascii=False,
                                                             sort_keys=True)))
            con.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)",
                        ('verification_schema_version', json.dumps('SIM-VERIFY-V1')))
        integrity = con.execute('PRAGMA integrity_check').fetchone()[0]
        if integrity != 'ok':
            raise RuntimeError(f'SQLite integrity_check failed: {integrity}')
        if commit:
            con.commit()
        after = {t: con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in required
                 if t != 'metadata'}
        if after != count_before:
            raise RuntimeError('Base M1 history row counts changed during verification build')
    finally:
        con.close()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest.setdefault('rows', {}).update(counts)
    manifest['verification_evidence'] = metadata
    manifest['verification_extension'] = {
        'version': GENERATOR_VERSION,
        'is_synthetic': True,
        'not_real_bank_evidence': True,
        'database_sha256_before_extension': manifest.get('database_sha256'),
    }
    manifest['database_sha256'] = hashlib.sha256(db_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return metadata


def main() -> int:
    ap = argparse.ArgumentParser(description='Add label-blind synthetic verification tables to MCP SQLite')
    ap.add_argument('--db', type=Path, default=DEFAULT_DB)
    ap.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument('--seed', type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    metadata = build(args.db, args.manifest, args.seed)
    print('Verification tables added:', metadata['row_counts'])
    print('Manifest updated:', args.manifest.resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
