"""Build a frozen, audit-friendly, synthetic bank evidence SQLite from M1 history.

Only explicitly allowlisted raw history columns are imported. NEVER import labels.csv,
context_features.csv, customer replies, fraud truth, post-decision status, or ML predictions.
This is a simulated bank evidence store, not a verified real bank system.

This builder creates only the original four history tables. After a rebuild, run
``python MCP/build_verification_evidence.py`` to add the optional SIM-VERIFY-V1 tables.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_SOURCE = ROOT / '最终版' / '7_Member1_Final_Handoff' / 'data' / 'history'
DEFAULT_DB = HERE / 'data' / 'bank_history.sqlite3'

FIELDS = {
    'accounts': ('account_id_hash','split','created_at_utc','customer_segment','typical_amount','normal_amount_upper','applicable_txn_limit'),
    'beneficiaries': ('beneficiary_id_hash','owner_account_id_hash','split','created_at_utc','country','category','last_details_change_utc'),
    'devices': ('device_id_hash','owner_account_id_hash','split','first_seen_utc'),
    'raw_events': ('transaction_id','account_id_hash','split','event_time_utc','available_at_utc','decision_time_utc','event_kind','is_scored','amount','currency','beneficiary_id_hash','device_id_hash','auth_method','sca_result','ip_country'),
}
SCHEMA = '''
CREATE TABLE accounts (
 account_id_hash TEXT PRIMARY KEY, split TEXT NOT NULL, created_at_utc TEXT NOT NULL,
 customer_segment TEXT, typical_amount REAL, normal_amount_upper REAL, applicable_txn_limit REAL);
CREATE TABLE beneficiaries (
 beneficiary_id_hash TEXT PRIMARY KEY, owner_account_id_hash TEXT NOT NULL,
 split TEXT NOT NULL, created_at_utc TEXT NOT NULL, country TEXT, category TEXT,
 last_details_change_utc TEXT);
CREATE TABLE devices (
 device_id_hash TEXT PRIMARY KEY, owner_account_id_hash TEXT NOT NULL,
 split TEXT NOT NULL, first_seen_utc TEXT NOT NULL);
CREATE TABLE events (
 transaction_id TEXT PRIMARY KEY, account_id_hash TEXT NOT NULL, split TEXT NOT NULL,
 event_time_utc TEXT NOT NULL, available_at_utc TEXT NOT NULL, decision_time_utc TEXT NOT NULL,
 event_kind TEXT NOT NULL, is_scored INTEGER NOT NULL, amount REAL, currency TEXT,
 beneficiary_id_hash TEXT, device_id_hash TEXT, auth_method TEXT, sca_result TEXT, ip_country TEXT);
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE INDEX events_account_time ON events (split, account_id_hash, event_time_utc);
CREATE INDEX events_payee_time ON events (split, account_id_hash, beneficiary_id_hash, event_time_utc);
CREATE INDEX events_device_time ON events (split, account_id_hash, device_id_hash, event_time_utc);
'''


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def num(s: str | None) -> float | None:
    return None if s is None or s.strip() == '' else float(s)


def transform(source: str, row: dict) -> tuple:
    fields = FIELDS[source]
    values = [row[k] for k in fields]
    floats = {'typical_amount','normal_amount_upper','applicable_txn_limit','amount'}
    for i, key in enumerate(fields):
        if key in floats:
            values[i] = num(values[i])
        elif key == 'is_scored':
            if values[i] not in ('True','False'):
                raise ValueError(f'Unexpected is_scored={values[i]}')
            values[i] = 1 if values[i] == 'True' else 0
        else:
            values[i] = values[i] or None
    if not values[0] or not row.get('split'):
        raise ValueError(f'Invalid primary key or split in {source}')
    return tuple(values)


def build(source: Path = DEFAULT_SOURCE, dest: Path = DEFAULT_DB) -> dict:
    source, dest = source.resolve(), dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix('.tmp.sqlite3')
    if temp.exists():
        temp.unlink()
    manifest = {'dataset': 'FTEC5510_M1_frozen_synthetic_history',
                'evidence_grade': 'E1_SIMULATED_UNVERIFIED',
                'no_labels': True, 'no_enriched_future_fields': True,
                'files': {}, 'rows': {}}
    con = sqlite3.connect(temp)
    try:
        con.execute('PRAGMA journal_mode=DELETE')
        con.execute('PRAGMA synchronous=OFF')
        con.executescript(SCHEMA)
        for csv_name in FIELDS:
            path = source / (csv_name + '.csv')
            if not path.is_file():
                raise FileNotFoundError(path)
            digest = sha(path)
            table = 'events' if csv_name == 'raw_events' else csv_name
            cols = FIELDS[csv_name]
            placeholders = ','.join('?' for _ in cols)
            cmd = f'INSERT INTO {table} ({",".join(cols)}) VALUES ({placeholders})'
            count = 0
            with path.open('r', encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                if not set(cols).issubset(reader.fieldnames or []):
                    raise ValueError(f'{csv_name} missing expected columns')
                with con:
                    batch = []
                    for row in reader:
                        batch.append(transform(csv_name, row))
                        if len(batch) >= 2000:
                            con.executemany(cmd, batch)
                            count += len(batch)
                            batch.clear()
                    if batch:
                        con.executemany(cmd, batch)
                        count += len(batch)
            manifest['files'][csv_name + '.csv'] = digest
            manifest['rows'][table] = count
        if con.execute('SELECT COUNT(*) FROM events WHERE is_scored=1').fetchone()[0] != 30000:
            raise ValueError('Expected 30000 scored transactions in frozen M1 history')
        for k,v in manifest.items():
            con.execute('INSERT INTO metadata VALUES (?,?)', (k, json.dumps(v, ensure_ascii=False,sort_keys=True)))
        con.commit()
        result = con.execute('PRAGMA integrity_check').fetchone()[0]
        if result != 'ok':
            raise ValueError(f'SQLite integrity_check failed: {result}')
    except Exception:
        con.close()
        temp.unlink(missing_ok=True)
        raise
    else:
        con.close()
        os.replace(temp, dest)
        manifest['database_sha256'] = sha(dest)
        report = dest.with_suffix('.manifest.json')
        report.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        return manifest


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    ap.add_argument('--out',type=Path,default=DEFAULT_DB)
    args=ap.parse_args()
    result=build(args.source,args.out)
    print('SQLite created:', args.out.resolve())
    print('Rows:',result['rows'])
    print('SHA256:',result['database_sha256'])
