"""Validate packaged SQLite integrity and frozen source provenance (no writes)."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import sqlite3

HERE=Path(__file__).resolve().parent
DB=HERE/'data/bank_history.sqlite3'
MANIFEST=HERE/'data/bank_history.manifest.json'
SOURCE=HERE.parent/'最终版/7_Member1_Final_Handoff/data/history'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def verify()->dict:
    m=json.loads(MANIFEST.read_text(encoding='utf-8'))
    if sha(DB)!=m['database_sha256']:
        raise ValueError('Packaged SQLite hash is different from signed-off manifest')
    for filename,digest in m['files'].items():
        if sha(SOURCE/filename)!=digest:
            raise ValueError('Frozen M1 history file changed: '+filename)
    con=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
    try:
        for table,n in m['rows'].items():
            val=con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
            if val!=n:raise ValueError(f'{table} expected {n}, got {val}')
        if con.execute('PRAGMA integrity_check').fetchone()[0]!='ok':
            raise ValueError('SQLite integrity_check failed')
        fields=[]
        for tbl in ('accounts','beneficiaries','devices','events',
                    'device_auth_events','beneficiary_verifications','customer_confirmations'):
            fields += [x[1].lower() for x in con.execute(f'PRAGMA table_info({tbl})')]
        for bad in ('is_fraud_synthetic','training_label','truth_for_evaluation',
                    'customer_contact_context','customer_warning_response',
                    'y_true','generator_truth','p_b','p_bplus'):
            if bad in fields:raise ValueError('Forbidden field in SQLite: '+bad)
        ve=con.execute("SELECT value FROM metadata WHERE key='verification_evidence'").fetchone()
        if ve is not None:
            meta=json.loads(ve[0])
            if not meta.get('is_synthetic') or not meta.get('not_real_bank_evidence'):
                raise ValueError('Verification evidence metadata is not marked synthetic')
            if meta.get('m4_approval_status') == 'APPROVED':
                raise ValueError('Unexpected M4 approval in packaged default DB')
            for tbl in ('device_auth_events','beneficiary_verifications','customer_confirmations'):
                if con.execute(f'SELECT COUNT(*) FROM {tbl} WHERE is_synthetic<>1').fetchone()[0]:
                    raise ValueError(f'{tbl} contains non-synthetic rows')
    finally:con.close()
    return m

if __name__=='__main__':
    out=verify()
    print('[OK] SQLite integrity, SHA256 M1 raw source, label exclusion, rows:',out['rows'])
