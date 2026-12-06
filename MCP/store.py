"""Deterministic as-of queries against frozen synthetic M1 history; NO label access.

Data is always E1 simulated/UNVERIFIED. The MCP client and model cannot elevate it.
Queries are split-locked and anchor as-of time to the scored transaction in SQLite.
"""
from __future__ import annotations

from pathlib import Path
from statistics import median
from typing import Any
import sqlite3

from verification import (
    SOURCE_SYSTEMS, VERIFICATION_TABLES, VERIFICATION_TOOLS, qualify,
)

TOOLS = ('recent_transactions','beneficiary_history','device_history','velocity','amount_deviation')
ALL_TOOLS = TOOLS + VERIFICATION_TOOLS


class StoreError(RuntimeError):
    pass


class HistoryStore:
    def __init__(self, db_path: Path | str, allowed_split: str):
        if allowed_split not in ('train','validation','test'):
            raise StoreError('allowed_split must be train, validation or test')
        self.allowed_split=allowed_split
        path=Path(db_path).resolve()
        if not path.is_file():
            raise StoreError(f'SQLite file absent: {path}')
        self.con=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=3)
        self.con.row_factory=sqlite3.Row
        self.con.execute('PRAGMA query_only=ON')
        self.con.execute('PRAGMA busy_timeout=1000')
        manifest=self.con.execute("SELECT value FROM metadata WHERE key='no_labels'").fetchone()
        if manifest is None or manifest[0].strip().lower() != 'true':
            raise StoreError('Not an approved label-free M1 history database')

    def close(self):
        self.con.close()

    def __enter__(self): return self
    def __exit__(self,*args): self.close()

    def _one(self, query: str, args: tuple):
        row=self.con.execute(query,args).fetchone()
        return dict(row) if row is not None else None

    def _all(self, query: str, args: tuple):
        return [dict(r) for r in self.con.execute(query,args).fetchall()]

    def _target(self, txid: str) -> dict:
        if not isinstance(txid,str) or len(txid)>128 or not txid.startswith('v1p2-'):
            raise StoreError('Invalid transaction id')
        t=self._one('SELECT * FROM events WHERE transaction_id=? AND split=? AND is_scored=1',
                    (txid,self.allowed_split))
        if t is None:
            raise StoreError('Unknown transaction or split mismatch')
        if t['available_at_utc'] > t['decision_time_utc']:
            raise StoreError('Scored transaction not yet available at decision time')
        return t

    def _prior(self, tx: dict, clause: str = '', extra: tuple=(), max_rows: int = 50) -> list[dict]:
        # All returned events precede the CURRENT scored transaction and were available then.
        return self._all('''SELECT transaction_id,event_time_utc,event_kind,amount,currency,
             beneficiary_id_hash,device_id_hash,auth_method,sca_result,ip_country
             FROM events WHERE split=? AND account_id_hash=?
             AND transaction_id<>? AND event_time_utc<? AND available_at_utc<=?
             '''+clause+''' ORDER BY event_time_utc DESC LIMIT ?''',
             (self.allowed_split,tx['account_id_hash'],tx['transaction_id'],
              tx['decision_time_utc'],tx['decision_time_utc'])+extra+(max_rows,))

    def _verification(self, name: str, tx: dict) -> dict[str, Any]:
        table = VERIFICATION_TABLES[name]
        as_of = tx['decision_time_utc']
        try:
            rows = self._all(
                f'''SELECT * FROM {table}
                     WHERE split=? AND transaction_id=? AND account_id_hash=?
                       AND available_at<=? AND observed_at<=?
                     ORDER BY observed_at DESC, evidence_id DESC LIMIT 10''',
                (self.allowed_split, tx['transaction_id'], tx['account_id_hash'],
                 as_of, as_of))
        except sqlite3.OperationalError as exc:
            raise StoreError(
                'verification evidence tables unavailable; run MCP/build_verification_evidence.py'
            ) from exc
        records = []
        for row in rows:
            record = dict(row)
            record['qualification'] = qualify(
                table, record, as_of,
                expected_account=tx['account_id_hash'],
                expected_transaction=tx['transaction_id'])
            records.append(record)
        return {
            'data': {
                'as_of_utc': as_of,
                'history_scope': 'same_account_same_split',
                'returned_count': len(records),
                'records': records,
            },
            'verification_records': records,
            'verification_table': table,
            'verification_policy_hint': 'E1_DEFAULT_NO_M4_APPROVAL',
            'source': SOURCE_SYSTEMS.get(name, 'SYNTHETIC_SIMULATED_BANK_VERIFICATION_V1'),
            'observed_at': as_of,
            'verified': False,
            'strength': 'E1',
            'exclusions': [],
            'high_priority': False,
            'simulated': True,
        }

    def call(self,name:str,txid:str) -> dict[str,Any]:
        if name not in ALL_TOOLS:
            raise StoreError('Unknown or unauthorized tool')
        tx=self._target(txid)
        if name in VERIFICATION_TOOLS:
            return self._verification(name, tx)
        as_of=tx['decision_time_utc']
        data: dict[str,Any] = {'as_of_utc':as_of,'history_scope':'same_account_same_split'}
        if name=='recent_transactions':
            history=self._prior(tx,max_rows=6)
            data.update({'recent_count_returned':len(history),'recent_events':history})
        elif name=='beneficiary_history':
            payee=tx['beneficiary_id_hash']
            record=None
            if payee:
                record=self._one('''SELECT beneficiary_id_hash,created_at_utc,country,category,
                       last_details_change_utc FROM beneficiaries
                       WHERE beneficiary_id_hash=? AND owner_account_id_hash=? AND split=?
                       AND created_at_utc<=?''',
                       (payee,tx['account_id_hash'],self.allowed_split,as_of))
            if record and record['last_details_change_utc'] and record['last_details_change_utc']>as_of:
                record['last_details_change_utc']=None  # no future details-change disclosure
            history=self._prior(tx,' AND beneficiary_id_hash=?',(payee,),max_rows=10) if payee else []
            data.update({'beneficiary_on_file_as_of_decision':bool(record),
                         'beneficiary_record':record,'prior_payee_event_count_sample':len(history),
                         'prior_payee_events':history})
        elif name=='device_history':
            device=tx['device_id_hash']
            record=None
            if device:
                record=self._one('''SELECT device_id_hash,first_seen_utc FROM devices
                            WHERE device_id_hash=? AND owner_account_id_hash=? AND split=?
                            AND first_seen_utc<=?''',
                            (device,tx['account_id_hash'],self.allowed_split,as_of))
            history=self._prior(tx,' AND device_id_hash=?',(device,),max_rows=10) if device else []
            data.update({'device_on_file_as_of_decision':bool(record),
                         'device_record':record,'prior_device_event_count_sample':len(history),
                         'prior_device_events':history})
        elif name=='velocity':
            # timestamps in the frozen raw_events file are all ISO UTC (+00:00) in lexical order.
            from datetime import datetime, timedelta, timezone
            dt=datetime.fromisoformat(as_of.replace('Z','+00:00'))
            if dt.tzinfo is None: dt=dt.replace(tzinfo=timezone.utc)
            for hours in (1,24):
                since=(dt-timedelta(hours=hours)).isoformat(timespec='milliseconds')
                row=self._one('''SELECT COUNT(*) AS n, COALESCE(SUM(amount),0) AS amount
                     FROM events WHERE split=? AND account_id_hash=? AND transaction_id<>?
                     AND event_time_utc>=? AND event_time_utc<? AND available_at_utc<=?
                     AND event_kind='payment' ''',
                     (self.allowed_split,tx['account_id_hash'],txid,since,as_of,as_of))
                data[f'previous_{hours}h_payment_count']=row['n']
                data[f'previous_{hours}h_payment_sum']=round(row['amount'],2)
        elif name=='amount_deviation':
            account=self._one('''SELECT created_at_utc,typical_amount,normal_amount_upper,
                     applicable_txn_limit,customer_segment FROM accounts
                     WHERE account_id_hash=? AND split=? AND created_at_utc<=?''',
                     (tx['account_id_hash'],self.allowed_split,as_of))
            hist=self._prior(tx," AND event_kind='payment'",max_rows=50)
            amounts=[x['amount'] for x in hist if x['amount'] is not None]
            prior_median=median(amounts) if amounts else None
            ratio=(tx['amount']/prior_median if prior_median and tx['amount'] is not None else None)
            data.update({'current_amount':tx['amount'],'currency':tx['currency'],
                         'account_reference_at_opening':account,
                         'prior_payment_sample_n':len(amounts),
                         'prior_payment_median':round(prior_median,2) if prior_median is not None else None,
                         'current_vs_prior_median':round(ratio,4) if ratio is not None else None})
        return {'data':data,'source':'M1_frozen_synthetic_history_SQLite_MCP',
                'observed_at':as_of,'verified':False,'strength':'E1',
                'exclusions':[],'high_priority':False}
