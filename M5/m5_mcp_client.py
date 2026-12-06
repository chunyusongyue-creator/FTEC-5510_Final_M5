"""A persistent, bounded, read-only MCP stdio client for the frozen SQLite server.

The LLM chooses only allowlisted tool names; the current scored transaction ID comes
from the trusted M1/M3 adapter. No arbitrary SQL, path, split or labels are passed
through the model. One server process per M5 experiment, NOT per tool call.

C1 exposes only the original five E1 history tools. C2 may also expose three
independent-verification tools. The default ``observe`` policy still maps every new
record to E1/unverified. Only an explicit, separately labelled laboratory policy
``simulated_m4_approved`` promotes qualified candidates to E2/E3; this is not a
production M4 approval and must never be mixed with the official C1/C2 results.
"""
from __future__ import annotations

import atexit
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
from typing import Any, Mapping

from m5_tools import (
    DEFAULT_TOOLS, VERIFICATION_TOOLS, ToolError, ToolObservation,
)

ROOT=Path(__file__).resolve().parent.parent
SERVER=ROOT/'MCP'/'server.py'
DEFAULT_DB=ROOT/'MCP'/'data'/'bank_history.sqlite3'


class _Session:
    def __init__(self, db:Path,split:str):
        self.db=db
        self.split=split
        self.proc:subprocess.Popen|None=None
        self.inbox:queue.Queue=queue.Queue(maxsize=10)
        self.lock=threading.Lock()
        self.next_id=2
        atexit.register(self.close)

    def close(self):
        proc=self.proc
        self.proc=None
        if proc is not None and proc.poll() is None:
            try:proc.terminate();proc.wait(timeout=1)
            except Exception:proc.kill()

    def _listen(self, proc):
        try:
            for line in proc.stdout:
                try:self.inbox.put(json.loads(line),timeout=.5)
                except (ValueError,queue.Full):pass
        except Exception:
            pass
        finally:
            try:self.inbox.put_nowait({'_closed':True})
            except queue.Full:pass

    def _send(self,payload:dict):
        if self.proc is None or self.proc.poll() is not None:
            raise ToolError('MCP server unavailable')
        try:
            self.proc.stdin.write(json.dumps(payload,ensure_ascii=False)+'\n')
            self.proc.stdin.flush()
        except (BrokenPipeError,OSError) as exc:
            raise ToolError('MCP server pipe closed') from exc

    def _receive(self,req_id:int, timeout:float=3.0):
        import time
        deadline=time.monotonic()+timeout
        while True:
            left=deadline-time.monotonic()
            if left<=0:
                self.close()
                raise ToolError('MCP response timeout; fail-closed')
            try:msg=self.inbox.get(timeout=left)
            except queue.Empty:
                self.close()
                raise ToolError('MCP response timeout; fail-closed') from None
            if not isinstance(msg,dict):continue
            if msg.get('_closed'):
                raise ToolError('MCP server ended unexpectedly')
            if msg.get('id')==req_id:
                return msg

    def _start(self):
        if self.proc is not None:
            return
        self.proc=subprocess.Popen([sys.executable,str(SERVER),'--db',str(self.db),
                                    '--split',self.split],stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                   text=True,encoding='utf-8',bufsize=1)
        threading.Thread(target=self._listen,args=(self.proc,),daemon=True).start()
        self._send({'jsonrpc':'2.0','id':1,'method':'initialize',
            'params':{'protocolVersion':'2025-03-26','capabilities':{},
                      'clientInfo':{'name':'ftec5510-m5','version':'1.0.0'}}})
        msg=self._receive(1)
        if msg.get('result',{}).get('protocolVersion') != '2025-03-26':
            self.close()
            raise ToolError('MCP initialize rejected')
        self._send({'jsonrpc':'2.0','method':'notifications/initialized','params':{}})

    def call(self, name: str, txid: str) -> dict[str,Any]:
        with self.lock:
            if self.proc is None:
                self._start()
            self.next_id+=1
            request_id=self.next_id
            self._send({'jsonrpc':'2.0','id':request_id,'method':'tools/call',
                        'params':{'name':name,'arguments':{'transaction_id':txid}}})
            msg=self._receive(request_id)
        if 'error' in msg:
            raise ToolError('MCP JSON-RPC rejected tool call')
        try:
            response=msg['result']
            if response.get('isError'):
                raise ToolError('MCP refused query or data unavailable; fail-closed')
            payload=json.loads(next(x['text'] for x in response['content'] if x['type']=='text'))
            if not isinstance(payload,dict) or not isinstance(payload.get('data'),dict):
                raise ToolError('MCP returned invalid evidence object')
            if name in DEFAULT_TOOLS:
                # Original E1 history tools: never promote to E2/E3.
                payload.update(source='M1_frozen_synthetic_history_SQLite_MCP',
                               verified=False,strength='E1',exclusions=[],high_priority=False)
            else:
                payload.setdefault('source','SYNTHETIC_SIMULATED_BANK_VERIFICATION_V1')
                payload.setdefault('verified',False)
                payload.setdefault('strength','E1')
                payload.setdefault('exclusions',[])
                payload['simulated']=True
            return payload
        except (KeyError,StopIteration,TypeError,ValueError) as exc:
            raise ToolError('MCP returned malformed response') from exc


def _verification_observation(name: str, payload: Mapping[str, Any],
                              policy: str) -> ToolObservation:
    """Map raw verification records into the M5 evidence contract.

    Default ``observe`` keeps every new record at E1/unverified so the frozen M4
    PASS gate cannot be reached. Only the explicit laboratory policy
    ``simulated_m4_approved`` promotes qualified candidates to E2/E3.
    """
    records = payload.get('verification_records') or []
    if not isinstance(records, list):
        raise ToolError('verification_records must be a list')
    raw_data = payload.get('data') if isinstance(payload.get('data'), dict) else {}
    data = {k: raw_data.get(k) for k in ('as_of_utc', 'history_scope') if k in raw_data}
    data['returned_count'] = len(records)
    evidence: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    positive = negative = False
    effective_e2e3 = False
    for record in records:
        if not isinstance(record, Mapping):
            continue
        qualification = record.get('qualification') if isinstance(record.get('qualification'), Mapping) else {}
        declared = str(qualification.get('declared_level') or record.get('evidence_level') or 'E1')
        eligible = bool(qualification.get('eligible')) and declared in ('E2', 'E3')
        effective = declared if (policy == 'simulated_m4_approved' and eligible) else 'E1'
        verified = effective in ('E2', 'E3')
        m4_approved = bool(verified and policy == 'simulated_m4_approved')
        effective_e2e3 |= verified
        status = str(record.get('verification_status') or '')
        qualified = bool(qualification.get('eligible'))
        if name == 'get_device_auth_evidence':
            positive |= qualified and status == 'success'
            negative |= status in ('failed', 'challenge')
        elif name == 'get_beneficiary_verification':
            positive |= qualified and status == 'verified'
            negative |= status in ('mismatch', 'pending')
        else:
            positive |= (qualified and status == 'confirmed'
                         and int(record.get('is_transaction_specific') or 0) == 1)
            # Account login is ineligible, but it is not negative transaction evidence.
            negative |= status in ('declined', 'pending')
        value = {k: record.get(k) for k in (
            'evidence_id', 'source_system', 'source_event_id', 'observed_at',
            'available_at', 'valid_until', 'evidence_type', 'verification_status',
            'verification_method', 'evidence_level', 'provenance', 'is_synthetic',
            'device_id_hash', 'beneficiary_id_hash', 'confirmation_channel',
            'is_transaction_specific', 'auth_status', 'account_holder_match',
        ) if k in record}
        evidence.append({
            'id': str(record.get('evidence_id') or f'{name}.{len(evidence)}'),
            'family': name, 'field': str(record.get('evidence_type') or name),
            'value': value, 'source_tool': name,
            'source': str(record.get('source_system') or 'unknown'),
            'observed_at': str(record.get('observed_at') or 'unknown'),
            'verified': verified, 'strength': effective,
            'm4_approved': m4_approved, 'qualification': dict(qualification),
            'is_synthetic': True,
        })
        # Customer confirmation is supporting evidence only: a single confirmation
        # must not by itself create exclusionary E2/E3 evidence for PASS.
        if (m4_approved and name in ('get_device_auth_evidence', 'get_beneficiary_verification')
                and status in ('success', 'verified')):
            exclusions.append({
                'id': f"{record.get('evidence_id')}.exclude",
                'type': f"{record.get('evidence_type')}_verified",
                'field': str(record.get('evidence_type') or name),
                'value': status, 'source_tool': name,
                'observed_at': str(record.get('observed_at') or 'unknown'),
                'verified': True, 'm4_approved': True, 'is_synthetic': True,
            })
    conflict = bool(positive and negative)
    return ToolObservation(
        name=name, data=dict(data), evidence=evidence, exclusions=exclusions,
        high_priority=False, missing=not records,
        verification_records=[dict(r) for r in records if isinstance(r, Mapping)],
        verification_conflict=conflict, verification_policy=policy,
        simulated_m4_approval=bool(policy == 'simulated_m4_approved' and effective_e2e3),
    )


def make_handlers(db_path:Path|str=DEFAULT_DB, split:str='validation',
                  include_verification:bool=False,
                  verification_policy:str='off'):
    db=Path(db_path).resolve()
    if not db.is_file():
        raise FileNotFoundError(f'MCP database not found: {db}; run python MCP/build_db.py')
    if not SERVER.is_file():
        raise FileNotFoundError(f'MCP server missing: {SERVER}')
    if split not in ('train','validation','test'):
        raise ValueError('MCP split must be train/validation/test')
    if verification_policy not in ('off','observe','simulated_m4_approved'):
        raise ValueError('verification_policy must be off/observe/simulated_m4_approved')
    if include_verification and verification_policy == 'off':
        verification_policy = 'observe'
    if verification_policy != 'off':
        include_verification = True
    session=_Session(db,split)
    def make_one(name:str):
        def handler(context:Mapping[str,Any]):
            txid=context.get('transaction_id')
            if not isinstance(txid,str) or not txid:
                raise ToolError('MCP context is missing trusted transaction ID')
            payload=session.call(name,txid)
            if name in DEFAULT_TOOLS:
                return payload
            return _verification_observation(name,payload,verification_policy)
        return handler
    names = DEFAULT_TOOLS + (VERIFICATION_TOOLS if include_verification else ())
    return {n:make_one(n) for n in names}
