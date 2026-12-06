"""Real MCP 2025-03-26 JSON-RPC stdio tools server (Python standard library).

Read-only, explicit 5-tool allowlist. Never emits log messages to stdout.
Example MCP client config:
 {"command":"python","args":["C:/m5/MCP/server.py","--db","C:/m5/MCP/data/bank_history.sqlite3","--split","validation"]}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import sqlite3
from store import ALL_TOOLS, HistoryStore, StoreError

VERSION='2025-03-26'
DESCRIPTIONS={
 'recent_transactions':'Prior payment/account events known before initial decision time; E1 synthetic evidence, not a fraud verdict.',
 'beneficiary_history':'Beneficiary registration and earlier interactions, strictly at the initial decision cutoff.',
 'device_history':'Registered device and prior authentication events, as of initial decision time.',
 'velocity':'Prior 1-hour/24-hour payment counts and sums, using only observed history.',
 'amount_deviation':'Current amount relative to prior observed account payments and account opening reference.',
 'get_device_auth_evidence':'Synthetic independent device-authentication record for this transaction, strictly at the decision cutoff. Declared E2/E3 is a candidate only; no M4 production approval.',
 'get_beneficiary_verification':'Synthetic independent beneficiary/account-holder verification record, strictly at the decision cutoff. Expired or mismatched records are not eligible.',
 'get_customer_confirmation':'Synthetic transaction-specific customer confirmation event; account login is not a transaction confirmation and confirmation does not rule out coercion.',
}


def tools_list():
    return [dict(name=n,description=DESCRIPTIONS[n],
                 inputSchema={'type':'object','properties':{
                     'transaction_id':{'type':'string','description':'A scored M1 transaction ID for the configured split'}},
                     'required':['transaction_id'],'additionalProperties':False},
                 annotations={'readOnlyHint':True,'destructiveHint':False,'openWorldHint':False})
            for n in ALL_TOOLS]


def reply(id_, result=None, error=None):
    obj={'jsonrpc':'2.0','id':id_}
    if error is None:obj['result']=result
    else:obj['error']=error
    sys.stdout.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
    sys.stdout.flush()


def serve(store:HistoryStore):
    initialized=False
    for line in sys.stdin:
        if len(line)>100_000:
            continue
        try:
            req=json.loads(line)
            if not isinstance(req,dict) or req.get('jsonrpc')!='2.0':
                continue
            name=req.get('method')
            request_id=req.get('id')
            if request_id is None:  # notifications are expected and do not get responses
                if name=='notifications/initialized':initialized=True
                continue
            if name=='initialize':
                reply(request_id,{'protocolVersion':VERSION,
                      'capabilities':{'tools':{'listChanged':False}},
                      'serverInfo':{'name':'ftec5510-frozen-history-readonly','version':'1.0.0'}})
            elif name=='ping':
                reply(request_id,{})
            elif name=='tools/list':
                reply(request_id,{'tools':tools_list()})
            elif name=='tools/call':
                if not initialized:
                    reply(request_id,error={'code':-32000,'message':'Initialize MCP session first'})
                    continue
                params=req.get('params') or {}
                tool=params.get('name')
                args=params.get('arguments') or {}
                if tool not in ALL_TOOLS or not isinstance(args,dict) or set(args)!={'transaction_id'}:
                    reply(request_id,error={'code':-32602,'message':'Unknown tool or invalid arguments'})
                    continue
                try:
                    result=store.call(tool,args['transaction_id'])
                    reply(request_id,{'content':[{'type':'text','text':json.dumps(result,ensure_ascii=False)}],
                                      'isError':False})
                except (StoreError,ValueError,sqlite3.Error) as exc:
                    reply(request_id,{'content':[{'type':'text','text':'tool_denied: '+str(exc)[:150]}],
                                      'isError':True})
            else:
                reply(request_id,error={'code':-32601,'message':'Unknown MCP method'})
        except Exception as exc:
            print('MCP request error: '+type(exc).__name__,file=sys.stderr,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--db',type=Path,default=Path(__file__).resolve().parent/'data'/'bank_history.sqlite3')
    ap.add_argument('--split',choices=('train','validation','test'),default='validation')
    args=ap.parse_args()
    with HistoryStore(args.db,args.split) as store:
        serve(store)


if __name__=='__main__':
    main()
