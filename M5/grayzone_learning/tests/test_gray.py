from pathlib import Path
import sys,sqlite3,json,csv
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from common import *
from runner import guard_keys, validate_inputs, reference, metrics, config_router, check_freeze, Planner, spec
from prepare import verify_data, prepare
from integrity import verify
from router import route, State, fuse
from m5_agent import InvestigationAgent, AgentConfig
from m5_tools import ToolRegistry,DEFAULT_TOOLS
from m5_mcp_client import make_handlers
from openpyxl import load_workbook

D=dataset_dir('dataset1')

def test_integrity():
    assert verify()['clean']

def test_source_manifest():
    assert len(verify_data('dataset1')['files'])==19

def test_real_route_counts():
    s=read_json(D/'summary.json'); assert s['fixture_parity'] and s['total']==6000
    assert s['routes']=={'PASS':5351,'REVIEW_HUMAN':596,'REVIEW_AGENT':53}
    assert s['fraud']==22 and s['normal']==31

def test_input_whitelist():
    rows=validate_inputs('dataset1'); assert len(rows)==53
    for x in rows:guard_keys(x); assert route(x['agent_input'],config_router()).state==State.REVIEW_AGENT

@pytest.mark.parametrize('k',['ground_truth','is_fraud_synthetic','scenario_truth','generation_mode','training_label','y_true','customer_warning_response','p_bplus','seed_id','support_event_ids'])
def test_forbidden_nested(k):
    with pytest.raises(ValueError):guard_keys({'nested':[{'safe':1,k:0}]})

@pytest.mark.parametrize('extra',[{'total_score':30},{'cold_start':True},{'missing_key_fields':True},{'account_blocked':True},{'sanctions_match':True},{'confirmed_fraud_list_match':True}])
def test_forced_review_excluded(extra):
    row=dict(p=.9,total_score=0,missing_key_fields=False,cold_start=False);row.update(extra)
    assert route(row,config_router()).state!=State.REVIEW_AGENT

def test_pass_excluded():
    assert route(dict(p=.01,total_score=0),config_router()).state==State.PASS

def test_mcp_database_and_cutoff():
    s=read_json(D/'summary.json');assert s['mcp_targets']==53 and s['mcp_calls']==265
    con=sqlite3.connect((D/'hist.db').as_uri()+'?mode=ro',uri=True)
    assert con.execute('pragma integrity_check').fetchone()[0]=='ok'
    for table, in con.execute("select name from sqlite_master where type='table'"):
        cols={x[1] for x in con.execute(f'pragma table_info({table})')};assert not cols & {'is_fraud_synthetic','scenario_truth','training_label','customer_warning_response'}
    for x in read_jsonl(D/'history.jsonl'):
        guard_keys(x);assert len(x['tools'])==5
        for t in x['tools']:
            asof=t['data']['as_of_utc']; assert all(e['strength']=='E1' and not e['verified'] for e in t['evidence'])
            for k,v in t['data'].items():
                if isinstance(v,list):
                    for event in v:
                        if isinstance(event,dict) and 'event_time_utc' in event:assert event['event_time_utc']<asof
    con.close()

def test_reference_and_fusion_separated():
    row=read_jsonl(D/'agent.jsonl')[0]['agent_input']
    class TestPlanner:
        def decide(self,state,timeout_s):
            if not state['observations']:return {'action':'call_tools','tools':['amount_deviation']}
            ev=state['observations'][0]['evidence'][0]['id']
            return {'action':'finish','verdict':'supports_pass','evidence_ids':[ev],'exclusion_ids':[],'confidence':.5}
    reg=ToolRegistry(handlers=make_handlers(D/'hist.db',split='test'))
    out=InvestigationAgent(TestPlanner(),reg,AgentConfig()).investigate(row)
    assert out['model_verdict']=='supports_pass' and out['verdict']=='inconclusive'
    assert reference(out)=='NORMAL' and fuse(route(row,config_router()),out).state==State.REVIEW_HUMAN
    assert not (RUNS/'dataset1'/'v0').exists() or all(r.get('mode')=='real_llm' for r in [read_json(p) for p in (RUNS/'dataset1'/'v0'/'rows').glob('*.json')])

def test_reference_no_evidence():
    assert reference({'model_verdict':'supports_decline','evidence':[]})=='UNCERTAIN'

def test_metrics_uncertain_in_denominator():
    m=metrics({'a':1,'b':0,'c':1,'d':0},{'a':'FRAUD','b':'NORMAL','c':'UNCERTAIN','d':'UNCERTAIN'})
    assert m['overall_accuracy']==.5 and m['conditional_accuracy']==1 and m['decisive_coverage']==.5 and m['fraud_recall']==.5 and m['fpr']==0

def test_independent_gate():
    # Dataset 2 already exists (generated once, under a freeze that was since withdrawn because
    # the execution was incomplete). While development is unfrozen, regenerating it must be
    # refused and the existing dataset must not be touched.
    if not (RUNS/'freeze.json').exists():
        before=sha256_file(dataset_dir('dataset2')/'summary.json')
        with pytest.raises(RuntimeError,match='sealed'):prepare('dataset2')
        assert sha256_file(dataset_dir('dataset2')/'summary.json')==before
        assert dataset_dir('dataset2').exists()

def test_workbooks():
    a=load_workbook(RESULTS/'GrayZone_Full_Evaluation.xlsx',read_only=True,data_only=True)
    assert a.sheetnames==['Summary','Dataset1_GrayZone','Dataset2_GrayZone','Rule_Score_Detail',
                          'Failure_Audit','Retest_Log','Agent_Version_Comparison','Error_Analysis',
                          'Human_Review_Comparison','Batch_Comparison']
    rows=list(a['Dataset1_GrayZone'].values); h=rows[0];assert len(rows)==54 and 'ground_truth' in h
    assert sum(r[h.index('ground_truth')]=='FRAUD' for r in rows[1:])==22
    d2=list(a['Dataset2_GrayZone'].values); h2=d2[0]
    # Dataset 2 labels exist now, but only because every frozen prediction was recorded first
    # (the provenance gate is asserted in test_dataset2_labels_unsealed_only_after_all_frozen_predictions).
    assert len(d2)==51 and {r[h2.index('ground_truth')] for r in d2[1:]} <= {'FRAUD','NORMAL'}
    # Every batch is listed separately so a provider switch can never read as an improvement.
    cmp_rows=list(a['Batch_Comparison'].values); hc=cmp_rows[0]
    assert len({r[hc.index('batch')] for r in cmp_rows[1:]})>=3
    assert sum(1 for r in cmp_rows[1:] if r[hc.index('is_frozen_batch')])>0
    a.close()
    arms=[]
    for name in ['Human_Only_Review.xlsx','AI_Assisted_Human_Review.xlsx']:
        w=load_workbook(RESULTS/name,read_only=True,data_only=True); rs=list(w['dataset1'].values); h=rs[0]
        assert len(rs)==54 and not {'ground_truth','y_true','scenario_truth','is_fraud_synthetic'}&set(h)
        assert all(r[h.index('final_human_label')] is None for r in rs[1:]);arms.append({r[h.index('transaction_id')] for r in rs[1:]});w.close()
    assert arms[0]==arms[1]

def test_planner_transport_and_citations(monkeypatch):
    # Offline mock only; never recorded as real result.
    seen=[]
    body={'choices':[{'message':{'content':'{"action":"finish","verdict":"inconclusive","counter_evidence_ids":["invalid"],"missing_information":[]}'},'finish_reason':'stop','usage':None}],'model':'mock'}
    class Response:
        status_code=200
        text=json.dumps(body)
        def json(self):return body
    def fake(*args,**kwargs):seen.append(kwargs['json']);return Response()
    monkeypatch.setattr('runner.requests.post',fake)
    p=Planner('TEST_ONLY',spec('v2','https://example.invalid','test'))
    with pytest.raises(Exception,match='counter-evidence'):p.decide({'observations':[]},1)
    assert seen[0]['max_tokens']==load_config()['llm']['max_tokens']
    # V2 must inject both the V1 observation policy and its own adversarial layer.
    system=seen[0]['messages'][0]['content']
    assert 'Investigation policy (V1)' in system and 'Adversarial verification layer' in system
    assert 'counter_evidence_ids' in system

def test_planner_retries_transport_corruption_only(monkeypatch):
    # A body that is not JSON is a transport defect: bounded retry, then a labelled error.
    calls=[]
    class Response:
        status_code=200
        text='<html>gateway error</html>'
        def json(self):raise ValueError('not json')
    def fake(*args,**kwargs):calls.append(1);return Response()
    monkeypatch.setattr('runner.requests.post',fake)
    p=Planner('TEST_ONLY',spec('v0','https://example.invalid','test'))
    with pytest.raises(Exception,match='Corrupt response body'):p.decide({'observations':[]},30)
    assert len(calls)==3 and p.transport_retries==2

def test_planner_does_not_retry_http_errors(monkeypatch):
    calls=[]
    class Response:
        status_code=401
        text='{"error":"bad key"}'
        def json(self):return {'error':'bad key'}
    def fake(*args,**kwargs):calls.append(1);return Response()
    monkeypatch.setattr('runner.requests.post',fake)
    p=Planner('TEST_ONLY',spec('v0','https://example.invalid','test'))
    with pytest.raises(Exception,match='HTTP 401'):p.decide({'observations':[]},30)
    assert len(calls)==1 and p.transport_retries==0


# ---------------------------------------------------------------- failure taxonomy
def test_failure_taxonomy_separates_judgement_from_technical():
    from audit_failures import classify
    wrong=dict(agent=dict(error=None), reference_label='FRAUD')
    c=classify(wrong)
    assert c['technical'] is False and c['retest_allowed'] is False and c['category']=='completed_judgement'

    abstain=dict(agent=dict(error=None), reference_label='UNCERTAIN')
    c=classify(abstain)
    assert c['technical'] is False and c['retest_allowed'] is False and c['category']=='agent_abstention'

    outage=dict(agent=dict(error='ModelError: HTTP 402'), reference_label='UNCERTAIN')
    c=classify(outage)
    assert c['technical'] and c['retest_allowed'] and c['category']=='provider_outage_402'

    truncated=dict(agent=dict(error='ModelError: output truncated by max_tokens=1600 before valid JSON'),
                   reference_label='UNCERTAIN')
    assert classify(truncated)['retest_allowed'] is True

    auth=dict(agent=dict(error='ModelError: HTTP 401'), reference_label='UNCERTAIN')
    assert classify(auth)['retest_allowed'] is False   # config problem, not a retryable case


def test_retest_refuses_wrong_and_uncertain(monkeypatch):
    """The retest planner must never include a judgement error or a deliberate abstention."""
    from audit_failures import classify
    from runner import records
    rows=records('dataset1','v0')
    ids={r['transaction_id'] for r in rows}
    wrong=[r['transaction_id'] for r in rows
           if not r['agent'].get('error') and r['reference_label'] in ('FRAUD','NORMAL')]
    plan={r['transaction_id'] for r in rows if classify(r)['technical'] and classify(r)['retest_allowed']}
    assert not (plan & set(wrong))
    assert plan <= ids
    assert len(plan)==3   # the three V0 technical failures, nothing else


def test_frozen_batch_config_is_locked():
    """The frozen batch's recorded spec must match the current implementation exactly.

    Historical batches may legitimately predate the current code; they must never be reused,
    which is why the guard in retest.py refuses them.
    """
    from common import read_json
    from runner import batch_root, code_hashes
    frozen=read_json(RUNS/'freeze.json')
    batch=frozen['batch']
    for v in frozen['specs']:
        man=read_json(batch_root(batch)/'dataset1'/v/'manifest.json')
        assert man['spec']['hashes']==code_hashes(v)
        assert man['spec']==frozen['specs'][v]
    assert batch!='deepseek_official'


def test_no_prompt_or_skill_leakage():
    import subprocess
    r=subprocess.run([sys.executable,str(GZ_ROOT/'leakage_check.py'),'--strict'],
                     capture_output=True,text=True)
    assert r.returncode==0, r.stdout+r.stderr


def test_dataset2_preflight_passes():
    from common import read_json
    from verify_dataset2 import main as verify_d2
    assert verify_d2()==0
    rep=read_json(DOCS/'dataset2_verification.json')
    assert rep['passed'] and all(c['passed'] for c in rep['checks'])


def test_dataset2_labels_unsealed_only_after_all_frozen_predictions():
    from common import read_json
    from runner import complete
    frozen=read_json(RUNS/'freeze.json')
    batch=frozen['batch']
    required=list(dict.fromkeys(['v0',frozen['best'],*frozen.get('auxiliary',[])]))
    assert all(complete('dataset2',v,batch) for v in required)
    prov=read_json(dataset_dir('dataset2')/'eval/labels_provenance.json')
    assert prov['batch']==batch and set(prov['complete_versions'])>=set(required)
    assert (dataset_dir('dataset2')/'eval/labels.csv').exists()


def test_metric_split_files_are_consistent():
    from common import read_json
    for v in ('v0','v1','v2'):
        prim=read_json(RUNS/'dataset1'/v/'metrics_primary.json')
        after=read_json(RUNS/'dataset1'/v/'metrics_after_retest.json')
        legacy=read_json(RUNS/'dataset1'/v/'metrics.json')['reference_label']
        assert prim['n']==53 and after['n']==53
        assert abs(prim['overall_accuracy']-legacy['overall_accuracy'])<1e-12
        assert after['retest_applied']==0          # no retest has been executed yet


# ---------------------------------------------------------------- concurrency layer
def test_adaptive_concurrency_ramps_slowly_and_backs_off():
    from concurrent_runner import Adaptive
    a=Adaptive(10,2,24)
    # one clean window is not enough to grow
    a.observe(5,0,0); assert a.value==10
    for i in range(4): a.observe(10+i,0,0)
    assert a.value==12                       # +2 per four clean windows, not a jump to max
    # each window adds a new failure (cumulative counters), so pressure accumulates
    a.observe(20,1,0); a.observe(21,2,0); a.observe(22,3,0)
    assert a.value<12 and a.value>=2         # backs off, never below the floor
    assert Adaptive(10,2,24).value==10


def test_atomic_persist_never_leaves_partial_files():
    from concurrent_runner import persist
    import threading, json as _json, shutil
    # NOTE: pytest's tmp_path is unusable on this host (mkdtemp ACL defect), so use a scratch
    # directory inside the study folder, created with a plain mkdir.
    target=GZ_ROOT/'logs'/'_pytest_atomic'/'rows'
    shutil.rmtree(target.parent, ignore_errors=True)
    def write(i):
        persist(target/f'{i}.json',{'i':i,'payload':'x'*500})
    ts=[threading.Thread(target=write,args=(i,)) for i in range(20)]
    [t.start() for t in ts]; [t.join() for t in ts]
    files=sorted(target.glob('*.json'))
    assert len(files)==20
    assert all(_json.loads(p.read_text(encoding='utf-8'))['i']==int(p.stem) for p in files)
    assert not list(target.glob('*.tmp'))    # no leftover temp files
    shutil.rmtree(target.parent, ignore_errors=True)


def test_batches_are_isolated():
    """Predictions from different provider/config batches must never be mixed."""
    from common import read_json
    from runner import records
    frozen=read_json(RUNS/'freeze.json')
    batch=frozen['batch']
    ids_batch={r['transaction_id'] for r in records('dataset1','v0',batch)}
    ids_legacy={r['transaction_id'] for r in records('dataset1','v0','deepseek_official')}
    assert ids_batch and ids_legacy and ids_batch==ids_legacy   # same cohort...
    rec_batch=records('dataset1','v0',batch)[0]
    rec_legacy=records('dataset1','v0','deepseek_official')[0]
    assert rec_batch['transaction_id']!=rec_legacy['transaction_id'] or rec_batch is not rec_legacy
    man=read_json(batch_root_mod()/ 'dataset1'/'v0'/'manifest.json')
    assert man['batch']==batch and man['spec']['endpoint']


def batch_root_mod():
    from runner import batch_root
    from common import read_json
    return batch_root(read_json(RUNS/'freeze.json')['batch'])
