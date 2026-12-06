"""Read-only reproduction of an already frozen final-result bundle; no tuning."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def reproduce(bundle,output):
    manifest=json.loads((bundle/'manifest.json').read_text())
    for name,expected in manifest['sha256'].items():
        if sha(bundle/name)!=expected:raise ValueError('交付文件发生变化：'+name)
    policy=bundle/'code/policy_v1.2'
    lock=json.loads((policy/'FREEZE.json').read_text())
    for name,expected in lock['sha256'].items():
        if sha(policy/name)!=expected:raise ValueError('冻结规则发生变化：'+name)
    assert sha(bundle/'code/provenance/FORMAL_DATA_MANIFEST.json')==lock['formal_data_manifest_sha256']
    for name,expected in lock['validation_sha256'].items():
        file=bundle/'data/validation'/name[5:] if name.startswith('data_') else bundle/'results/validation'/name
        assert sha(file)==expected,name
    if output.exists():raise FileExistsError('已有复现输出，不覆盖。')
    output.mkdir(parents=True)
    sys.path.insert(0,str(bundle/'code/generator_snapshot/src'))
    from payment_risk.scenario_audit import load_csv
    from payment_risk.evaluation import metrics
    from payment_risk.io import write_csv
    spec=importlib.util.spec_from_file_location('reproduce_final_rules',policy/'rules.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    config=json.loads((policy/'config.json').read_text())
    matched=[]
    for split in ['validation','test']:
        labels={r['transaction_id']:r for r in load_csv(bundle/f'data/{split}/labels.csv')}
        summary=[]
        for view,name in [('initial','base_features'),('enriched','context_features')]:
            rows=load_csv(bundle/f'data/{split}/{name}.csv')
            assert all(r['split']==split for r in rows)
            assert {r['transaction_id'] for r in rows}==set(labels)
            decisions=[module.evaluate(row,config) for row in rows]
            directory=output/split;directory.mkdir(exist_ok=True)
            traces=directory/f'A_v1.2_{view}_rule_traces.jsonl'
            traces.write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in decisions))
            assert traces.read_bytes()==(bundle/f'results/{split}'/traces.name).read_bytes(),traces.name
            matched.append(str(traces.relative_to(output)))
            y=[labels[r['transaction_id']]['is_fraud_synthetic'] for r in rows]
            summary.append({'policy_version':config['policy_version'],'view':view,'split':split,
                            **metrics(y,[d['action']=='REVIEW' for d in decisions],[d['total_score']/100 for d in decisions])})
        path=output/split/'overall_results.csv';write_csv(path,summary)
        assert path.read_bytes()==(bundle/f'results/{split}/overall_results.csv').read_bytes()
        matched.append(str(path.relative_to(output)))
    print('固定规则复现完成，逐笔依据和整体结果完全一致。未修改参数。')
    return matched


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args()
    reproduce(args.bundle.resolve(),(args.output or args.bundle/'reproduced_results').resolve())
