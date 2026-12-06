"""Recreate the fixed formal data only, with no scoring, learning or tuning."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def regenerate(bundle,output):
    snapshot=bundle/'code/generator_snapshot'
    lock=json.loads((snapshot/'FREEZE.json').read_text())
    for name,expected in lock['sha256'].items():
        assert hashlib.sha256((snapshot/name).read_bytes()).hexdigest()==expected,name
    sys.path.insert(0,str(snapshot/'src'))
    from payment_risk.generator import generate
    from payment_risk.features import build_features
    from payment_risk.io import write_csv
    config=json.loads((snapshot/'config/default.json').read_text())
    config['seed']=20261107
    if output.exists():raise FileExistsError('已有生成目录，不覆盖。')
    output.mkdir(parents=True)
    a,p,d,e,l=generate(config)
    initial,enriched,provenance=build_features(a,p,d,e,config)
    for name,rows in [('accounts',a),('beneficiaries',p),('devices',d),('raw_events',e),('feature_provenance',provenance)]:
        write_csv(output/'history'/(name+'.csv'),rows)
    for split in ['train','validation','test']:
        base=[r for r in initial if r['split']==split]
        context=[r for r in enriched if r['split']==split]
        for name,rows in [('base_features',base),('context_features',context),('labels',[l[r['transaction_id']] for r in base])]:
            write_csv(output/split/(name+'.csv'),rows)
    matched=[]
    for file in sorted(output.rglob('*.csv')):
        relative=file.relative_to(output)
        assert file.read_bytes()==(bundle/'data'/relative).read_bytes(),str(relative)
        matched.append(str(relative))
    print(f'固定生成方式重建完成，{len(matched)}个数据文件与交付数据逐文件一致；未重新选择规则或参数。')
    return matched


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args()
    regenerate(args.bundle.resolve(),(args.output or args.bundle/'recreated_data').resolve())
