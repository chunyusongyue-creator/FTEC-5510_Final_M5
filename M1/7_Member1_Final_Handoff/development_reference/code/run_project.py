"""在 VS Code 中直接运行本文件即可执行完整项目。"""
from pathlib import Path
import argparse
import copy
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))


def main():
    parser = argparse.ArgumentParser(description='Member 1 支付风险项目：数据、规则、B+、统计')
    parser.add_argument('command', nargs='?', choices=['run', 'quick', 'data', 'repeat', 'stress'], default='run')
    parser.add_argument('--config', default=str(ROOT / 'config' / 'default.json'))
    parser.add_argument('--output', default=None, help='项目内的相对目录')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--dataset-seeds', default='5510,5511,5512')
    args = parser.parse_args()
    try:
        import sklearn
    except ImportError:
        raise SystemExit('请先选择本项目 .venv/bin/python 解释器，并安装 requirements.txt 中的依赖。详见交付包根目录README.md。')
    from payment_risk.io import safe_output
    from payment_risk.pipeline import run, repeat
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.seed is not None:
        config['seed'] = args.seed
    if args.command == 'quick':
        config.update(accounts=150, transactions=3000, model_seeds=[11], bootstrap_repetitions=200)
    if args.command == 'repeat':
        seeds = [int(x.strip()) for x in args.dataset_seeds.split(',')]
        if len(set(seeds)) != len(seeds) or len(seeds) < 2:
            raise SystemExit('重复实验至少提供两个不同的数据种子。')
        repeat(config, safe_output(args.output or 'outputs/repeated_datasets'), seeds)
    elif args.command == 'stress':
        cases = {'low_base_rate': {'fraud_rate': .005}, 'label_noise': {'label_noise_rate': .02},
                 'cold_start': {'cold_start_rate': .25}, 'missing_context': {'context_missing_rate': .3},
                 'amount_shift': {'stress_amount_scale': 1.8}}
        for name, changes in cases.items():
            cfg = copy.deepcopy(config)
            cfg.update(changes)
            run(cfg, safe_output(f"{args.output or 'outputs/stress'}/{name}"), skip_models=True)
    else:
        default_out = 'outputs/quick' if args.command == 'quick' else 'outputs/main'
        run(config, safe_output(args.output or default_out), skip_models=args.command == 'data')


if __name__ == '__main__':
    main()
