"""补充的 M5 兼容路由边界测试（13 条）；原 ZIP 未包含 M3 的同名原始测试。
本文件不修改 router.py，也不冒充 M3 的原始冻结验收记录。
"""
from router import RouterConfig, State, route

C = RouterConfig(t_low=.126206, t_high=1.0)
CASES = [
    ('approved hard control', {'p': .01, 'account_blocked': True}, RouterConfig(.1, approved_controls=('account_blocked',)), State.DECLINE, '1a'),
    ('shadow account', {'p': .01, 'account_blocked': True}, C, State.REVIEW_HUMAN, '1b'),
    ('shadow sanctions', {'p': .01, 'sanctions_match': True}, C, State.REVIEW_HUMAN, '1b'),
    ('shadow fraud', {'p': .01, 'confirmed_fraud_list_match': True}, C, State.REVIEW_HUMAN, '1b'),
    ('missing', {'p': .01, 'missing_key_fields': True}, C, State.REVIEW_HUMAN, '2'),
    ('cold', {'p': .01, 'cold_start': True}, C, State.REVIEW_HUMAN, '2'),
    ('rule hit exactly', {'p': .01, 'total_score': 30}, C, State.REVIEW_HUMAN, '3'),
    ('rule hit above', {'p': .01, 'total_score': 50}, C, State.REVIEW_HUMAN, '3'),
    ('gray lower inclusive', {'p': .126206}, C, State.REVIEW_AGENT, '4'),
    ('gray interior', {'p': .3}, C, State.REVIEW_AGENT, '4'),
    ('gray upper inclusive', {'p': 1.0}, C, State.REVIEW_AGENT, '4'),
    ('fast below', {'p': .126205}, C, State.PASS, '6'),
    ('high above t_high', {'p': .9}, RouterConfig(.1, t_high=.6), State.REVIEW_HUMAN, '5'),
]


def main():
    for name, row, cfg, expect, step in CASES:
        result = route(row, cfg)
        assert result.state is expect and result.step == step, (name, result)
        print('PASS', name)
    print(f'PASS {len(CASES)} reconstructed M5 compatibility gate cases')


if __name__ == '__main__':
    main()
