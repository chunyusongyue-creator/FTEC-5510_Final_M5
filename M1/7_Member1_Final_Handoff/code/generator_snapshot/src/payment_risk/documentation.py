"""Machine-readable feature dictionary and small human-review examples."""
from pathlib import Path
from .features import BASE_NUMERIC, BASE_CATEGORICAL, CONTEXT_NUMERIC, CONTEXT_CATEGORICAL
from .io import write_csv, write_json

DESCRIPTIONS = {
    'transaction_id': ('交易唯一标识', '仅关联，不进模型'),
    'account_id_hash': ('合成付款账户标识', '实体切分键，不进模型'),
    'customer_id_hash': ('合成客户标识', '一客户一账户，不进模型'),
    'split': ('训练/验证/测试集合', '只用于数据管理，不进模型'),
    'event_time_utc': ('当前支付请求时间', 'UTC ISO8601'),
    'decision_time_utc': ('初始风险决策时点', '当前等于请求时间，不代表实测耗时'),
    'evidence_time_utc': ('该视图证据可用时间', '初始视图等于decision；enriched可能晚8秒'),
    'amount': ('当前支付金额', 'HKD，正数'),
    'currency': ('支付币种', '固定HKD'),
    'payment_rail': ('模拟支付轨道', '固定synthetic_instant'),
    'channel': ('支付渠道', '固定mobile，预留扩展'),
    'customer_segment': ('客户类型', 'Retail / SME / Corporate'),
    'history_txn_count': ('画像历史笔数', '决策前30天已结算支付笔数，不含当前'),
    'account_age_days': ('账户开立至当前的天数', '当前时间减账户创建时间'),
    'available_balance': ('当前支付前可用余额', '期初余额+已结算入账-已结算出账，HKD'),
    'balance_ratio': ('当前金额占可用余额比例', 'amount/available_balance；分母<=0为null'),
    'amount_vs_customer_median': ('当前金额相对客户典型金额倍数', 'amount/过去30天支付中位数；无历史为null'),
    'amount_percentile_customer': ('当前金额在历史中的分位排名', '历史金额<=当前金额的比例；0–1；无历史为null'),
    'txn_count_window': ('近10分钟支付笔数', '过去已结算笔数+当前请求一次'),
    'sum_amount_window': ('近10分钟累计支付金额', '过去已结算金额+当前金额，HKD'),
    'txn_count_p95': ('客户窗口笔数P95阈值', '历史事件锚定窗口P95，下限为config中的3'),
    'sum_amount_p95': ('客户窗口金额P95阈值', '历史足够用30天事件锚定P95；不足用segment median*8'),
    'inter_arrival_sec': ('距上一笔已结算支付的间隔', '秒；无历史为null'),
    'same_payee_count_window': ('近10分钟向同收款人付款笔数', '已结算历史+当前一次'),
    'round_amount_flag': ('整额标记', '是否为配置单位100HKD的整数倍'),
    'retry_count': ('同支付意图的历史尝试次数', '近10分钟相同payment_intent_id的历史请求数'),
    'verified_network_retry': ('有可见网络失败支持的重试', '同支付意图历史中存在network_failed；规则辅助字段'),
    'applicable_txn_limit': ('适用单笔限额', '按segment配置，HKD；本版不自动阻断超限'),
    'limit_proximity': ('金额相对限额比例', 'amount/applicable_txn_limit，可能大于1'),
    'beneficiary_id_hash': ('合成收款关系标识', '不进模型'),
    'beneficiary_age_days': ('收款关系建立天数', '不是收款银行账户年龄'),
    'is_first_payee': ('是否首次成功向此关系付款', '决策前全部历史没有已结算支付'),
    'payee_prior_txn_count_30d': ('过去30天向此收款人的付款次数', '已结算历史，不含当前'),
    'payee_name_match_status': ('付款前收款信息核验状态', 'match / partial_match / mismatch / unable_to_confirm'),
    'recent_payee_change': ('收款关系资料是否近期变更', '可见变更距当前0至7天'),
    'payee_network_risk': ('先验收款网络风险代理', '历史外部告警数/关联数；0–1；不使用当前标签'),
    'beneficiary_bank_risk': ('外生银行风险属性', '预先生成银行池：低风险Beta(2,7)、高风险Beta(9,1.5)混合；场景按不同概率选择已有银行，不按当前标签赋风险值'),
    'payment_purpose': ('客户提供的付款用途占位', '固定可观测占位，不含生成器真实理由'),
    'payee_category': ('收款人类别', 'family/retail/education/supplier/services'),
    'device_id_hash': ('合成设备标识', '不进模型'),
    'device_age_days': ('设备首次出现至当前天数', '已知设备注册时间差'),
    'device_change_flag': ('设备相对成功支付历史是否新颖', '没有历史时为true，但不直接证明欺诈'),
    'ip_country': ('当前会话IP国家', '合成位置，不等于用户真实所在地'),
    'geo_distance_km': ('当前IP与上一成功支付IP距离', 'Haversine球面距离；无历史为null'),
    'login_fail_count_1h': ('过去1小时认证失败次数', '按可见auth_failure事件计数'),
    'auth_method': ('当前认证方式', 'app_approval/sms_otp/biometric；可扩展'),
    'auth_method_novel': ('认证方式在近30天是否未出现', '无历史为null'),
    'ip_country_novel': ('IP国家在近30天是否未出现', '无历史为null'),
    'sca_result': ('当前强认证状态', '本版支付主要为success；成功不能排除APP'),
    'session_risk': ('会话异常分数', '.25*新设备+.2*新认证+.2*新IP+.25*min(失败次数/3,1)+.1*距离>=1000，封顶1'),
    'inflow_sum_window': ('近30分钟已到账金额', '仅已结算、可见入账，HKD'),
    'outflow_sum_window': ('近30分钟历史已流出金额', '仅已结算支付，不含当前，HKD'),
    'projected_outflow_sum_window': ('包含当前请求的预计流出', 'outflow_sum_window+amount，HKD'),
    'in_out_ratio': ('预计流出/已到账流入', 'projected_outflow_sum_window/inflow_sum_window；无流入为null'),
    'source_counterparty_count': ('近30分钟不同资金来源数', '对已结算入账来源去重'),
    'funds_latency_sec': ('距最近已到账资金的秒数', '观察代理，不是秘密资金链追踪；无入账为null'),
    'new_payee_count': ('近30分钟流出涉及新关系数', '关系年龄<=30天，另含当前新/首次收款人，去重'),
    'payer_country': ('付款方国家', '本版固定HK'),
    'payee_country': ('收款方国家', 'HK/CN/SG/GB/US'),
    'corridor': ('支付国家路径', 'payer_country->payee_country'),
    'is_cross_border': ('是否跨境', 'payer_country != payee_country'),
    'corridor_novelty': ('该路径相对历史的新颖性', '1-近30天该收款国占比；0–1；无历史为null'),
    'amount_vs_corridor': ('金额相对自身历史路径倍数', '当前金额/自身过去30天该路径中位数；无该路径为null'),
    'stated_income_or_turnover_band': ('申报收入/营业额档位', 'low/medium/high，含义随segment变化'),
    'normal_amount_upper': ('画像配置的正常单笔规模上界', 'segment+band映射，不等于余额/限额，也不证明欺诈'),
    'category_novelty': ('收款类别新颖性', '1-近30天该类别占比；无历史为null'),
    'txn_time_local': ('交易本地时间', 'UTC转换Asia/Hong_Kong，含时区偏移'),
    'time_novelty': ('交易时段新颖性', '1-过去30天同4小时时段占比；无历史为null'),
    'instruction_urgency': ('付款紧迫程度', 'low/medium/high；不是标签'),
    'customer_contact_context': ('客户可报告的接触情境', 'normal/unknown_contact/remote_guidance/impersonation_claim/pressure_or_threat'),
    'customer_warning_response': ('客户对提示的回应', 'no_concern/uncertain/pressured/insists_to_continue/cancelled/not_shown'),
    'sanctions_match': ('候选模拟名单控制', '默认false，独立于欺诈标签，未批准不拒绝'),
    'confirmed_fraud_list_match': ('候选模拟已确认欺诈名单控制', '默认false，不从生成真值倒推'),
    'account_blocked': ('候选账户冻结控制', '默认false，不参与S1–S8评分'),
}


def export_documentation(initial, enriched, labels, decisions, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    base = set(BASE_NUMERIC + BASE_CATEGORICAL)
    context = set(CONTEXT_NUMERIC + CONTEXT_CATEGORICAL)
    unknown = set(initial[0]) - set(DESCRIPTIONS)
    if unknown:
        raise ValueError(f'字典未覆盖字段：{unknown}')
    dictionary = []
    for key in initial[0]:
        description, definition = DESCRIPTIONS[key]
        values = [r[key] for r in enriched if r[key] is not None]
        value = values[0] if values else None
        kind = 'boolean' if isinstance(value, bool) else 'integer' if isinstance(value, int) else 'number' if isinstance(value, float) else 'string'
        dictionary.append({'field': key, 'description_zh': description, 'definition_zh': definition,
                           'type': kind, 'nullable': any(r[key] is None for r in initial + enriched),
                           'ml_role': 'base' if key in base else 'additional_context' if key in context else 'rule_or_metadata_only',
                           'evidence_stage': 'see per-row evidence_time; late S7 fields masked in initial' if key in context else 'initial'})
    write_csv(output / 'FEATURE_DICTIONARY.csv', dictionary)
    write_json(output / 'FEATURE_SCHEMA.json', {'fields': dictionary,
               'note': 'CSV exports blank for null; booleans True/False. Use explicit allowlists for ML, not all columns.',
               'labels': {'scenario_truth': 'S1–S8 or NONE; primary generated episode, not all rule hits',
                          'generation_mode': 'ordinary / clean_single_scene / multi_signal; generator audit only, never ML/rule input',
                          'episode_subtype': 'mechanism subtype for audit; never an online input',
                          'injected_signals': 'explicit additional or intrinsic overlapping dimensions; audit only',
                          'is_fraud_synthetic': '0/1 hidden latent mechanism truth', 'training_label': 'possibly noisy training target',
                          'action_truth': 'UNSPECIFIED until governance policy exists', 'gray_zone_truth': 'UNSPECIFIED; model dependent',
                          'support_event_ids': 'semicolon-separated observed events attached to generated episode'}})
    traces = {d['transaction_id']: d for d in decisions}
    examples = []
    for scene in ['NONE'] + [f'S{i}' for i in range(1, 9)]:
        for y in [0, 1]:
            row = next((r for r in initial if r['split'] == 'test' and labels[r['transaction_id']]['scenario_truth'] == scene and labels[r['transaction_id']]['is_fraud_synthetic'] == y), None)
            if row is None:
                continue
            truth, decision = labels[row['transaction_id']], traces[row['transaction_id']]
            examples.append({'transaction_id': row['transaction_id'], 'scenario_for_review_only': scene,
                             'truth_for_review_only': y, 'benign_context_for_review_only': truth['benign_context'],
                             'amount': row['amount'], 'amount_vs_customer_median': row['amount_vs_customer_median'],
                             'txn_count_window': row['txn_count_window'], 'is_first_payee': row['is_first_payee'],
                             'device_change_flag': row['device_change_flag'], 'initial_rule_score': decision['total_score'],
                             'initial_rule_action': decision['action'], 'rule_ids': ';'.join(h['rule_id'] for h in decision['rule_hits'])})
    write_csv(output / 'HUMAN_REVIEW_EXAMPLES_NOT_MODEL_INPUT.csv', examples)
