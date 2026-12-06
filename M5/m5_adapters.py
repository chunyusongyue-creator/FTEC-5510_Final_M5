"""M1/M3 交付适配层：把三个成员提供的冻结 CSV 显式关联成 M5 输入。

必须提供 M3 已校准概率的独立文件；不会自己训练模型或读取 Ground Truth 预测。
字段名不明确时失败关闭/拒绝导入，避免静默地把 NaN 当作零风险。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import csv
import json

KEY_CANDIDATES = ('transaction_id', 'txn_id', 'tx_id', 'id')


def read_csv(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with Path(path).open('r', encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f'line {n} of {path} is not JSON object')
            out.append(value)
    return out


def _key(row: dict[str, Any]) -> str:
    for k in KEY_CANDIDATES:
        if row.get(k) not in ('', None):
            return str(row[k])
    raise ValueError('找不到交易唯一标识，请提供 transaction_id / txn_id / tx_id / id')


def _index(rows: list[dict[str, Any]], source: str) -> dict[str, dict[str, Any]]:
    out = {}
    for row in rows:
        k = _key(row)
        if k in out:
            raise ValueError(f'{source} 出现重复交易 ID: {k}')
        out[k] = row
    return out


def _find(row: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if row.get(k) not in (None, ''):
            return row[k]
    return None


def _boolish(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or value == '':
        return None
    if str(value).strip().lower() in ('true', '1', 'yes'):
        return True
    if str(value).strip().lower() in ('false', '0', 'no'):
        return False
    return None


def assemble_m1_m3(m1_root: str | Path, preds: str | Path,
                   *, split: str = 'test',
                   calibrated_provenance: str,
                   snapshots: str | Path | None = None,
                   pred_b_col: str = 'p_b', pred_bplus_col: str = 'p_bplus') -> list[dict[str, Any]]:
    """产出可用作 m5_run --input 的 dict 列表；绝不选择 test 阈值。"""
    root = Path(m1_root)
    if not calibrated_provenance.strip():
        raise ValueError('请显式提供 M3 的概率校准 provenance / manifest 标识')
    base = _index(read_csv(root / 'data' / split / 'base_features.csv'), 'base_features')
    ctx = _index(read_csv(root / 'data' / split / 'context_features.csv'), 'context_features')
    labels = _index(read_csv(root / 'data' / split / 'labels.csv'), 'labels')
    rules = _index(read_csv(root / 'results' / split / 'A_v1.2_initial_decisions.csv'),
                   'A_v1.2_initial_decisions')
    model = _index(read_csv(preds), 'M3 predictions')
    snapshot_index = _index(read_jsonl(snapshots), 'snapshots') if snapshots else {}
    for name, mapping in [('ctx', ctx), ('labels', labels), ('rules', rules), ('pred', model)]:
        if set(mapping) != set(base):
            raise ValueError(f'{name} 和 base ID 不完全一致；missing={len(set(base)-set(mapping))}, extra={len(set(mapping)-set(base))}')
    result = []
    for txid, b in base.items():
        c, l, r, p = ctx[txid], labels[txid], rules[txid], model[txid]
        p_b = _find(p, pred_b_col)
        p_plus = _find(p, pred_bplus_col)
        if p_b is None:
            raise ValueError(f'{txid} 缺少 {pred_b_col}，需要 M3 冻结预测文件')
        score = _find(r, 'total_score', 'rule_score')
        if score is None:
            raise ValueError(f'{txid} 缺少 M1 total_score / rule_score')
        # 以 M3 冻结预测 CSV 中的路由标记为准，而不是再用 M1 的 missing_reasons
        # 或不一致的 M5 规则重新推断；此标记用于保持 M3/M5 路由完全一致。
        missing = _boolish(_find(p, 'missing_key_fields'))
        if missing is None:
            raise ValueError(f'{txid} M3 冻结预测缺少有效 missing_key_fields')
        # cold_start 仍独立保留审计字段；M3 冻结标记中的 cold-start 应与其兼容。
        hist = _find(b, 'history_txn_count')
        if hist is None:
            raise ValueError(f'{txid} 缺少 history_txn_count，无法判断冷启动')
        try:
            cold = float(hist) < 20
        except (ValueError, TypeError) as exc:
            raise ValueError(f'{txid} history_txn_count 无效') from exc
        if cold and not missing:
            raise ValueError(f'{txid} M3 missing_key_fields=False 但客户冷启动；请先对齐 M3/M4 冻结政策')
        # 校验 M3 与 M1 的规则分数及初始规则动作，拒绝混用不同数据冻结版本。
        frozen_score = _find(p, 'total_score')
        if frozen_score is None or int(float(frozen_score)) != int(float(score)):
            raise ValueError(f'{txid} M3/M1 total_score 不一致')
        frozen_action = _find(p, 'rule_action')
        m1_action = _find(r, 'action', 'decision_state', 'final_decision', 'decision', 'rule_based_decision')
        if frozen_action and m1_action and str(frozen_action).strip().upper() != str(m1_action).strip().upper():
            raise ValueError(f'{txid} M3/M1 rule_action 不一致')
        # 只从 Initial/Base 提供 E1 代理特征；不把 Enriched 的未来客户回应放到
        # Agent 的起点。调查工具仍是显式调用、E1 不允许支持 PASS。
        families = {
            'recent_transactions': ('history_txn_count', 'account_age_days', 'customer_segment',
                                    'amount', 'currency', 'channel', 'payment_rail'),
            'beneficiary_history': ('beneficiary_id_hash', 'beneficiary_age_days',
                                    'payee_prior_txn_count_30d', 'is_first_payee', 'payee_name_match_status'),
            'device_history': ('device_id_hash', 'device_age_days', 'device_change_flag',
                               'login_fail_count_1h', 'sca_result', 'auth_method'),
            'velocity': ('txn_count_window', 'sum_amount_window', 'inter_arrival_sec',
                         'same_payee_count_window', 'txn_count_p95'),
            'amount_deviation': ('amount', 'amount_vs_customer_median',
                                 'amount_percentile_customer', 'normal_amount_upper',
                                 'limit_proximity'),
        }
        proxies = {
            family: {'data': {key: b[key] for key in keys if b.get(key) not in ('', None)},
                     'source': 'M1_initial_base_features_E1',
                     'verified': False, 'strength': 'E1'}
            for family, keys in families.items()
        }
        ctxt = {'tools': proxies}
        if txid in snapshot_index:
            snap = snapshot_index[txid]
            if not isinstance(snap.get('tools'), dict):
                raise ValueError(f'{txid} snapshot.tools 必须是对象')
            ctxt = {'tools': snap['tools']}
        item: dict[str, Any] = {
            'transaction_id': txid, 'p': float(p_b),
            'p_b': float(p_b), 'total_score': int(float(score)),
            'is_calibrated': True, 'calibration_provenance': calibrated_provenance,
            'missing_key_fields': missing, 'cold_start': cold,
            'evidence_context': ctxt,
            'amount': float(b['amount']), 'currency': b.get('currency', ''),
            'timestamp': b.get('decision_time_utc') or b.get('event_time_utc'),
            'beneficiary_id': b.get('beneficiary_id_hash'),
            'device_id': b.get('device_id_hash'),
        }
        if p_plus is not None:
            item['p_bplus'] = float(p_plus)
        for flag in ('account_blocked', 'sanctions_match', 'confirmed_fraud_list_match'):
            value = _boolish(_find(b, flag))
            if value is not None:
                item[flag] = value
        lab = _find(l, 'is_fraud_synthetic', 'training_label', 'y_true', 'label', 'is_fraud', 'fraud_label', 'target')
        if lab is None:
            raise ValueError(f'{txid} 标签缺失，无法做正式评估')
        item['y_true'] = int(float(lab))
        baseline = _find(r, 'action', 'decision_state', 'final_decision', 'decision', 'rule_based_decision')
        if baseline is not None:
            item['rule_based_decision'] = str(baseline).upper()
        result.append(item)
    return result
