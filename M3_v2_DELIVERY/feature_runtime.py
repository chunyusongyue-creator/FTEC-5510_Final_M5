import numpy as np
import pandas as pd
BASE_N=['amount', 'amount_vs_customer_median', 'amount_percentile_customer', 'history_txn_count', 'account_age_days', 'balance_ratio', 'txn_count_window', 'sum_amount_window', 'txn_count_p95', 'sum_amount_p95', 'inter_arrival_sec', 'same_payee_count_window', 'retry_count', 'limit_proximity', 'round_amount_flag', 'is_first_payee', 'device_age_days', 'device_change_flag', 'login_fail_count_1h', 'is_cross_border']
BASE_C=['customer_segment', 'sca_result', 'auth_method', 'channel']
CTX_N=['beneficiary_age_days', 'payee_prior_txn_count_30d', 'recent_payee_change', 'payee_network_risk', 'beneficiary_bank_risk', 'session_risk', 'geo_distance_km', 'auth_method_novel', 'ip_country_novel', 'inflow_sum_window', 'outflow_sum_window', 'projected_outflow_sum_window', 'in_out_ratio', 'source_counterparty_count', 'funds_latency_sec', 'new_payee_count', 'corridor_novelty', 'amount_vs_corridor', 'category_novelty', 'time_novelty', 'normal_amount_upper']
CTX_C=['payee_name_match_status', 'payee_category', 'stated_income_or_turnover_band', 'instruction_urgency', 'customer_contact_context', 'customer_warning_response', 'corridor']
FORBIDDEN=['account_id_hash', 'action_truth', 'authorized_by_customer', 'beneficiary_id_hash', 'benign_context', 'customer_id_hash', 'device_id_hash', 'episode_subtype', 'flow_chain_id', 'fraud_mechanism', 'generation_mode', 'gray_zone_truth', 'injected_signals', 'is_fraud_synthetic', 'label_confidence', 'mule_role', 'scam_type', 'scenario_id', 'scenario_truth', 'seed_id', 'split', 'status', 'support_event_ids', 'training_label', 'transaction_id']


def features(d,mode):
    n=list(BASE_N); c=list(BASE_C)
    if mode=='initial_context': n+=CTX_N; c+=CTX_C
    x=d[n+c].copy()
    for col in n: x[col]=pd.to_numeric(x[col],errors='coerce')
    if mode in ('engineered','initial_context'):
        def ratio(a,b): return d[a]/d[b].replace(0,np.nan)
        x['velocity_count_ratio']=ratio('txn_count_window','txn_count_p95')
        x['velocity_amount_ratio']=ratio('sum_amount_window','sum_amount_p95')
        x['new_payee_amount']=d.is_first_payee.astype(float)*d.amount_vs_customer_median
        x['new_device_payee']=d.device_change_flag.astype(float)*d.is_first_payee.astype(float)
        x['retry_amount']=d.retry_count*d.amount_vs_customer_median
        x['history_short']=(d.history_txn_count<20).astype(float)
        x['missing_numeric_count']=x[n].isna().sum(axis=1)
        for col in ['amount','amount_vs_customer_median','balance_ratio','inter_arrival_sec']:
            x['log1p_'+col]=np.log1p(pd.to_numeric(d[col],errors='coerce').clip(lower=0))
    if set(x.columns)&set(FORBIDDEN): raise ValueError('Forbidden model feature')
    return x.replace([np.inf,-np.inf],np.nan),c

class Encoder:
    def fit(self,x,cats):
        self.columns=list(x.columns); self.cats=cats
        self.maps={c:{v:i for i,v in enumerate(x[c].fillna('__MISSING__').astype(str).value_counts().head(15).index)} for c in cats}
        return self
    def transform(self,x):
        blocks=[x[[c for c in self.columns if c not in self.cats]].to_numpy(dtype=float)]
        for c in self.cats:
            m=self.maps[c]; ix=x[c].fillna('__MISSING__').astype(str).map(m).fillna(len(m)).astype(int).to_numpy()
            oh=np.zeros((len(x),len(m)+1)); oh[np.arange(len(x)),ix]=1; blocks.append(oh)
        return np.column_stack(blocks)
