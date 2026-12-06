"""Read-only investigation tool prototypes for Member 5. Never load labels."""
from datetime import datetime, timedelta


class InvestigationTools:
    def __init__(self, events, initial_features, enriched_features):
        self.events = events
        self.initial = {r['transaction_id']: r for r in initial_features}
        self.enriched = {r['transaction_id']: r for r in enriched_features}

    def recent_transactions(self, account_id, as_of_utc, minutes=60):
        as_of = datetime.fromisoformat(as_of_utc)
        since = (as_of - timedelta(minutes=minutes)).isoformat(timespec='milliseconds')
        # Explicit response projection: future settlement statuses are not exposed.
        return [{k: e[k] for k in ['transaction_id', 'event_time_utc', 'event_kind', 'amount', 'beneficiary_id_hash']}
                for e in self.events if e['account_id_hash'] == account_id and since <= e['event_time_utc'] < as_of_utc and e['available_at_utc'] <= as_of_utc]

    def beneficiary_history(self, transaction_id):
        row = self.initial[transaction_id]
        keys = ['beneficiary_age_days', 'is_first_payee', 'payee_prior_txn_count_30d', 'payee_name_match_status', 'recent_payee_change', 'payee_network_risk']
        return {k: row[k] for k in keys}

    def device_history(self, transaction_id):
        row = self.initial[transaction_id]
        return {k: row[k] for k in ['device_age_days', 'device_change_flag', 'login_fail_count_1h', 'auth_method_novel', 'ip_country_novel', 'session_risk']}

    def flow_context(self, transaction_id):
        row = self.initial[transaction_id]
        return {k: row[k] for k in ['inflow_sum_window', 'outflow_sum_window', 'projected_outflow_sum_window', 'in_out_ratio', 'source_counterparty_count', 'funds_latency_sec', 'new_payee_count']}

    def customer_interaction(self, transaction_id, as_of_utc):
        # Conservative all-or-none release at the latest required evidence timestamp.
        row = self.enriched[transaction_id]
        if as_of_utc < row['evidence_time_utc']:
            return {'status': 'not_yet_available', 'available_at_utc': row['evidence_time_utc']}
        return {k: row[k] for k in ['instruction_urgency', 'customer_contact_context', 'customer_warning_response', 'evidence_time_utc']}
