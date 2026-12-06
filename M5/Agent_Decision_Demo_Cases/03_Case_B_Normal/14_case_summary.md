# Case B — NORMAL (historical selection)

- Transaction: `v1p2-s20261212-e00068021` (D2)
- Amount: 2924.65 HKD
- ML probability: 0.729749; financial score: 30
- Frozen route: REVIEW_AGENT
- Historical Agent verdict (offline only): NORMAL
- New model verdict: supports_pass; final: inconclusive; reference: NORMAL
- Cited evidence: amount_deviation.current_vs_prior_median, amount_deviation.prior_payment_median, amount_deviation.account_reference_at_opening, device_history.device_on_file_as_of_decision, device_history.device_record, velocity.previous_1h_payment_count, velocity.previous_24h_payment_count, velocity.previous_24h_payment_sum, beneficiary_history.beneficiary_on_file_as_of_decision, beneficiary_history.beneficiary_record, beneficiary_history.prior_payee_events, recent_transactions.recent_events
- Python validation: missing IDs=[]; downgraded=True
- LLM requests: 2; total tokens: 13925; latency: 6943.401 ms

## Post-hoc

POST-HOC EVIDENCE EXPLANATION (not original reasoning). The Agent returned supports_pass; Python validation produced inconclusive (NORMAL). Cited evidence IDs: amount_deviation.current_vs_prior_median, amount_deviation.prior_payment_median, amount_deviation.account_reference_at_opening, device_history.device_on_file_as_of_decision, device_history.device_record, velocity.previous_1h_payment_count, velocity.previous_24h_payment_count, velocity.previous_24h_payment_sum, beneficiary_history.beneficiary_on_file_as_of_decision, beneficiary_history.beneficiary_record, beneficiary_history.prior_payee_events, recent_transactions.recent_events. Actual cited fields: amount_deviation.current_vs_prior_median=0.9106; amount_deviation.prior_payment_median=3211.68; amount_deviation.account_reference_at_opening={'created_at_utc': '2025-12-17T00:00:00.000+00:00', 'typical_amount': 3011.73, 'normal_amount_upper': 200000.0, 'applicable_txn_limit': 1000000.0, 'customer_segment': 'SME'}; device_history.device_on_file_as_of_decision=True; device_history.device_record={'device_id_hash': 'test-v1p2-s20261212-a00814-device-usual', 'first_seen_utc': '2026-01-18T03:27:00.000+00:00'}; velocity.previous_1h_payment_count=0. This explanation is derived from saved tool evidence and structured output; it is not a hidden chain-of-thought.

## Offline GT

Ground truth and scenario are in `13_offline_evaluation.json` only; they were not in the LLM input.
