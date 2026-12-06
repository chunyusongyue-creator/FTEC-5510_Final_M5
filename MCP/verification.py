"""Shared schema/qualification helpers for simulated independent bank verification.

This module is deliberately label-blind. It defines the verification evidence tables,
the deterministic integrity reference and the *qualification* rules. A record being
present in SQLite, or being returned by MCP, is NOT enough to make it E2/E3.

All records are synthetic research data. They are not real bank production evidence.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Mapping

GENERATOR_VERSION = 'SIM-VERIFY-V1'
DEFAULT_SEED = 20261111
GENERATED_AT_UTC = '2026-11-11T00:00:00+00:00'
PROVENANCE = 'SYNTHETIC_SIMULATED_BANK_VERIFICATION_V1'

VERIFICATION_TOOLS = (
    'get_device_auth_evidence',
    'get_beneficiary_verification',
    'get_customer_confirmation',
)
VERIFICATION_TABLES = {
    'get_device_auth_evidence': 'device_auth_events',
    'get_beneficiary_verification': 'beneficiary_verifications',
    'get_customer_confirmation': 'customer_confirmations',
}
TABLE_TO_TOOL = {v: k for k, v in VERIFICATION_TABLES.items()}

SOURCE_SYSTEMS = {
    'get_device_auth_evidence': 'SIM_DEVICE_AUTH_SERVICE',
    'get_beneficiary_verification': 'SIM_BENEFICIARY_VERIFY_SERVICE',
    'get_customer_confirmation': 'SIM_CUSTOMER_CONFIRM_SERVICE',
}
EVIDENCE_TYPES = {
    'get_device_auth_evidence': 'device_authentication',
    'get_beneficiary_verification': 'beneficiary_verification',
    'get_customer_confirmation': 'customer_confirmation',
}
ALLOWED_STATUS = {
    'get_device_auth_evidence': {'success'},
    'get_beneficiary_verification': {'verified'},
    'get_customer_confirmation': {'confirmed'},
}
ALLOWED_METHODS = {
    'get_device_auth_evidence': {
        'device_binding_plus_biometric', 'device_binding_plus_app_otp',
        'device_binding_only',
    },
    'get_beneficiary_verification': {
        'bank_account_name_lookup', 'branch_verified', 'callback_verified',
    },
    'get_customer_confirmation': {
        'in_app_biometric_confirmation', 'in_app_otp_confirmation',
        'branch_staff_confirmation',
    },
}
# Declared levels are candidates only; M4 approval is a separate policy decision.
DECLARED_LEVEL = {
    ('get_device_auth_evidence', 'device_binding_plus_biometric'): 'E2',
    ('get_device_auth_evidence', 'device_binding_plus_app_otp'): 'E2',
    ('get_device_auth_evidence', 'device_binding_only'): 'E1',
    ('get_beneficiary_verification', 'bank_account_name_lookup'): 'E2',
    ('get_beneficiary_verification', 'callback_verified'): 'E2',
    ('get_beneficiary_verification', 'branch_verified'): 'E3',
    ('get_customer_confirmation', 'in_app_biometric_confirmation'): 'E2',
    ('get_customer_confirmation', 'in_app_otp_confirmation'): 'E2',
    ('get_customer_confirmation', 'branch_staff_confirmation'): 'E3',
}

TABLE_COLUMNS = {
    'device_auth_events': (
        'evidence_id', 'transaction_id', 'account_id_hash', 'split',
        'device_id_hash', 'auth_status', 'verification_status',
        'verification_method', 'auth_method', 'observed_at', 'available_at',
        'valid_until', 'source_system', 'source_event_id', 'evidence_type',
        'evidence_level', 'provenance', 'integrity_reference', 'is_synthetic',
    ),
    'beneficiary_verifications': (
        'evidence_id', 'transaction_id', 'account_id_hash', 'split',
        'beneficiary_id_hash', 'verification_status', 'account_holder_match',
        'verification_method', 'observed_at', 'available_at', 'valid_until',
        'source_system', 'source_event_id', 'evidence_type', 'evidence_level',
        'provenance', 'integrity_reference', 'is_synthetic',
    ),
    'customer_confirmations': (
        'evidence_id', 'transaction_id', 'account_id_hash', 'split',
        'confirmation_status', 'verification_status', 'confirmation_channel',
        'verification_method', 'is_transaction_specific', 'observed_at',
        'available_at', 'valid_until', 'source_system', 'source_event_id',
        'evidence_type', 'evidence_level', 'provenance', 'integrity_reference',
        'is_synthetic',
    ),
}


def table_schema() -> str:
    return '''
CREATE TABLE IF NOT EXISTS device_auth_events (
 evidence_id TEXT PRIMARY KEY, transaction_id TEXT NOT NULL,
 account_id_hash TEXT NOT NULL, split TEXT NOT NULL, device_id_hash TEXT,
 auth_status TEXT NOT NULL, verification_status TEXT NOT NULL,
 verification_method TEXT NOT NULL, auth_method TEXT, observed_at TEXT NOT NULL,
 available_at TEXT NOT NULL, valid_until TEXT, source_system TEXT NOT NULL,
 source_event_id TEXT NOT NULL, evidence_type TEXT NOT NULL, evidence_level TEXT NOT NULL,
 provenance TEXT NOT NULL, integrity_reference TEXT NOT NULL, is_synthetic INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS beneficiary_verifications (
 evidence_id TEXT PRIMARY KEY, transaction_id TEXT NOT NULL,
 account_id_hash TEXT NOT NULL, split TEXT NOT NULL, beneficiary_id_hash TEXT,
 verification_status TEXT NOT NULL, account_holder_match TEXT,
 verification_method TEXT NOT NULL, observed_at TEXT NOT NULL,
 available_at TEXT NOT NULL, valid_until TEXT, source_system TEXT NOT NULL,
 source_event_id TEXT NOT NULL, evidence_type TEXT NOT NULL, evidence_level TEXT NOT NULL,
 provenance TEXT NOT NULL, integrity_reference TEXT NOT NULL, is_synthetic INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS customer_confirmations (
 evidence_id TEXT PRIMARY KEY, transaction_id TEXT NOT NULL,
 account_id_hash TEXT NOT NULL, split TEXT NOT NULL, confirmation_status TEXT NOT NULL,
 verification_status TEXT NOT NULL, confirmation_channel TEXT,
 verification_method TEXT NOT NULL, is_transaction_specific INTEGER NOT NULL,
 observed_at TEXT NOT NULL,
 available_at TEXT NOT NULL, valid_until TEXT, source_system TEXT NOT NULL,
 source_event_id TEXT NOT NULL, evidence_type TEXT NOT NULL, evidence_level TEXT NOT NULL,
 provenance TEXT NOT NULL, integrity_reference TEXT NOT NULL, is_synthetic INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS device_auth_tx ON device_auth_events (split, transaction_id, account_id_hash, available_at);
CREATE INDEX IF NOT EXISTS beneficiary_verify_tx ON beneficiary_verifications (split, transaction_id, account_id_hash, available_at);
CREATE INDEX IF NOT EXISTS customer_confirm_tx ON customer_confirmations (split, transaction_id, account_id_hash, available_at);
'''


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def canonical_payload(table: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """Stable fields covered by the integrity reference (exclude the reference itself)."""
    return {k: _jsonable(row.get(k)) for k in TABLE_COLUMNS[table]
            if k not in ('integrity_reference',)}


def integrity_reference(table: str, row: Mapping[str, Any]) -> str:
    payload = canonical_payload(table, row)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return 'sha256:' + hashlib.sha256(text.encode('utf-8')).hexdigest()


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip() or value == 'unknown':
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def qualify(table: str, row: Mapping[str, Any], as_of: str, *,
            expected_account: str | None = None,
            expected_transaction: str | None = None) -> dict[str, Any]:
    """Return an auditable qualification result. Fails closed on every missing check."""
    tool = TABLE_TO_TOOL.get(table, '')
    reasons: list[str] = []
    as_of_dt = _parse_ts(as_of)
    observed_dt = _parse_ts(row.get('observed_at'))
    available_dt = _parse_ts(row.get('available_at'))
    valid_dt = _parse_ts(row.get('valid_until')) if row.get('valid_until') else None
    if str(row.get('is_synthetic')) not in ('1', 'True', 'true'):
        reasons.append('not_marked_synthetic')
    if row.get('source_system') != SOURCE_SYSTEMS.get(tool):
        reasons.append('unapproved_source_system')
    if not row.get('source_event_id'):
        reasons.append('missing_source_event_id')
    if not row.get('evidence_type') or row.get('evidence_type') != EVIDENCE_TYPES.get(tool):
        reasons.append('unexpected_evidence_type')
    if as_of_dt is None or observed_dt is None or available_dt is None:
        reasons.append('invalid_or_missing_time')
    else:
        if available_dt > as_of_dt:
            reasons.append('not_available_at_decision')
        if observed_dt > as_of_dt:
            reasons.append('future_observation')
    if valid_dt is not None and as_of_dt is not None and valid_dt <= as_of_dt:
        reasons.append('expired')
    if expected_account and row.get('account_id_hash') != expected_account:
        reasons.append('account_mismatch')
    if expected_transaction and row.get('transaction_id') != expected_transaction:
        reasons.append('transaction_mismatch')
    expected_ref = integrity_reference(table, row)
    if row.get('integrity_reference') != expected_ref:
        reasons.append('integrity_reference_mismatch')
    if table == 'customer_confirmations' and int(row.get('is_transaction_specific') or 0) != 1:
        reasons.append('not_transaction_specific')
    status = str(row.get('verification_status') or '')
    if status not in ALLOWED_STATUS.get(tool, set()):
        reasons.append('verification_status:' + (status or 'missing'))
    if row.get('verification_method') not in ALLOWED_METHODS.get(tool, set()):
        reasons.append('unapproved_verification_method')
    if table == 'device_auth_events' and str(row.get('auth_status')) != 'success':
        reasons.append('auth_not_success')
    if table == 'beneficiary_verifications' and str(row.get('account_holder_match')) != 'match':
        reasons.append('account_holder_not_match')
    declared = str(row.get('evidence_level') or 'E1')
    if declared not in ('E2', 'E3'):
        reasons.append('declared_level_not_e2e3')
    eligible = not reasons
    return {
        'eligible': eligible,
        'reason': reasons[0] if reasons else 'eligible',
        'declared_level': declared,
        'effective_level': declared if eligible else 'E1',
        'checks': {
            'source_system_ok': row.get('source_system') in SOURCE_SYSTEMS.values(),
            'available_before_decision': bool(available_dt and as_of_dt and available_dt <= as_of_dt),
            'not_expired': not (valid_dt is not None and as_of_dt is not None and valid_dt <= as_of_dt),
            'integrity_ok': row.get('integrity_reference') == expected_ref,
            'transaction_specific': (int(row.get('is_transaction_specific') or 0) == 1
                                     if table == 'customer_confirmations' else True),
        },
        'is_synthetic': True,
        'm4_approved': False,  # no M4 approval exists for this source in the default path
    }
