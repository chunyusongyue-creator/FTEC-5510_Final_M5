"""Shared paths, IO helpers and frozen constants for the M5 gray-zone study.

Everything this package writes stays inside ``M5/grayzone_learning``. Importing
modules from M1/M3/MCP/M5-original is strictly read-only; bytecode writing is
disabled at import time so no ``__pycache__`` can appear outside M5.
"""
from __future__ import annotations

import json
import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')

# ---------------------------------------------------------------- frozen paths
GZ_ROOT = Path(__file__).resolve().parent
M5_ROOT = GZ_ROOT.parent                       # .../5510 final/M5
PROJECT_ROOT = M5_ROOT.parent                  # .../5510 final
DESKTOP = PROJECT_ROOT.parent
M1_ROOT = PROJECT_ROOT / 'M1' / '7_Member1_Final_Handoff'
M3_ROOT = PROJECT_ROOT / 'M3_v2_DELIVERY'
MCP_ROOT = PROJECT_ROOT / 'MCP'
DELIVERY_ENV = M5_ROOT / '.env'

DATA = GZ_ROOT / 'data'
RUNS = GZ_ROOT / 'runs'
RESULTS = GZ_ROOT / 'results'
DOCS = GZ_ROOT / 'docs'
CONFIGS = GZ_ROOT / 'configs'
LOGS = GZ_ROOT / 'logs'
PROMPTS = GZ_ROOT / 'prompts'
SKILLS = GZ_ROOT / 'skills'

# ------------------------------------------------------------------- constants
MODEL_VERSION = 'M3-V2-INITIAL-1'
T_LOW = 0.1700167392413466
T_HIGH = 1.0
RULE_THRESHOLD = 30
M1_DATASET_VERSION = 'member1-v1.2'
M1_POLICY_VERSION = 'teammate-v1.2-final'
SEED_DATASET1 = 20261203
SEED_DATASET2 = 20261204          # pre-registered before any Dataset-2 label was read
DATASETS = {
    'dataset1': {'seed': SEED_DATASET1, 'role': 'development'},
    'dataset2': {'seed': SEED_DATASET2, 'role': 'independent_test'},
}

# Agent input whitelist: decision-time observable facts only. No labels, no
# generator truth, no post-decision context, no identifiers used as signals.
OBSERVED_FIELDS = (
    'amount', 'currency', 'payment_rail', 'channel', 'customer_segment',
    'history_txn_count', 'account_age_days', 'available_balance', 'balance_ratio',
    'amount_vs_customer_median', 'amount_percentile_customer',
    'txn_count_window', 'sum_amount_window', 'txn_count_p95', 'sum_amount_p95',
    'inter_arrival_sec', 'same_payee_count_window', 'round_amount_flag',
    'retry_count', 'verified_network_retry', 'applicable_txn_limit',
    'limit_proximity', 'beneficiary_age_days', 'is_first_payee',
    'payee_prior_txn_count_30d', 'payee_name_match_status', 'recent_payee_change',
    'payee_network_risk', 'beneficiary_bank_risk', 'payee_category',
    'device_age_days', 'device_change_flag', 'ip_country', 'geo_distance_km',
    'login_fail_count_1h', 'auth_method', 'auth_method_novel', 'ip_country_novel',
    'sca_result', 'session_risk', 'corridor', 'is_cross_border', 'corridor_novelty',
    'amount_vs_corridor', 'stated_income_or_turnover_band', 'normal_amount_upper',
    'category_novelty', 'time_novelty', 'instruction_urgency',
)
FORBIDDEN_INPUT_KEYS = frozenset({
    'y_true', 'is_fraud_synthetic', 'training_label', 'scenario_truth',
    'fraud_mechanism', 'episode_subtype', 'injected_signals', 'generation_mode',
    'benign_context', 'mule_role', 'scam_type', 'flow_chain_id', 'seed_id',
    'label_confidence', 'action_truth', 'gray_zone_truth', 'split',
    'customer_warning_response', 'customer_contact_context', 'p_bplus',
})


# ------------------------------------------------------------------------ io
def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path: str | Path, value: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                            allow_nan=False, default=str), encoding='utf-8')
    return p


def write_jsonl(path: str | Path, rows) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + '\n')
    return p


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with Path(path).open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def load_config() -> dict:
    return read_json(CONFIGS / 'gz_config.json')


def dataset_dir(dataset_id: str) -> Path:
    return DATA / dataset_id


def m1_dir(dataset_id: str) -> Path:
    return dataset_dir(dataset_id) / 'm1'


def ensure_dirs(*paths: Path) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def load_env_file(path: str | Path = DELIVERY_ENV) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file. Never logs or returns secrets to disk."""
    out: dict[str, str] = {}
    p = Path(path)
    if not p.is_file():
        return out
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        out[k.strip()] = v.strip()
    return out


def llm_settings() -> dict[str, Any]:
    """Resolve real LLM settings from environment first, then the project .env."""
    env = load_env_file()
    merged = dict(env)
    for key in ('M5_LLM_API_KEY', 'M5_LLM_BASE_URL', 'M5_LLM_MODEL',
                'DEEPSEEK_API_KEY', 'DEEPSEEK_BASE_URL', 'DEEPSEEK_MODEL', 'DEEPSEEK_API_KEY_OFFICIAL'):
        if os.environ.get(key):
            merged[key] = os.environ[key]
    key = (merged.get('M5_LLM_API_KEY') or merged.get('DEEPSEEK_API_KEY') or '').strip()
    base = (merged.get('M5_LLM_BASE_URL') or merged.get('DEEPSEEK_BASE_URL') or '').strip()
    model = (merged.get('M5_LLM_MODEL') or merged.get('DEEPSEEK_MODEL') or '').strip()
    if base == 'https://api.codeduo.ai':
        # The proxy key in the legacy .env cannot serve ``deepseek-flash``; the
        # verified working official endpoint/model pair is used instead.
        base = 'https://api.deepseek.com'
        key = (merged.get('DEEPSEEK_API_KEY_OFFICIAL') or env.get('DEEPSEEK_API_KEY_OFFICIAL')
               or _official_key(env))
    return {'api_key': key, 'base_url': base, 'model': model or 'deepseek-flash'}


def _official_key(env: dict[str, str]) -> str:
    """The official-endpoint key is the first (commented) DEEPSEEK_API_KEY line."""
    p = Path(DELIVERY_ENV)
    if not p.is_file():
        return ''
    for line in p.read_text(encoding='utf-8').splitlines():
        s = line.strip().lstrip('#').strip()
        if s.startswith('DEEPSEEK_API_KEY='):
            return s.split('=', 1)[1].strip()
    return ''


def mask_key(key: str) -> str:
    return '' if not key else f'***{key[-4:]} (len={len(key)})'
