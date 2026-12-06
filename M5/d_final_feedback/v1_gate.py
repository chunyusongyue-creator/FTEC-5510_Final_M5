"""Deterministic suggestion-reliability gate for the optimised V1 (no LLM, no labels).

Applies only to V1 suggestions that already passed the frozen Python evidence gate. It never flips
NORMAL to FRAUD or vice versa: a suggestion is either kept or downgraded to UNCERTAIN.

Inputs (all recomputable offline from saved records):
  raw_label      supports_pass->NORMAL / supports_decline->FRAUD / else UNCERTAIN
  stats          v1_stats.summarize(tool_trace payloads, context)
  p              frozen D probability (never proves fraud on its own)
  has_evidence   at least one observed MCP payload was cited/available
"""
from __future__ import annotations

VERSION = 'vgate1'
HIGH_P = 0.50          # "screening signal points strongly to risk" (not proof)


def _concentration(observations) -> dict:
    from v1_stats import _events, _payments
    pays = _payments(_events(_events_import(observations)))
    if len(pays) < 3:
        return dict(share=0.0, top_payee_count=0, payments=len(pays))
    counts = {}
    for e in pays:
        pid = e.get('beneficiary_id_hash')
        if pid:
            counts[pid] = counts.get(pid, 0) + 1
    if not counts:
        return dict(share=0.0, top_payee_count=0, payments=len(pays))
    top = max(counts.values())
    return dict(share=round(top / len(pays), 3), top_payee_count=top, payments=len(pays))


def _events_import(observations):
    from v1_stats import _payloads
    return _payloads(observations)


def evaluate(raw_label: str, observations, context: dict, p: float | None) -> dict:
    """Return {decision: KEEP|DOWNGRADE, reason, flags, concentration, p_band}."""
    from v1_stats import summarize
    obs = observations or []
    stats = summarize(obs, context) if obs else None
    flags = (stats or {}).get('combined', {}).get('independent_flags', []) if stats else []
    conc = _concentration(obs)
    p_band = 'high' if isinstance(p, (int, float)) and p >= HIGH_P else 'low_or_mid'
    base = dict(version=VERSION, raw_label=raw_label, flags=flags, flag_count=len(flags),
                concentration=conc, p_band=p_band, has_evidence=bool(obs))

    if raw_label not in ('NORMAL', 'FRAUD'):
        return dict(base, decision='KEEP', reason='model_not_decisive')
    if not obs:
        return dict(base, decision='DOWNGRADE', reason='no_observed_evidence')

    strong = len(flags) >= 2 or conc.get('share', 0) >= 0.6 and conc.get('payments', 0) >= 3

    payments = conc.get('payments', 0)
    if raw_label == 'NORMAL':
        # familiarity alone must not exclude risk: two independent risks block a pass
        if len(flags) >= 2:
            return dict(base, decision='DOWNGRADE', reason='pass_conflicts_with_two_independent_risks')
        if len(flags) == 1 and p_band == 'high':
            return dict(base, decision='DOWNGRADE', reason='pass_conflicts_with_risk_and_high_p')
        return dict(base, decision='KEEP', reason='pass_supported_by_baseline')

    if raw_label == 'FRAUD':
        # never punish a decline for weak flags; only a baseline that cannot be established is
        # not enough to support a definite risk suggestion
        if len(flags) == 0 and not strong and payments < 3:
            return dict(base, decision='DOWNGRADE', reason='decline_without_establishable_baseline')
        return dict(base, decision='KEEP', reason='decline_supported_by_observed_pattern')
