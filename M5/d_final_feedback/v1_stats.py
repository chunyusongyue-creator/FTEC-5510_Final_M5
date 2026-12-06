"""Deterministic customer-behaviour statistics for V1 only.

Everything is computed from MCP observations already returned for THIS transaction
(`transactions strictly before the decision time`), so there is no extra query, no future
information and no label use. Metrics that the data cannot support are marked `unavailable`.
"""
from __future__ import annotations

import statistics
from datetime import datetime

MAX_EVENTS = 200


def _parse(ts):
    try:
        return datetime.fromisoformat(str(ts).replace('Z', '+00:00'))
    except (TypeError, ValueError):
        return None


def _payloads(observations):
    out = {}
    for ob in observations or []:
        tool = ob.get('tool') or (ob.get('data') or {}).get('tool')
        data = ob.get('data') if isinstance(ob.get('data'), dict) else ob.get('payload')
        if isinstance(data, dict) and 'data' in data and isinstance(data['data'], dict):
            data = data['data']
        if tool and isinstance(data, dict):
            out[tool] = data
    return out


def _events(bundle):
    """Payment events from tool samples, deduplicated by transaction_id, time-ordered."""
    seen, evs = set(), []
    for tool in ('recent_transactions', 'device_history', 'beneficiary_history'):
        d = bundle.get(tool) or {}
        for key in ('recent_events', 'prior_device_events', 'prior_payee_events'):
            for e in d.get(key) or []:
                tid = e.get('transaction_id')
                if tid and tid in seen:
                    continue
                if tid:
                    seen.add(tid)
                evs.append(e)
    evs.sort(key=lambda e: str(e.get('event_time_utc') or ''))
    return evs[-MAX_EVENTS:]


def _payments(evs):
    return [e for e in evs if (e.get('event_kind') or 'payment') == 'payment'
            and (e.get('amount') or 0) > 0]


def summarize(observations, context) -> dict:
    """Return a compact, evidence-linked summary. Unsupported metrics are 'unavailable'."""
    b = _payloads(observations)
    evs = _events(b)
    pays = _payments(evs)
    ctx = context or {}
    amt = (b.get('amount_deviation') or {}).get('current_amount') or ctx.get('amount')
    out = {}

    amounts = [float(e['amount']) for e in pays]
    if amt and len(amounts) >= 3:
        mean = statistics.fmean(amounts)
        med = statistics.median(amounts)
        out['amount_vs_history'] = {
            'n': len(amounts), 'mean_ratio': round(float(amt) / mean, 2) if mean else 'unavailable',
            'median_ratio': round(float(amt) / med, 2) if med else 'unavailable',
            'percentile': round(100.0 * sum(1 for a in amounts if a <= float(amt)) / len(amounts), 1),
            'history_max': round(max(amounts), 2)}
    else:
        out['amount_vs_history'] = 'unavailable'

    vel = b.get('velocity') or {}
    if vel.get('previous_24h_payment_count') is not None:
        daily = [float(e['amount']) for e in pays
                 if e.get('event_time_utc') and _parse(e['event_time_utc'])]
        out['velocity'] = {
            'count_1h': vel.get('previous_1h_payment_count', 'unavailable'),
            'count_24h': vel.get('previous_24h_payment_count', 'unavailable'),
            'sum_24h': vel.get('previous_24h_payment_sum', 'unavailable'),
            'sample_events': len(daily)}
    else:
        out['velocity'] = 'unavailable'

    dev = b.get('device_history') or {}
    if dev:
        first = (dev.get('device_record') or {}).get('first_seen_utc')
        out['device'] = {
            'on_file': dev.get('device_on_file_as_of_decision', 'unavailable'),
            'first_seen_utc': first or 'unavailable',
            'prior_event_count': dev.get('prior_device_event_count_sample', 'unavailable'),
            'used_by_other_payees': len({e.get('beneficiary_id_hash') for e in pays
                                         if e.get('beneficiary_id_hash')}) or 'unavailable'}
    else:
        out['device'] = 'unavailable'

    ben = b.get('beneficiary_history') or {}
    if ben:
        out['payee'] = {
            'on_file': ben.get('beneficiary_on_file_as_of_decision', 'unavailable'),
            'created_at_utc': (ben.get('beneficiary_record') or {}).get('created_at_utc', 'unavailable'),
            'prior_event_count': ben.get('prior_payee_event_count_sample', 'unavailable')}
    else:
        out['payee'] = 'unavailable'

    ts = ctx.get('timestamp')
    hours = [_parse(e['event_time_utc']).hour for e in pays
             if e.get('event_time_utc') and _parse(e['event_time_utc'])]
    if ts and _parse(ts) and len(hours) >= 3:
        h = _parse(ts).hour
        typical = statistics.median(hours)
        out['timing'] = {'hour': h, 'median_history_hour': typical,
                         'deviation_hours': abs(h - typical)}
    else:
        out['timing'] = 'unavailable'

    # combination of independent dimensions (each counted once, distinct data sources)
    flags = []
    if isinstance(out.get('amount_vs_history'), dict):
        av = out['amount_vs_history']
        if isinstance(av.get('median_ratio'), (int, float)) and av['median_ratio'] >= 3:
            flags.append('amount_ge_3x_median')
        if av.get('percentile', 0) >= 95:
            flags.append('amount_top5pct')
    if isinstance(out.get('payee'), dict) and out['payee'].get('prior_event_count') == 0:
        flags.append('payee_never_paid')
    if isinstance(out.get('device'), dict) and out['device'].get('on_file') is False:
        flags.append('device_not_on_file')
    if isinstance(out.get('velocity'), dict) and isinstance(out['velocity'].get('count_1h'), (int, float)) \
            and out['velocity']['count_1h'] >= 3:
        flags.append('velocity_ge_3_in_1h')
    out['combined'] = {'independent_flags': flags, 'count': len(flags)}
    return out
