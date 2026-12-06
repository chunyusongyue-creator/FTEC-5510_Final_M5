"""Independent simulated verification evidence: query, qualification and fail-closed tests."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'MCP'))
from store import HistoryStore, StoreError, TOOLS, VERIFICATION_TOOLS
from verification import SOURCE_SYSTEMS, VERIFICATION_TABLES, qualify
from m5_mcp_client import make_handlers
from m5_tools import ALL_TOOLS, DEFAULT_TOOLS, ToolObservation, ToolRegistry
from m5_agent import InvestigationAgent
from m5_pipeline import DecisionPipeline
from router import RouterConfig, State

DB = ROOT / 'MCP/data/bank_history.sqlite3'
TX = 'v1p2-s20261107-e00060395'


class TestVerificationEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = HistoryStore(DB, 'validation')

    @classmethod
    def tearDownClass(cls):
        cls.store.close()

    def _find_validation_tx(self, table: str, where: str = '1=1') -> str:
        con = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True)
        try:
            row = con.execute(
                f'SELECT transaction_id FROM {table} WHERE split=? AND {where} '
                'ORDER BY transaction_id LIMIT 1', ('validation',)).fetchone()
        finally:
            con.close()
        if row is None:
            self.skipTest(f'no fixture row in {table}')
        return row[0]

    def test_generator_metadata_is_label_blind(self):
        con = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True)
        try:
            meta = json.loads(con.execute(
                "SELECT value FROM metadata WHERE key='verification_evidence'").fetchone()[0])
            for table in VERIFICATION_TABLES.values():
                self.assertEqual(con.execute(
                    f'SELECT COUNT(*) FROM {table} WHERE is_synthetic<>1').fetchone()[0], 0)
        finally:
            con.close()
        self.assertTrue(meta['is_synthetic'])
        self.assertTrue(meta['not_real_bank_evidence'])
        self.assertEqual(meta['m4_approval_status'], 'NOT_APPROVED_FOR_PRODUCTION_PASS')
        for forbidden in ('y_true', 'is_fraud_synthetic', 'training_label',
                          'truth_for_evaluation', 'generator_truth', 'p_b', 'p_bplus',
                          'total_score'):
            self.assertIn(forbidden, meta['excluded_fields'])
            self.assertNotIn(forbidden, meta['input_fields'])
        self.assertIn('events', meta['input_tables'])
        self.assertEqual(meta['version'], 'SIM-VERIFY-V1')

    def test_required_fields_and_provenance(self):
        for name in VERIFICATION_TOOLS:
            obj = self.store.call(name, TX)
            self.assertTrue(obj['simulated'])
            self.assertFalse(obj['verified'])
            self.assertEqual(obj['strength'], 'E1')
            self.assertEqual(obj['exclusions'], [])
            records = obj['verification_records']
            self.assertTrue(records, name)
            as_of = obj['data']['as_of_utc']
            for rec in records:
                for key in ('evidence_id', 'transaction_id', 'account_id_hash',
                            'source_system', 'source_event_id', 'observed_at',
                            'available_at', 'evidence_type', 'verification_status',
                            'verification_method', 'evidence_level', 'provenance',
                            'integrity_reference', 'is_synthetic'):
                    self.assertIn(key, rec)
                self.assertEqual(rec['is_synthetic'], 1)
                self.assertLessEqual(rec['available_at'], as_of)
                self.assertEqual(rec['transaction_id'], TX)
                self.assertEqual(rec['source_system'], SOURCE_SYSTEMS[name])
                self.assertIn('qualification', rec)
                self.assertNotIn('y_true', json.dumps(rec))
                self.assertNotIn('is_fraud_synthetic', json.dumps(rec))

    def test_split_and_account_scope(self):
        with self.assertRaises(StoreError):
            self.store.call('velocity', 'v1p2-s20261107-e00071824')  # Test split
        with self.assertRaises(StoreError):
            self.store.call('get_device_auth_evidence', 'not-a-transaction')
        for name in VERIFICATION_TOOLS:
            obj = self.store.call(name, TX)
            target = self.store._target(TX)
            for rec in obj['verification_records']:
                self.assertEqual(rec['split'], 'validation')
                self.assertEqual(rec['account_id_hash'], target['account_id_hash'])

    def test_future_record_is_not_queryable(self):
        con = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True)
        try:
            row = con.execute('''SELECT d.transaction_id, d.evidence_id
                                 FROM device_auth_events d
                                 JOIN events e ON e.transaction_id=d.transaction_id
                                 WHERE d.split='validation' AND d.available_at>e.decision_time_utc
                                 LIMIT 1''').fetchone()
        finally:
            con.close()
        if row is None:
            self.skipTest('no future fixture')
        txid, future_evidence_id = row
        obj = self.store.call('get_device_auth_evidence', txid)
        self.assertNotIn(future_evidence_id,
                         {r['evidence_id'] for r in obj['verification_records']})
        for rec in obj['verification_records']:
            self.assertLessEqual(rec['available_at'], obj['data']['as_of_utc'])

    def test_expired_or_mismatched_record_is_ineligible(self):
        con = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True)
        try:
            row = con.execute('''SELECT b.transaction_id, b.evidence_id
                                 FROM beneficiary_verifications b
                                 JOIN events e ON e.transaction_id=b.transaction_id
                                 WHERE b.split='validation' AND b.valid_until<=e.decision_time_utc
                                 LIMIT 1''').fetchone()
        finally:
            con.close()
        if row is None:
            self.skipTest('no expired fixture')
        txid, target_id = row
        obj = self.store.call('get_beneficiary_verification', txid)
        rec = next(r for r in obj['verification_records'] if r['evidence_id'] == target_id)
        self.assertFalse(rec['qualification']['eligible'])
        self.assertEqual(rec['qualification']['reason'], 'expired')
        # Even a declared E2 row is only E1 in the default observe path.
        obs = ToolRegistry(make_handlers(DB, 'validation', include_verification=True,
                                         verification_policy='observe'),
                           allowed_tools=ALL_TOOLS, policy='observe').run(
            'get_beneficiary_verification', {'transaction_id': txid})
        self.assertTrue(all(e['strength'] == 'E1' and not e['verified'] for e in obs.evidence))
        self.assertEqual(obs.exclusions, [])

    def test_missing_source_or_bad_integrity_cannot_qualify(self):
        rec = self.store.call('get_device_auth_evidence', TX)['verification_records'][0]
        as_of = rec['available_at']
        copied = dict(rec)
        copied['source_system'] = ''
        self.assertFalse(qualify('device_auth_events', copied, as_of)['eligible'])
        copied = dict(rec)
        copied['integrity_reference'] = 'sha256:not-the-record'
        q = qualify('device_auth_events', copied, as_of)
        self.assertFalse(q['eligible'])
        self.assertEqual(q['reason'], 'integrity_reference_mismatch')

    def test_account_login_is_not_transaction_confirmation(self):
        con = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True)
        try:
            row = con.execute('''SELECT transaction_id, evidence_id FROM customer_confirmations
                                 WHERE split='validation' AND is_transaction_specific=0
                                 LIMIT 1''').fetchone()
        finally:
            con.close()
        if row is None:
            self.skipTest('no account-login fixture')
        txid, target_id = row
        obj = self.store.call('get_customer_confirmation', txid)
        rec = next(r for r in obj['verification_records'] if r['evidence_id'] == target_id)
        self.assertFalse(rec['qualification']['eligible'])
        self.assertEqual(rec['qualification']['reason'], 'not_transaction_specific')

    def test_c1_is_e1_only_and_c2_observe_never_promotes(self):
        c1 = ToolRegistry(make_handlers(DB, 'validation', include_verification=False,
                                        verification_policy='off'))
        self.assertEqual(c1.names, DEFAULT_TOOLS)
        c2 = ToolRegistry(make_handlers(DB, 'validation', include_verification=True,
                                        verification_policy='observe'),
                          allowed_tools=ALL_TOOLS, policy='observe')
        self.assertEqual(c2.names, ALL_TOOLS)
        for name in VERIFICATION_TOOLS:
            obs = c2.run(name, {'transaction_id': TX})
            self.assertTrue(obs.verification_records)
            self.assertTrue(all(e['strength'] == 'E1' and not e['verified']
                                for e in obs.evidence))
            self.assertEqual(obs.exclusions, [])
            self.assertFalse(obs.simulated_m4_approval)

    def test_simulated_policy_is_explicit_and_customer_not_exclusion(self):
        # Find a transaction with at least one eligible device or beneficiary record.
        con = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True)
        try:
            txids = [r[0] for r in con.execute(
                "SELECT transaction_id FROM device_auth_events WHERE split='validation' "
                "ORDER BY transaction_id LIMIT 300")]
        finally:
            con.close()
        sim = ToolRegistry(make_handlers(DB, 'validation', include_verification=True,
                                         verification_policy='simulated_m4_approved'),
                           allowed_tools=ALL_TOOLS, policy='simulated_m4_approved')
        found = None
        for txid in txids:
            obs = sim.run('get_device_auth_evidence', {'transaction_id': txid})
            if any(e['verified'] for e in obs.evidence):
                found = obs
                break
        self.assertIsNotNone(found, 'expected at least one eligible device-auth fixture')
        self.assertTrue(found.simulated_m4_approval)
        self.assertTrue(found.exclusions)
        self.assertTrue(all(e['strength'] in ('E2', 'E3') for e in found.evidence
                            if e['verified']))
        # Customer confirmation alone must not create exclusion evidence.
        cust = sim.run('get_customer_confirmation', {'transaction_id': txid})
        self.assertEqual(cust.exclusions, [])

    def test_simulated_policy_can_pass_only_in_explicit_mode(self):
        con = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True)
        try:
            candidates = [r[0] for r in con.execute(
                "SELECT DISTINCT transaction_id FROM device_auth_events "
                "WHERE split='validation' ORDER BY transaction_id LIMIT 300")]
        finally:
            con.close()
        txid = None
        for candidate in candidates:
            recs = self.store.call('get_device_auth_evidence', candidate)['verification_records']
            if any(r['qualification']['eligible'] for r in recs):
                txid = candidate
                break
        self.assertIsNotNone(txid, 'expected an eligible device-auth fixture')
        con = sqlite3.connect(f'file:{DB.as_posix()}?mode=ro', uri=True)
        try:
            decision = con.execute('SELECT decision_time_utc FROM events WHERE transaction_id=?',
                                   (txid,)).fetchone()[0]
        finally:
            con.close()

        class Planner:
            def decide(self, state, timeout_s):
                if not state.get('observations'):
                    return {'action': 'call_tool', 'tool': 'get_device_auth_evidence'}
                obs = state['observations'][0]
                ids = [e['id'] for e in obs.get('evidence', [])]
                ex = [e['id'] for e in obs.get('exclusions', [])]
                return {'action': 'finish', 'verdict': 'supports_pass',
                        'evidence_ids': ids[:1], 'exclusion_ids': ex[:1]}

        row = {'transaction_id': txid, 'p': .2, 'p_b': .2, 'total_score': 0,
               'missing_key_fields': False, 'cold_start': False, 'is_calibrated': True,
               'amount': 100, 'currency': 'HKD', 'timestamp': decision}
        observe_agent = InvestigationAgent(
            Planner(),
            ToolRegistry(make_handlers(DB, 'validation', include_verification=True,
                                       verification_policy='observe'),
                         allowed_tools=ALL_TOOLS, policy='observe'))
        observe = observe_agent.investigate(row)
        self.assertEqual(observe['model_verdict'], 'supports_pass')
        self.assertEqual(observe['verdict'], 'inconclusive')
        self.assertEqual(observe['strength'], 'E1')
        self.assertFalse(observe['simulated_m4_approval'])

        sim_agent = InvestigationAgent(
            Planner(),
            ToolRegistry(make_handlers(DB, 'validation', include_verification=True,
                                       verification_policy='simulated_m4_approved'),
                         allowed_tools=ALL_TOOLS, policy='simulated_m4_approved'))
        sim = sim_agent.investigate(row)
        self.assertEqual(sim['model_verdict'], 'supports_pass')
        self.assertEqual(sim['verdict'], 'supports_pass')
        self.assertIn(sim['strength'], ('E2', 'E3'))
        self.assertTrue(sim['simulated_m4_approval'])
        self.assertTrue(sim['exclusion_evidence'])

    def test_cross_tool_conflict_forces_conservative_verdict(self):
        def positive(context):
            ev = {'id': 'dev.pos', 'family': 'get_device_auth_evidence',
                  'field': 'device_authentication', 'value': {'status': 'success'},
                  'source_tool': 'get_device_auth_evidence',
                  'source': 'SIM_DEVICE_AUTH_SERVICE',
                  'observed_at': '2026-01-01T00:00:00+00:00',
                  'verified': True, 'strength': 'E2', 'm4_approved': True}
            ex = {'id': 'dev.pos.exclude', 'type': 'device_authentication_verified',
                  'field': 'device_authentication', 'value': 'success',
                  'source_tool': 'get_device_auth_evidence',
                  'observed_at': '2026-01-01T00:00:00+00:00',
                  'verified': True, 'm4_approved': True}
            return ToolObservation(
                name='get_device_auth_evidence', data={}, evidence=[ev], exclusions=[ex],
                verification_records=[{'evidence_id': 'dev.pos',
                                       'verification_status': 'success',
                                       'qualification': {'eligible': True,
                                                         'declared_level': 'E2'}}],
                verification_policy='simulated_m4_approved',
                simulated_m4_approval=True)

        def negative(context):
            return ToolObservation(
                name='get_beneficiary_verification', data={},
                verification_records=[{'evidence_id': 'ben.neg',
                                       'verification_status': 'mismatch'}],
                verification_policy='simulated_m4_approved')

        class Planner:
            def decide(self, state, timeout_s):
                if not state.get('observations'):
                    return {'action': 'call_tools',
                            'tools': ['get_device_auth_evidence',
                                      'get_beneficiary_verification']}
                return {'action': 'finish', 'verdict': 'supports_pass',
                        'evidence_ids': ['dev.pos'],
                        'exclusion_ids': ['dev.pos.exclude']}

        row = {'transaction_id': 'CROSS-CONFLICT', 'p': .2, 'p_b': .2,
               'total_score': 0, 'missing_key_fields': False, 'cold_start': False,
               'is_calibrated': True, 'amount': 100, 'currency': 'HKD',
               'timestamp': '2026-01-02T00:00:00+00:00'}
        agent = InvestigationAgent(
            Planner(),
            ToolRegistry({'get_device_auth_evidence': positive,
                          'get_beneficiary_verification': negative},
                         allowed_tools=('get_device_auth_evidence',
                                        'get_beneficiary_verification'),
                         policy='simulated_m4_approved'))
        result = DecisionPipeline(RouterConfig(.126206), agent).process(row, mode='C')
        self.assertTrue(result.trace['agent_verification_conflict'])
        self.assertEqual(result.trace['agent_verdict'], 'inconclusive')
        self.assertEqual(result.trace['agent_verdict_override_reason'],
                         'verification_conflict')
        self.assertEqual(result.decision.state, State.REVIEW_HUMAN)

    def test_unapproved_e2_looking_record_cannot_pass(self):
        class Handler:
            def __call__(self, context):
                ev = {'id': 'dev.unapproved', 'family': 'get_device_auth_evidence',
                      'field': 'device_authentication', 'value': {'status': 'success'},
                      'source_tool': 'get_device_auth_evidence',
                      'source': 'SIM_DEVICE_AUTH_SERVICE',
                      'observed_at': '2026-01-01T00:00:00+00:00',
                      'verified': True, 'strength': 'E2', 'm4_approved': False}
                ex = {'id': 'dev.unapproved.exclude',
                      'type': 'device_authentication_verified',
                      'field': 'device_authentication', 'value': 'success',
                      'source_tool': 'get_device_auth_evidence',
                      'observed_at': '2026-01-01T00:00:00+00:00',
                      'verified': True, 'm4_approved': False}
                return ToolObservation(name='get_device_auth_evidence', data={},
                                       evidence=[ev], exclusions=[ex])

        class Planner:
            def decide(self, state, timeout_s):
                if not state.get('observations'):
                    return {'action': 'call_tool', 'tool': 'get_device_auth_evidence'}
                return {'action': 'finish', 'verdict': 'supports_pass',
                        'evidence_ids': ['dev.unapproved'],
                        'exclusion_ids': ['dev.unapproved.exclude']}

        row = {'transaction_id': 'UNAPPROVED-TEST', 'p': .2, 'p_b': .2,
               'total_score': 0, 'missing_key_fields': False, 'cold_start': False,
               'is_calibrated': True, 'amount': 100, 'currency': 'HKD',
               'timestamp': '2026-01-02T00:00:00+00:00'}
        agent = InvestigationAgent(
            Planner(),
            ToolRegistry({'get_device_auth_evidence': Handler()},
                         allowed_tools=('get_device_auth_evidence',), policy='observe'))
        result = DecisionPipeline(RouterConfig(.126206), agent).process(row, mode='C')
        self.assertEqual(result.trace['agent_verdict'], 'inconclusive')
        self.assertEqual(result.trace['agent_verdict_override_reason'],
                         'unapproved_simulated_evidence')
        self.assertEqual(result.decision.state, State.REVIEW_HUMAN)

    def test_conflict_forces_conservative_verdict(self):
        class ConflictHandler:
            def __call__(self, context):
                ev = {'id': 'dev.e1', 'family': 'get_device_auth_evidence',
                      'field': 'device_authentication', 'value': {'status': 'success'},
                      'source_tool': 'get_device_auth_evidence',
                      'source': 'SIM_DEVICE_AUTH_SERVICE',
                      'observed_at': '2026-01-01T00:00:00+00:00',
                      'verified': True, 'strength': 'E3', 'm4_approved': True}
                ex = {'id': 'dev.exclude', 'type': 'device_authentication_verified',
                      'field': 'device_authentication', 'value': 'success',
                      'source_tool': 'get_device_auth_evidence',
                      'observed_at': '2026-01-01T00:00:00+00:00',
                      'verified': True, 'm4_approved': True}
                return ToolObservation(
                    name='get_device_auth_evidence', data={}, evidence=[ev], exclusions=[ex],
                    verification_records=[{'evidence_id': 'dev.e1',
                                           'verification_status': 'success'}],
                    verification_conflict=True,
                    verification_policy='simulated_m4_approved',
                    simulated_m4_approval=True)

        class Planner:
            def decide(self, state, timeout_s):
                if not state.get('observations'):
                    return {'action': 'call_tool', 'tool': 'get_device_auth_evidence'}
                return {'action': 'finish', 'verdict': 'supports_pass',
                        'evidence_ids': ['dev.e1'], 'exclusion_ids': ['dev.exclude']}

        row = {
            'transaction_id': 'CONFLICT-TEST', 'p': .2, 'p_b': .2,
            'total_score': 0, 'missing_key_fields': False, 'cold_start': False,
            'is_calibrated': True, 'amount': 100, 'currency': 'HKD',
            'timestamp': '2026-01-02T00:00:00+00:00',
        }
        agent = InvestigationAgent(
            Planner(),
            ToolRegistry({'get_device_auth_evidence': ConflictHandler()},
                         allowed_tools=('get_device_auth_evidence',),
                         policy='simulated_m4_approved'))
        result = DecisionPipeline(RouterConfig(.126206), agent).process(row, mode='C')
        self.assertEqual(result.trace['agent_model_verdict'], 'supports_pass')
        self.assertEqual(result.trace['agent_verdict'], 'inconclusive')
        self.assertEqual(result.trace['agent_verdict_override_reason'], 'verification_conflict')
        self.assertTrue(result.trace['agent_verification_conflict'])
        self.assertEqual(result.decision.state, State.REVIEW_HUMAN)


if __name__ == '__main__':
    unittest.main(verbosity=2)
