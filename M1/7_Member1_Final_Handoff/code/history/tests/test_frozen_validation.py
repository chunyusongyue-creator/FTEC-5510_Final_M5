"""Protect the validation-only workflow after generator freeze."""
import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_frozen_validation import formal_config, evaluate_validation, verify_freeze


class FrozenValidationTests(unittest.TestCase):
    def test_only_seed_changes_and_input_is_not_mutated(self):
        original = json.loads((ROOT / 'frozen/v1.2/config/default.json').read_text())
        expected = copy.deepcopy(original)
        result = formal_config(original, 20261107)
        self.assertEqual(original, expected)
        expected['seed'] = 20261107
        self.assertEqual(result, expected)

    def test_development_seeds_are_rejected(self):
        for seed in [5510, 5511, 5512]:
            with self.assertRaises(ValueError):
                formal_config({}, seed)

    def test_train_or_test_rows_never_reach_rule_engine(self):
        for split in ['train', 'test']:
            scorer = Mock()
            with self.assertRaises(ValueError):
                evaluate_validation([{'split': split, 'transaction_id': 'x'}], {'x': {}}, {}, scorer)
            scorer.assert_not_called()

    def test_mixed_cohort_and_extra_answers_are_rejected(self):
        scorer = Mock()
        with self.assertRaises(ValueError):
            evaluate_validation([{'split': 'validation', 'transaction_id': 'v'},
                                 {'split': 'test', 'transaction_id': 't'}], {'v': {}, 't': {}}, {}, scorer)
        with self.assertRaises(ValueError):
            evaluate_validation([{'split': 'validation', 'transaction_id': 'v'}], {'v': {}, 't': {}}, {}, scorer)
        scorer.assert_not_called()

    def test_validation_is_evaluated_once_per_row(self):
        rows = [{'split': 'validation', 'transaction_id': 'v'}]
        scorer = Mock(return_value={'action': 'PASS'})
        self.assertEqual(evaluate_validation(rows, {'v': {}}, {}, scorer), [{'action': 'PASS'}])
        scorer.assert_called_once_with(rows[0], {})

    def test_frozen_source_and_config_fingerprints_match(self):
        self.assertEqual(verify_freeze()['generator_version'], 'member1-v1.2')


if __name__ == '__main__':
    unittest.main()
