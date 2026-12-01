import unittest

import numpy as np

from ssl_levjepa.support_snr import DENSE, MARGINS, agreement, qualifies, summary


class SupportSnrTests(unittest.TestCase):
    def test_agreement_counts_legal_pairs_and_handles_ties_symmetrically(self):
        left = np.asarray([0., 1., 1., 8.])
        right = np.asarray([0., 1., -1., -9.])
        legal = np.asarray([True, True, True, False])
        self.assertEqual(agreement(left, right, legal, .01), (1.5, 3))
        self.assertEqual(agreement(right, left, legal, .01), (1.5, 3))
        self.assertEqual(agreement(left, right, [True, False, False, False], .01), (0, 0))

    def test_unestimable_layouts_stay_unestimable(self):
        measured = summary(np.zeros((50, len(MARGINS), 2)))
        for result in measured.values():
            self.assertIsNone(result["concordance"])
            self.assertIsNone(result["layout_ci95"])
            self.assertEqual(result["informative_action_pairs"], 0)

    def test_gate_requires_both_dense_endpoints_and_physical_parity(self):
        static = {"concordance": {key: {"concordance": .55} for key in DENSE}}
        dynamic = {"concordance": {key: {"concordance": .65} for key in DENSE},
                   "within_repeat_state_hash_match": .98, "between_repeat_state_hash_match": .99}
        self.assertTrue(qualifies(static, dynamic))
        dynamic["between_repeat_state_hash_match"] = .979
        self.assertFalse(qualifies(static, dynamic))
        dynamic["between_repeat_state_hash_match"] = .98
        dynamic["concordance"][DENSE[0]]["concordance"] = None
        self.assertFalse(qualifies(static, dynamic))
