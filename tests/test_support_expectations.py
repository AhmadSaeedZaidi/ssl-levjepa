import unittest

import numpy as np

from ssl_levjepa.support_expectations import held_out_repeat_selection
from ssl_levjepa.support_outcomes import OUTCOME_FIELDS


class SupportExpectationsTest(unittest.TestCase):
    def test_selection_never_uses_the_held_out_outcome(self):
        values = np.zeros((1, 4, 5, len(OUTCOME_FIELDS)))
        shot, risk = (OUTCOME_FIELDS.index(name) for name in ("same_pos_shot", "turnover"))
        values[0, :3, 1, shot] = 1
        original = held_out_repeat_selection(values)
        self.assertEqual(original["held_out_choices"][0][3], 1)
        values[0, 3, 2, shot] = 1
        changed = held_out_repeat_selection(values)
        self.assertEqual(changed["held_out_choices"][0][3], 1)
        values[0, :3, 1, risk] = 1
        self.assertEqual(held_out_repeat_selection(values)["held_out_choices"][0][3], 0)

    def test_ties_preserve_native_and_sparse_repeats_are_rejected(self):
        values = np.zeros((2, 3, 5, len(OUTCOME_FIELDS)))
        self.assertEqual(held_out_repeat_selection(values)["overrides"], 0)
        with self.assertRaises(ValueError):
            held_out_repeat_selection(values[:, :2])
