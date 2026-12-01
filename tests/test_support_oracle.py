from itertools import product
import unittest

import numpy as np

from ssl_levjepa.support_campaign import FAMILIES
from ssl_levjepa.support_oracle import action_frontier, eligible_balance, global_binary_oracle
from ssl_levjepa.support_outcomes import OUTCOME_FIELDS


class OracleTests(unittest.TestCase):
    def test_eligible_filter_can_destroy_four_family_shot_coverage(self):
        rows = [{"layout": i, "family": family, "outcomes": np.zeros((5, len(OUTCOME_FIELDS))).tolist()}
                for i, family in enumerate(FAMILIES)]
        shot = OUTCOME_FIELDS.index("shot_2.5s")
        rows[0]["outcomes"][0][shot] = 1.
        concentrated = eligible_balance(rows)
        self.assertEqual(concentrated["largest_eligible_native_shot_start_share"], 1.)
        self.assertFalse(concentrated["eligible_shot_start_share_lte_35_percent"])
        self.assertFalse(concentrated["all_families_have_eligible_native_shots"])
        for row in rows:
            row["outcomes"][0][shot] = 1.
        balanced = eligible_balance(rows)
        self.assertEqual(balanced["largest_eligible_native_shot_start_share"], .25)
        self.assertTrue(balanced["all_families_have_eligible_native_shots"])
        self.assertTrue(balanced["eligible_shot_start_share_lte_35_percent"])
        rows[0]["layout"] = 112000
        with self.assertRaises(ValueError):
            eligible_balance(rows)

    def test_global_constraint_can_trade_risk_between_layouts_without_exceeding_native(self):
        shots = np.array([[0, 1, 0, 0, 0], [0, 1, 0, 0, 0]])
        risks = np.array([[0, 1, 0, 0, 0], [1, 0, 1, 1, 1]])
        choices = global_binary_oracle(shots, risks)
        self.assertEqual(choices.tolist(), [1, 1])
        self.assertEqual(risks[np.arange(2), choices].sum(), risks[:, 0].sum())
        values = np.zeros((2, 5, len(OUTCOME_FIELDS)))
        values[..., OUTCOME_FIELDS.index("same_pos_shot")] = shots
        values[..., OUTCOME_FIELDS.index("turnover")] = risks
        frontier = action_frontier(values)
        self.assertEqual(frontier["per_layout_observed_safe_oracle"]["choices"], [0, 1])
        self.assertEqual(frontier["global_observed_turnover_budget_oracle"]["means"]["same_pos_shot"], 1.)

    def test_dynamic_program_matches_exhaustive_search_and_keeps_native_on_ties(self):
        random = np.random.default_rng(11)
        for _ in range(5):
            shots, risks = random.integers(0, 2, (2, 3, 5))
            choices = global_binary_oracle(shots, risks)
            budget = risks[:, 0].sum()
            best = max(sum(shots[i, a] for i, a in enumerate(actions)) for actions in product(range(5), repeat=3)
                       if sum(risks[i, a] for i, a in enumerate(actions)) <= budget)
            self.assertEqual(shots[np.arange(3), choices].sum(), best)
        zeros = np.zeros((3, 5), dtype=int)
        self.assertEqual(global_binary_oracle(zeros, zeros).tolist(), [0, 0, 0])
