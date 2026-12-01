import unittest

import numpy as np

from ssl_levjepa.ac_ejepa import HORIZONS_MS
from ssl_levjepa.support_corpus import (
    eligible_subset_summary,
    execution_order,
    is_legal_subset_eligible,
    split_for,
    target_windows,
)


class SupportCorpusTest(unittest.TestCase):
    def test_shuffled_execution_order_preserves_candidate_ids(self):
        order = [3, 1, 0, 4, 2]
        rows = [{"replicate": action, "execution_order_rank": rank, "action_execution_order": order}
                for rank, action in enumerate(order)]
        self.assertEqual(execution_order(sorted(rows, key=lambda row: row["replicate"])), order)
        rows[0]["execution_order_rank"] = 1
        with self.assertRaises(ValueError):
            execution_order(rows)
        self.assertIsNone(execution_order([{"replicate": i} for i in range(5)]))

    def test_target_windows_end_at_each_registered_horizon(self):
        ticks = np.broadcast_to(np.arange(-15, 51)[None, None, :, None, None], (2, 5, 66, 1, 1))
        prefix, future = ticks[:, :, :16], ticks[:, :, 16:]
        result = target_windows(prefix, future, HORIZONS_MS)
        self.assertEqual(result.shape, (2, 5, 3, 16, 1, 1))
        for index, endpoint in enumerate((5, 10, 20)):
            np.testing.assert_array_equal(result[0, 0, index, :, 0, 0], np.arange(endpoint - 15, endpoint + 1))
        with self.assertRaisesRegex(ValueError, "20 Hz grid"):
            target_windows(prefix, future, [275])

    def test_development_and_campaign_ids_cannot_cross(self):
        ranges = {"train": [100, 199], "val": [200, 299], "locked_test": [400, 499], "live_eval": [500, 599]}
        self.assertEqual(split_for(99, ranges, True), "development")
        self.assertEqual(split_for(199, ranges, False), "train")
        self.assertEqual(split_for(200, ranges, False), "val")
        with self.assertRaises(ValueError):
            split_for(100, ranges, True)
        with self.assertRaises(ValueError):
            split_for(399, ranges, False)

    def test_variable_legal_subset_eligibility_preserves_native_requirement(self):
        self.assertTrue(is_legal_subset_eligible([True, True, False, False, False], min_legal=2))
        self.assertFalse(is_legal_subset_eligible([True, False, False, False, False], min_legal=2))
        self.assertFalse(is_legal_subset_eligible([False, True, True, True, True], min_legal=2))
        self.assertFalse(is_legal_subset_eligible([True, True, True, True, False], min_legal=5))
        self.assertTrue(is_legal_subset_eligible([True, True, True, True, True], min_legal=5))

    def test_eligible_subset_summary_tracks_k5_and_variable_retention(self):
        rows = [
            {"family": "wing_overload", "matches": {"a": True},
             "eligible_by_action": [True, True, False, False, False],
             "legal_by_action": [True, True, False, False, False]},
            {"family": "wing_overload", "matches": {"a": True},
             "eligible_by_action": [True, True, True, True, True],
             "legal_by_action": [True, True, True, True, True]},
            {"family": "set_piece_direct", "matches": {"a": False},
             "eligible_by_action": [True, True, True, True, True],
             "legal_by_action": [True, True, True, True, True]},
        ]
        summary = eligible_subset_summary(rows, min_legal=2)
        self.assertEqual(summary["k5_retained"], 1)
        self.assertEqual(summary["subset_retained"], 2)
        self.assertEqual(summary["by_family"]["wing_overload"]["subset_retained"], 2)
        self.assertEqual(summary["by_family"]["set_piece_direct"]["subset_retained"], 0)
