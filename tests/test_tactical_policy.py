import unittest

import numpy as np

from ssl_levjepa.passing_experiment import MS
from ssl_levjepa.tactical_policy import causal_history, event_labels, paired_dr_delta, receiver_policy


class TacticalPolicyTests(unittest.TestCase):
    def test_history_requires_a_complete_causal_window(self):
        frames = [[(11 + 50 * i) * MS, None, None] for i in range(20)]
        with self.assertRaisesRegex(ValueError, "short_history"):
            causal_history(frames, 770 * MS)
        selected = causal_history(frames, 771 * MS)
        self.assertEqual(selected, frames[:16])

    def test_short_window_preserves_guard_and_sampling_interval(self):
        frames = [[(11 + 50 * i) * MS, None, None] for i in range(12)]
        self.assertEqual(causal_history(frames, 371 * MS, 8), frames[:8])
        with self.assertRaisesRegex(ValueError, "short_history"):
            causal_history(frames, 370 * MS, 8)
        with self.assertRaisesRegex(ValueError, "short_history"):
            causal_history(frames[:3] + frames[4:], 400 * MS, 8)

    def test_paired_dr_agreement_is_zero_and_residuals_correct_predictions(self):
        logged = np.array([0, 1])
        outcomes = np.array([0, 1])
        propensities = np.array([.5, .5])
        layouts = np.array([20, 21])
        estimates = np.array([[.2, .7], [.2, .7]])
        same = paired_dr_delta(np.array([0, 0]), logged, outcomes, propensities, layouts, estimates)
        alternate = paired_dr_delta(np.array([1, 1]), logged, outcomes, propensities, layouts, estimates)
        self.assertEqual(same["cluster_ci95"], [0., 0.])
        self.assertAlmostEqual(alternate["difference"], 1.)

    def test_override_requires_shot_gain_and_preserves_launch_probability(self):
        self.assertEqual(receiver_policy(np.array([.30, .34]), np.array([.8, .81])), 0)
        self.assertEqual(receiver_policy(np.array([.30, .45]), np.array([.8, .74])), 0)
        self.assertEqual(receiver_policy(np.array([.30, .45]), np.array([.8, .76])), 1)

    def test_only_own_team_shots_at_or_after_reception_are_rewarded(self):
        passing = {"team": "BLUE", "assignment": {"assigned_receiver": 2},
                   "last_pass": {"intended_receiver": 2, "sender_has_pass": True},
                   "outcome": "controlled_reception", "outcome_ns": 1000 * MS}
        shots = [{"actor": ["BLUE", 1], "timestamp_ns": 950 * MS},
                 {"actor": ["YELLOW", 2], "timestamp_ns": 1100 * MS}]
        self.assertEqual(event_labels(passing, {"shots": shots}),
                         {"launch": True, "completion": True, "shot": False})
        shots.append({"actor": ["BLUE", 2], "timestamp_ns": 1000 * MS})
        self.assertTrue(event_labels(passing, {"shots": shots})["shot"])


if __name__ == "__main__":
    unittest.main()
