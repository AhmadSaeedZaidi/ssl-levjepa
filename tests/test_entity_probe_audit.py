import unittest

import numpy as np

from ssl_levjepa.entity_probe_audit import kinematic_predictions, summarize


class CausalKinematicBaselineTests(unittest.TestCase):
    def test_units_orientation_and_fixed_causal_window(self):
        history = np.tile([3., 4., 0., 1., .5, 0.], (16, 1))
        predictions = kinematic_predictions(history, -1)
        np.testing.assert_array_equal(predictions["persistence"], [-3., -4.])
        np.testing.assert_array_equal(predictions["constant_velocity"], [-4., -4.5])
        with self.assertRaises(ValueError):
            kinematic_predictions(np.vstack([history, [100., 100., 0., 0., 0., 0.]]), -1)

    def test_metrics_keep_two_dimensional_distance_and_disjoint_speed_regimes(self):
        actual = np.zeros((3, 2))
        forecasts = {"fixture": np.array([[3., 4.], [0., 0.], [0., 0.]])}
        result = summarize(actual, forecasts, np.array([.1, 1., 1.01]), np.zeros(3))
        self.assertEqual(result["stationary_le_0.1_mps"]["episodes"], 1)
        self.assertEqual(result["slow_0.1_to_1_mps"]["episodes"], 1)
        self.assertEqual(result["fast_gt_1_mps"]["episodes"], 1)
        self.assertEqual(result["stationary_le_0.1_mps"]["models"]["fixture"]["xy_rmse_m"], 5.)
        self.assertEqual(result["airborne_height_gt_0.05_m"]["models"], {})
