import unittest

import numpy as np

from ssl_levjepa.entity_data import FEATURES
from ssl_levjepa.entity_probe import labels


class EntityProbeTests(unittest.TestCase):
    def test_shot_label_rejects_pre_context_and_opponent_events(self):
        history = np.zeros((36, 3, len(FEATURES)), dtype=np.float32)
        history[:, 1, FEATURES.index("is_enemy")] = 1
        history[:, 1, 1] = .5
        history[:, 2, :2] = [.5, 0.]
        times = np.arange(36) * 50_000_000
        outcome = {"team": "BLUE", "team_outcome": {"shots": [
            {"actor": ["BLUE", 1], "timestamp_ns": int(times[15]) + 1},
            {"actor": ["YELLOW", 2], "timestamp_ns": int(times[16])},
            {"actor": ["BLUE", 1], "timestamp_ns": int(times[-1]) + 1},
        ]}}
        ball, lane, shot = labels(history, np.ones(3, dtype=bool), times, [9, 6], outcome)
        np.testing.assert_array_equal(ball, [0., 0.])
        self.assertEqual(lane, 1.5)
        self.assertFalse(shot)
        outcome["team_outcome"]["shots"].append({"actor": ["BLUE", 1], "timestamp_ns": int(times[-1])})
        self.assertTrue(labels(history, np.ones(3, dtype=bool), times, [9, 6], outcome)[2])
