import unittest

import numpy as np
import torch

from ssl_levjepa.entity_data import FEATURES, MIRROR_COLUMNS, canonical_episode, mirror_batch, paired_windows


class EntityDataTests(unittest.TestCase):
    def episode(self):
        return {
            "roster": [["BLUE", 1], ["YELLOW", 1]],
            "field_size_m": [9, 6],
            "frames": [
                [50_000_000 * i, [i / 10, 1, .11, 2, 0, .2],
                 [[0, 1, 0, 0, 0, 1, 0], [0, -1, 0, 0, 0, -1, 1]]]
                for i in range(36)
            ],
        }

    def test_real_cadence_and_three_target_offsets(self):
        source = self.episode()
        state, valid, stamps = canonical_episode(source, -1, "YELLOW")
        history, future = paired_windows(state, 0)
        self.assertEqual(stamps[15] - stamps[0], 750_000_000)
        self.assertEqual(valid.sum(), 3)
        self.assertEqual(state.dtype, np.float16)
        self.assertEqual(history.shape[0], 16)
        self.assertEqual(future.shape[:2], (3, 16))
        np.testing.assert_array_equal(future[:, -1], state[[20, 25, 35]])
        self.assertEqual(state[0, 2, FEATURES.index("is_ally")], 1)
        self.assertIn(FEATURES.index("angular_velocity_radps"), MIRROR_COLUMNS)
        self.assertAlmostEqual(float(state[0, 0, FEATURES.index("y_field")]), -1 / 3, places=3)
        source["frames"][1][0] = 0
        with self.assertRaises(ValueError):
            canonical_episode(source, -1, "YELLOW")

    def test_mirror_uses_a_shared_reflection_for_context_and_targets(self):
        state, _, _ = canonical_episode(self.episode(), 1, "BLUE")
        history, future = paired_windows(state, 0)
        batch = torch.tensor(np.stack([history, history]))
        targets = torch.tensor(np.stack([future, future]))
        selected = torch.tensor([True, False])
        reflected, reflected_targets = mirror_batch(batch, targets, selected)
        self.assertEqual(reflected[0, 0, 0, 1], -batch[0, 0, 0, 1])
        self.assertEqual(reflected_targets[0, 0, 0, 0, 1], -targets[0, 0, 0, 0, 1])
        torch.testing.assert_close(reflected[1], batch[1])
        restored, restored_targets = mirror_batch(reflected, reflected_targets, selected)
        torch.testing.assert_close(restored, batch)
        torch.testing.assert_close(restored_targets, targets)
