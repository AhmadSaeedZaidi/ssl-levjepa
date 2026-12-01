import json
import unittest
import numpy as np

from ssl_levjepa.support_repeat_audit import action_effect_repeatability, groups, physical_distances
from ssl_levjepa.support_outcomes import OUTCOME_FIELDS


class RepeatAuditTest(unittest.TestCase):
    def test_effects_use_each_repeats_native_control(self):
        values = np.zeros((1, 2, 5, len(OUTCOME_FIELDS)))
        col = OUTCOME_FIELDS.index("pass_completed")
        values[0, 0, 1, col] = 1
        values[0, 1, 0, col] = 1
        metric = action_effect_repeatability(values)["action_effects"]["stretch_wide"]["pass_completed"]
        self.assertEqual(metric["left_mean_effect"], 1)
        self.assertEqual(metric["right_mean_effect"], -1)
        self.assertEqual(metric["opposite_sign_layouts"], 1)

    def test_distances_align_robot_identity_and_reject_unsynchronized_frames(self):
        def robot(team, x):
            return {"team": team, "id": 1, "pose_m_rad": [x, 0., 0.]}

        a = {"timestamp_ns": 50, "ball": {"position_m": [0., 0., 0.]}, "robots": [robot("BLUE", 1.), robot("YELLOW", 4.)]}
        b = {"timestamp_ns": 50, "ball": {"position_m": [0., 0., 1.]}, "robots": [robot("YELLOW", 4.), robot("BLUE", 1.5)]}
        self.assertEqual(physical_distances(a, b), (1., .5))
        b["timestamp_ns"] = 100
        with self.assertRaisesRegex(ValueError, "same time and robot roster"):
            physical_distances(a, b)

    def test_repeat_schedules_reject_noncontiguous_duplicate_layouts(self):
        rows = [json.dumps({"layout_id": i, "replicate": 0}) for i in (1, 2, 1)]
        with self.assertRaisesRegex(ValueError, "Repeated layout 1"):
            list(groups(rows))
