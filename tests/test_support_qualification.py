import copy
import unittest

from ssl_levjepa.support_campaign import FAMILIES
from ssl_levjepa.support_qualification import PARITY, combine


class QualificationTests(unittest.TestCase):
    def audit(self):
        return {"layouts": 100, "completed_layouts": 100, "trials": 500, "unsupported_trials": 0,
                **dict.fromkeys(PARITY, 1.), "eligible_by_action": [25] * 5,
                "halted_ball_displacement_max_m": 0., "gate_support_cohort_pass": True,
                "native_shot_balance": {"by_family": {name: {"starts": 25, "team_shot_starts": 4,
                    "team_shots": 4, "unclassified_kicks": 0} for name in FAMILIES}}}

    def test_all_cohorts_contribute_and_unknowns_remain_conservative(self):
        first, second = self.audit(), self.audit()
        second["native_shot_balance"]["by_family"][FAMILIES[-1]]["team_shots"] = 8
        second["native_shot_balance"]["by_family"][FAMILIES[-1]]["unclassified_kicks"] = 1
        result = combine([first, second])
        self.assertEqual(result["layouts"], 200)
        self.assertEqual(result["eligible_by_action"], [50] * 5)
        self.assertAlmostEqual(result["native_shot_balance"]["max_family_share"], 12 / 36)
        self.assertAlmostEqual(result["native_shot_balance"]["max_family_share_if_unclassified_are_shots"], 13 / 37)
        broken = copy.deepcopy(second)
        broken["completed_layouts"] = 99
        with self.assertRaises(ValueError):
            combine([first, broken])
        second["gate_support_cohort_pass"] = False
        self.assertFalse(combine([first, second])["gate_support_cohort_pass"])
