import unittest

from ssl_levjepa.tactical_live_audit import conditional_eligible_delta, shot_before_loss


class TacticalLiveAuditTests(unittest.TestCase):
    def test_shot_must_follow_reception_and_precede_first_opponent_control(self):
        row = {"team": "BLUE", "completion": True, "outcome_ns": 20,
               "stable_control_bouts": [{"timestamp_ns": 40, "actor": ["YELLOW", 2]}],
               "shots": [{"timestamp_ns": 15, "actor": ["BLUE", 3]},
                         {"timestamp_ns": 25, "actor": ["YELLOW", 2]},
                         {"timestamp_ns": 45, "actor": ["BLUE", 3]}]}
        self.assertFalse(shot_before_loss(row))
        row["shots"].append({"timestamp_ns": 20, "actor": ["BLUE", 3]})
        self.assertTrue(shot_before_loss(row))
        row["completion"] = False
        self.assertFalse(shot_before_loss(row))

    def test_conditional_eligible_delta_isolates_eligibility_imbalance(self):
        # Layout 0: both eligible, equal shots (0 delta)
        # Layout 1: pretrained eligible & scored, native NOT eligible -> eligibility drift, not conditional skill
        pairs = [
            {"native": {"assigned": True, "shot": True}, "pretrained": {"assigned": True, "shot": True}},
            {"native": {"assigned": False, "shot": False}, "pretrained": {"assigned": True, "shot": True}},
        ]
        res = conditional_eligible_delta(pairs, "pretrained", ("native",), "shot")
        self.assertEqual(res["paired_eligible_layouts"], 1)
        self.assertAlmostEqual(res["eligibility_delta"], 0.5)
        self.assertAlmostEqual(res["conditional_delta"], 0.0)


if __name__ == "__main__":
    unittest.main()
