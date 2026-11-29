import unittest

from ssl_levjepa.tactical_live_audit import shot_before_loss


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
