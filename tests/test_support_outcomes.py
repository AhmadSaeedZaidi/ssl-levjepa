import unittest

from ssl_levjepa.support_outcomes import OUTCOME_FIELDS, label_rollout, possession_timing


class SupportOutcomeTests(unittest.TestCase):
    def test_timing_distinguishes_pre_shot_loss_from_post_shot_recovery(self):
        native = {"stable_control_bouts": [{"actor": ("BLUE", 1), "timestamp_ns": 10},
                                           {"actor": ("YELLOW", 0), "timestamp_ns": 30}],
                  "shots": [{"actor": ("BLUE", 1), "timestamp_ns": 20}]}
        self.assertTrue(possession_timing(native, "BLUE")["recovery_after_shot"])
        self.assertFalse(possession_timing(native, "BLUE")["loss_before_shot_or_without_shot"])
        native["shots"][0]["timestamp_ns"] = 40
        self.assertTrue(possession_timing(native, "BLUE")["loss_before_shot_or_without_shot"])
        native["shots"] = []
        self.assertTrue(possession_timing(native, "BLUE")["loss_before_shot_or_without_shot"])
        native["stable_control_bouts"] = []
        self.assertFalse(possession_timing(native, "BLUE")["loss_before_shot_or_without_shot"])

    def test_physical_pass_and_shot_join_to_native_offense(self):
        trigger = 1_000_000_000

        def at(tick):
            return trigger + tick * 10_000_000

        ticks = []
        for tick in range(1, 251):
            actor = ("BLUE", 1) if tick < 5 else ("BLUE", 3) if 12 <= tick < 20 else None
            row = {"timestamp_ns": at(tick), "score_blue_yellow": [int(tick >= 25), 0], "robots": []}
            if actor:
                row["robots"].append({"team": actor[0], "id": actor[1], "ball_contact": True})
            if tick in (6, 20):
                row.update(last_kick_timestamp_ns=at(tick), kicking_team="BLUE",
                           kicking_bot=1 if tick == 6 else 3,
                           kick_ball_xy_m=[1., .5], kick_opponents=[{"id": 0, "xy_m": [4., .2]}])
            ticks.append(row)

        def geometry(tick, y):
            return {"timestamp_ns": at(tick), "ball": {"position_m": [0., 0., 0.]},
                    "robots": [{"team": "YELLOW", "id": 0, "pose_m_rad": [3., y, 0.]}]}

        row = {"status": "completed", "replicate": 1, "intervention_state": geometry(0, 0.),
               "future": [geometry(i * 5, .5) for i in range(1, 51)], "outcome_ticks_100hz": ticks,
               "offense_observations": [
                   {"timestamp_ns": at(5), "team": "BLUE", "shooter": 1, "move": "PASS",
                    "sender_has_action": True, "receiver_has_pass": True, "intended_receiver": 3},
                   {"timestamp_ns": at(19), "team": "BLUE", "shooter": 3, "move": "GOAL_KICK",
                    "sender_has_action": True}],
               "decision_context": {"team": "BLUE", "team_frame_inverted": False},
               "score_blue_yellow_at_t0": [0, 0], "field_geometry_m": {"length": 9., "goal_width": 1.},
               "support_events": [{"event": "waypoint_applied"}]}
        labels = label_rollout(row)
        self.assertEqual(tuple(labels), OUTCOME_FIELDS)
        for key in ("executed", "pass_completed", "shot_2.5s", "same_pos_shot", "goal"):
            self.assertTrue(labels[key])
        self.assertFalse(labels["turnover"])
        self.assertEqual(labels["defender_disp_m"], .5)
        self.assertEqual(labels["lane_open_delta_m"], .5)
        self.assertGreater(labels["xg_proxy"], 0.)
        row["offense_observations"][0]["receiver_has_pass"] = False
        self.assertFalse(label_rollout(row)["pass_completed"])
