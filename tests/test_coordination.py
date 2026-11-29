import unittest

import numpy as np

from ssl_levjepa.coordination import MS, observed_window, reception
from ssl_levjepa.passing_experiment import ARMS, passing_outcome, schedule
from ssl_levjepa.pass_history_study import CONDITIONS, schedule as history_schedule, team_outcomes
from ssl_levjepa.state_collection import FAMILIES, shard_schedule
from ssl_levjepa.outcome_training import (block_split, collection_schedule, logged_value,
                                        past_frames)
from ssl_levjepa.tactical_study import ARMS as TACTICAL_ARMS, compare_motion, label, study_schedule
from ssl_levjepa.receiver_probe import model_fit, rank_predict, score


class CoordinationTests(unittest.TestCase):
    def test_state_collection_holds_out_whole_layouts_sessions_and_family(self):
        plan = [row for shard in range(10) for row in shard_schedule(shard, 30000, 60, 909)]
        self.assertEqual(len({row["episode_id"] for row in plan}), len(plan))
        self.assertEqual(len({row["assignment_seed"] for row in plan}), len(plan))
        by_layout = {}
        for row in plan:
            by_layout.setdefault(row["block"], []).append(row)
            self.assertEqual(row["arm"], "UNIFORM")
            if row["split"] != "test":
                self.assertIn(row["scenario_family"], FAMILIES)
        for rows in by_layout.values():
            self.assertEqual({row["repeat"] for row in rows}, {0, 1})
            self.assertEqual(len({(row["session"], row["split"], row["scenario_family"]) for row in rows}), 1)
        self.assertEqual({row["split"] for row in plan if row["scenario_family"] == "crowded_flank"}, {"test"})

    def test_pass_history_uses_common_trigger_and_full_window_in_every_arm(self):
        rows = history_schedule(1980, 6, 42, 3)
        for block in range(1980, 1986):
            planned = [row for row in rows if row["block"] == block]
            self.assertEqual({r["condition"]: (r["arm"], r["carry_pass_history"]) for r in planned}, CONDITIONS)
            self.assertEqual({r["session"] for r in planned}, {(block - 1980) // 2})
            self.assertTrue(all(r["exact_pair"] and r["tactical_telemetry"] and not r.get("short_trace")
                                for r in planned))

    def test_team_outcomes_accept_only_acknowledged_actual_shots_without_an_assignment(self):
        frames = []
        for tick in range(8):
            row = {"timestamp_ns": tick * 10 * MS,
                   "robots": [{"team": "BLUE", "id": 2, "ball_contact": tick < 3},
                              {"team": "YELLOW", "id": 1, "ball_contact": tick >= 5}]}
            frames.append(row)
        frames[3].update(last_kick_timestamp_ns=30*MS, kicking_team="BLUE", kicking_bot=2)
        frames[7].update(last_kick_timestamp_ns=70*MS, kicking_team="YELLOW", kicking_bot=1)
        observations = [{"timestamp_ns": 20*MS, "team": "BLUE", "shooter": 2, "move": "GOAL_KICK", "sender_has_action": True},
                        {"timestamp_ns": 60*MS, "team": "YELLOW", "shooter": 1, "move": "GOAL_KICK", "sender_has_action": False}]
        result = team_outcomes(frames, {"team": "BLUE", "observer": observations, "trial": []})
        self.assertTrue(result["team_shot"])
        self.assertTrue(result["turnover"])
        self.assertFalse(result["opponent_shot"])
        self.assertEqual(len(result["unclassified_kicks"]), 1)

    def test_tactical_schedule_repeats_start_and_intervention_controls(self):
        rows = study_schedule(1800,6,202611201930)
        self.assertEqual(len({row["assignment_seed"] for row in rows}),24)
        for block in range(1800,1806):
            planned = [r for r in rows if r["block"]==block]
            self.assertEqual({r["condition"]:r["arm"] for r in planned},TACTICAL_ARMS)
            self.assertTrue(all(r["exact_pair"] and r["defenders"]==3 for r in planned))

    def test_layout_motion_comparison_catches_divergence_after_start(self):
        roster = (("BLUE",1),)
        original = (roster,np.array([[0.,0.,0.]]),np.zeros((1,3)),np.zeros(6))
        moved = (roster,np.array([[.2,0.,0.]]),np.zeros((1,3)),np.zeros(6))
        result = compare_motion({10*MS:original,20*MS:original},{10*MS:original,20*MS:moved})
        self.assertEqual(result["first_kinematic_difference_ms"],20)
        self.assertAlmostEqual(result["max_robot_distance_m"],.2)

    def test_controlled_progress_requires_reception_and_respects_attacking_side(self):
        rows = [{"timestamp_ns":0,"ball":{"position_m":[0,0,0]}},
                {"timestamp_ns":100*MS,"ball":{"position_m":[-1.2,0,0]}}]
        result = {"assignment":{"timestamp_ns":0,"assigned_receiver":3},"outcome_ns":100*MS,
                  "outcome":"controlled_reception",
                  "last_pass":{"intended_receiver":3,"sender_has_pass":True,"team_frame_inverted":True}}
        label(rows,result)
        self.assertTrue(result["advanced_0.5m"])
        self.assertAlmostEqual(result["controlled_gain_m"],1.2)
        result["outcome"] = "one_touch"
        label(rows,result)
        self.assertTrue(result["completed"])
        self.assertFalse(result["advanced_0.5m"])
    def test_outcome_collection_pairs_repeats_and_uses_distinct_action_seeds(self):
        trials = collection_schedule(1206,36,4,[3])
        self.assertEqual(len({row["assignment_seed"] for row in trials}),144)
        self.assertEqual({row["arm"] for row in trials},{"UNIFORM"})
        self.assertEqual([sum(block_split(row["block"],1206)==split for row in trials)
                          for split in ("train","validation","test")],[96,24,24])

    def test_causal_pass_frames_exclude_the_kick_and_future_ticks(self):
        rows = [{"timestamp_ns":(1+10*i)*MS} for i in range(100)]
        selected = past_frames(rows,551*MS)
        self.assertEqual(len(selected),16)
        self.assertLessEqual(selected[-1]["timestamp_ns"],541*MS)
        self.assertEqual(selected,past_frames(rows[:55],551*MS))

    def test_logged_value_reweights_unequal_randomization_support(self):
        result = logged_value(np.array([True,True,False]),np.array([1,0,1]),
                              np.array([.25,.5,.5]),np.array([2,4,4]))
        self.assertAlmostEqual(result["estimate"],2/3)
    def test_passing_schedule_pairs_all_arms_and_balances_seeds(self):
        trials = schedule(306,72,False)
        for block in range(306,378):
            rows = [r for r in trials if r["block"]==block]
            self.assertEqual({r["arm"] for r in rows},set(ARMS))
            self.assertEqual(len({r["encoder_seed"] for r in rows}),1)
        self.assertEqual([sum(r["encoder_seed"]==seed for r in trials) for seed in (42,43,44)],[96]*3)

    def test_window_cutoff_is_inclusive_and_ignores_future_rows(self):
        rows = [{"timestamp_ns":30*MS*i} for i in range(41)]
        full = observed_window(rows,1000*MS)
        self.assertEqual(full[-1]["timestamp_ns"],900*MS)
        self.assertEqual(len(full),16)
        self.assertEqual(full,observed_window(rows[:31],1000*MS))
        self.assertEqual(observed_window(rows[:15],1000*MS),[])

    def test_new_kick_before_stable_contact_is_ambiguous(self):
        rows = [{"timestamp_ns":t*10*MS,"field_size_m":[9,6],"ball":{"position_m":[0,0,0]},
                 "robots":[{"team":"BLUE","id":2,"ball_contact":t>0}]} for t in range(5)]
        self.assertEqual(reception(rows,0,4,("BLUE",1),{0,20*MS}),("another_kick",None,20*MS))
        self.assertEqual(reception(rows,0,4,("BLUE",1),{0}),("teammate",("BLUE",2),30*MS))

    def test_ranker_is_permutation_equivariant_and_uniform_score_is_chance(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(35,5,4))
        target = x[:,:,0].argmax(1)
        model = model_fit(x,target,.1)
        perm = [1,4,0,2,3]
        np.testing.assert_allclose(rank_predict(x[:,perm],model),rank_predict(x,model)[:,perm])
        self.assertAlmostEqual(score(np.full((35,5),.2),target)["top1"],.2)

    def test_native_receiver_impulse_counts_as_one_touch_without_barrier_contact(self):
        rows = [{"timestamp_ns":tick*10*MS,"field_size_m":[9,6],"ball":{"position_m":[0,0,0]},
                 "last_kick_timestamp_ns":None,"robots":[]} for tick in range(201)]
        for tick,actor in ((4,1),(12,3)):
            rows[tick].update(last_kick_timestamp_ns=tick*10*MS,kicking_team="BLUE",kicking_bot=actor)
        trace = {"episode_id":0,"mode":"NATIVE","team":"BLUE","encoder_seed":42,"missed_ai_ticks":0,
                 "trial":[{"event":"assignment","timestamp_ns":0,"sender":1,"team":"BLUE","assigned_receiver":3,
                           "native_receiver":3,"candidates":[2,3],"observed_until_ns":-10*MS}],
                 "observer":[{"timestamp_ns":0,"team":"BLUE","shooter":1,"intended_receiver":3,
                              "sender_has_pass":True,"receiver_has_pass":True,"team_frame_inverted":False}]}
        self.assertEqual(passing_outcome(rows,trace)["outcome"],"one_touch")
        rows[8]["latest_collision_team"] = "YELLOW"
        self.assertEqual(passing_outcome(rows,trace)["outcome"],"other_impulse")
