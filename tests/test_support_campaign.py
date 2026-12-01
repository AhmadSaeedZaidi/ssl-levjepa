import copy
import json
from pathlib import Path
import tempfile
import unittest

from ssl_levjepa.support_campaign import (FAMILIES, SPLITS, audit_support, causal_window, phase_zero_metrics,
                                          state_hash, validate_ranges, worst_case_shot_share)
from ssl_levjepa.native_onnx import audit_full_shadow


class SupportCampaignTests(unittest.TestCase):
    def test_final_execution_deadline_can_reject_a_timely_model_choice(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            gate = {"native_only": False, "minimum_gain": .02, "maximum_extra_risk": .01}
            (root / "protocol.json").write_text(json.dumps({"full_onnx": {"threads": 1}, "deadline_shadow": True,
                "live_policy": {"gate": gate}, "execution_contract": "support-execution-v1", "layout_ids": [8], "replicates": 1}))
            (root / "runtime.json").write_text(json.dumps({"status": "completed"}))
            predictions = [[.5] * 8 for _ in range(5)]
            predictions[2][1] = .9
            execution = {"event": "support_execution", "timestamp_ns": 100, "choice": 0,
                         "reason": "deadline", "latency_ms": 6., "controls_action": True}
            row = {"layout_id": 8, "replicate": 0, "status": "completed", "support_controller": "learned_policy",
                   "intervention_state": {"timestamp_ns": 100}, "support_events": [
                       {"event": "support_candidates", "legal": [True] * 5},
                       {"event": "learned_support_decision", "timestamp_ns": 100, "status": "OVERRIDE",
                        "choice": 2, "controls_action": True, "latency_ms": 2., "predictions": predictions},
                       {"event": "support_assignment", "timestamp_ns": 100, "action": "cut_behind_defender"}, execution]}
            path = root / "states.jsonl"
            path.write_text(json.dumps(row))
            self.assertEqual(audit_full_shadow(root)["status_counts"], {"deadline": 1})
            report = json.loads((root / "full_onnx_latency.json").read_text())["starts"][0]
            self.assertEqual((report["selected_choice"], report["executed_choice"]), (2, 0))
            self.assertEqual(report["latency_ms"], 6.)
            execution.update(choice=2, reason="override")
            row["support_events"].append({"event": "waypoint_applied", "timestamp_ns": 100})
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "final bounded"):
                audit_full_shadow(root)

    def test_live_policy_audit_checks_predicted_choice_and_actual_waypoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            gate = {"native_only": False, "minimum_gain": .02, "maximum_extra_risk": .01}
            (root / "protocol.json").write_text(json.dumps({"full_onnx": {"threads": 1}, "deadline_shadow": True,
                "live_policy": {"kind": "untrained_interface_check", "gate": gate}, "layout_ids": [8], "replicates": 1}))
            (root / "runtime.json").write_text(json.dumps({"status": "completed"}))
            scores = [[.5] * 8 for _ in range(5)]
            scores[2][1] = .9
            event = {"event": "learned_support_decision", "timestamp_ns": 100, "status": "OVERRIDE",
                     "choice": 2, "controls_action": True, "latency_ms": 2., "predictions": scores}
            assignment = {"event": "support_assignment", "timestamp_ns": 100, "action": "cut_behind_defender"}
            row = {"layout_id": 8, "replicate": 0, "status": "completed", "support_controller": "learned_policy",
                   "intervention_state": {"timestamp_ns": 100}, "support_events": [
                       {"event": "support_candidates", "legal": [True] * 5}, event, assignment,
                       {"event": "waypoint_applied", "timestamp_ns": 100}]}
            path = root / "states.jsonl"
            path.write_text(json.dumps(row))
            audit_full_shadow(root)
            self.assertTrue(json.loads((root / "full_onnx_latency.json").read_text())["starts"][0]["waypoint_applied"])
            assignment["action"] = "stretch_wide"
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "assignment differs"):
                audit_full_shadow(root)
            assignment["action"] = "cut_behind_defender"
            scores[2][1] = .5
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "saved predictions"):
                audit_full_shadow(root)

    def test_live_path_warmup_is_disclosed_and_precedes_referee_release(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "protocol.json").write_text(json.dumps({"full_onnx": {"threads": 2}, "deadline_shadow": True,
                "warm_decision_path_during_halt": True, "layout_ids": [8], "replicates": 1}))
            (root / "runtime.json").write_text(json.dumps({"status": "completed"}))
            warm = {"phase": "HALT_before_referee_release", "controls_action": False, "calls": 100,
                    "wall_ms": 300., "status_counts": {"NATIVE_SCORE": 100}, "history_last_ns": 750_000_000}
            row = {"layout_id": 8, "replicate": 0, "status": "completed", "support_events": [],
                   "trigger": {"timestamp_ns": 800_000_000}, "pre_match_decision_warmup": warm}
            states = root / "states.jsonl"
            states.write_text(json.dumps(row))
            result = audit_full_shadow(root)
            self.assertEqual(result["pre_match_warmups"][0]["wall_ms"], 300.)
            warm["history_last_ns"] = 800_000_001
            states.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Invalid pre-match"):
                audit_full_shadow(root)
            row.pop("pre_match_decision_warmup")
            states.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Missing pre-match"):
                audit_full_shadow(root)

    def test_deadline_shadow_audit_rejects_a_late_hypothetical_override(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "protocol.json").write_text(json.dumps({"full_onnx": {"threads": 2}, "deadline_shadow": True,
                                                             "layout_ids": [8], "replicates": 1}))
            (root / "runtime.json").write_text(json.dumps({"status": "completed"}))
            event = {"event": "onnx_deadline_shadow", "timestamp_ns": 100, "status": "DEADLINE", "latency_ms": 5.2,
                     "choice": 0, "controls_action": False}
            row = {"layout_id": 8, "replicate": 0, "status": "completed", "intervention_state": {"timestamp_ns": 100},
                   "support_events": [{"event": "support_assignment"}, event]}
            path = root / "states.jsonl"
            path.write_text(json.dumps(row))
            self.assertEqual(audit_full_shadow(root)["status_counts"], {"deadline": 1})
            event.update(status="OVERRIDE", choice=1, predictions=[[0.] * 8 for _ in range(5)])
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Invalid deadline shadow outcome"):
                audit_full_shadow(root)

    def test_full_onnx_audit_keeps_errors_and_ineligible_starts_in_the_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "protocol.json").write_text(json.dumps({"full_onnx": {"threads": 2}, "layout_ids": [8, 9], "replicates": 1}))
            (root / "runtime.json").write_text(json.dumps({"status": "completed"}))
            tick = 1_000_000_000
            row = {"replicate": 0, "status": "completed", "intervention_state": {"timestamp_ns": tick}}
            eligible = {**row, "layout_id": 8, "support_events": [{"event": "support_assignment"},
                        {"event": "onnx_full_shadow_error", "timestamp_ns": tick, "message": "ORT test failure"}]}
            ineligible = {**row, "layout_id": 9, "support_events": []}
            states = root / "states.jsonl"
            states.write_text("\n".join(map(json.dumps, (eligible, ineligible))) + "\n")
            result = audit_full_shadow(root)
            self.assertEqual(result["scheduled_starts"], 2)
            self.assertEqual(result["status_counts"], {"error": 1, "ineligible": 1})
            eligible["support_events"].pop()
            states.write_text("\n".join(map(json.dumps, (eligible, ineligible))) + "\n")
            with self.assertRaisesRegex(ValueError, "does not match eligibility"):
                audit_full_shadow(root)

    def test_phase_zero_metrics_require_the_full_cohort_and_strict_latency_and_eligibility(self):
        manifest = {"families": FAMILIES, "gate0": {"trigger_hash_match": .98, "eligible_relative_difference_max": .01,
                    "shot_family_share_max": .35, "dummy_p99_ms_exclusive": 2., "dummy_fallbacks": 0}}
        support = {"layouts": 100, "completed_layouts": 100, "trials": 500, "eligible_by_action": [100] * 5,
                   "gate_support_cohort_pass": True, "intervention_state_hash_match": .98,
                   "native_shot_balance": {"max_family_share": .35, "gate_shot_share_pass": True,
                                           "by_family": {name: {"unclassified_kicks": 0, "team_shots": 5} for name in FAMILIES}}}
        latency = {"latency_ms_p50_p95_p99": [.25, .5, 1.99], "scheduled_starts": 200,
                   "statuses": {"within_deadline": 200}, "shadow_latency_thresholds_met": True}
        self.assertTrue(phase_zero_metrics(manifest, support, latency)["simulator_checks_pass"])
        stale = {**manifest, "families": (*FAMILIES[:-1], "set_piece_indirect")}
        self.assertFalse(phase_zero_metrics(stale, support, latency)["checks"]["four_family_shot_balance"])
        self.assertTrue(phase_zero_metrics(manifest, support, latency)["checks"]["four_family_shot_balance"])
        support.update(layouts=500, completed_layouts=500, trials=2500)
        self.assertTrue(phase_zero_metrics(manifest, support, latency)["checks"]["cohort_complete"])
        support["trials"] = 2499
        self.assertFalse(phase_zero_metrics(manifest, support, latency)["checks"]["cohort_complete"])
        support.update(layouts=100, completed_layouts=100, trials=500)
        support["eligible_by_action"][0] = 99
        self.assertFalse(phase_zero_metrics(manifest, support, latency)["checks"]["cohort_parity"])
        latency["latency_ms_p50_p95_p99"][2] = 2.
        self.assertFalse(phase_zero_metrics(manifest, support, latency)["checks"]["dummy_latency"])
        support["completed_layouts"] = 99
        self.assertFalse(phase_zero_metrics(manifest, support, latency)["checks"]["cohort_complete"])

    def test_unknown_shot_gate_uses_a_conservative_family_specific_bound(self):
        counts = {name: {"team_shots": n, "unclassified_kicks": unknown} for name, n, unknown in
                  zip(FAMILIES, (5, 5, 11, 11), (0, 0, 0, 1), strict=True)}
        self.assertAlmostEqual(worst_case_shot_share(counts), 12 / 33)
        counts[FAMILIES[0]]["team_shots"] += 2
        self.assertLessEqual(worst_case_shot_share(counts), .35)

    def support_rows(self):
        def state(timestamp):
            return {"timestamp_ns": timestamp, "ball": {"position_m": [0, 0, 0], "velocity_mps": [0, 0, 0]},
                    "robots": []}
        trigger = 800_000_000
        return [{"layout_id": 0, "replicate": action, "status": "completed", "controlled_robot": 3,
                 "source_family": "open_midfield_transition", "missed_ai_ticks": 0,
                 "history": [state(i * 50_000_000) for i in range(16)], "intervention_state": state(trigger),
                 "intervention_observation": state(trigger),
                 "decision_context": {"team_frame_inverted": False, "game_state": "RUNNING"},
                 "future": [state(trigger + i * 50_000_000) for i in range(1, 51)],
                 "support_events": [{"event": "support_candidates", "timestamp_ns": trigger,
                                     "robot": 3, "legal": [True] * 5, "targets_team_mm": [[i, i] for i in range(5)]},
                                    {"event": "support_assignment", "timestamp_ns": trigger}]}
                for action in range(5)]

    def audit(self, rows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "states.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            return audit_support(path)

    def test_support_audit_requires_unique_actions_and_exact_future_sampling(self):
        rows = self.support_rows()
        self.assertTrue(self.audit(rows)["gate_support_cohort_pass"])
        rows[-1]["replicate"] = 0
        with self.assertRaises(ValueError):
            self.audit(rows)
        rows = self.support_rows()
        rows[0]["future"][0]["timestamp_ns"] -= 50_000_000
        with self.assertRaises(ValueError):
            self.audit(rows)
        rows = self.support_rows()
        rows[0]["support_events"][0]["timestamp_ns"] += 10_000_000
        with self.assertRaises(ValueError):
            self.audit(rows)

    def test_support_gate_rejects_candidate_drift_ineligibility_and_unsupported_families(self):
        rows = self.support_rows()
        rows[0]["support_events"][0]["targets_team_mm"][0][0] = 99
        self.assertFalse(self.audit(rows)["gate_support_cohort_pass"])
        rows = self.support_rows()
        for row in rows:
            row["support_events"] = []
        self.assertFalse(self.audit(rows)["gate_support_cohort_pass"])
        rows = self.support_rows()
        for row in rows:
            row["status"] = "unsupported_scenario"
        result = self.audit(rows)
        self.assertFalse(result["gate_support_cohort_pass"])
        self.assertEqual(result["unsupported_trials"], 5)

    def test_support_gate_checks_encoder_inputs_and_controlled_robot(self):
        for field in ("intervention_observation", "history", "controlled_robot"):
            with self.subTest(field=field):
                rows = self.support_rows()
                if field == "controlled_robot":
                    rows[0][field] = 4
                elif field == "history":
                    rows[0][field][0]["ball"]["position_m"][0] = .01
                else:
                    rows[0][field]["ball"]["velocity_mps"][0] = .01
                self.assertFalse(self.audit(rows)["gate_support_cohort_pass"])
        rows = self.support_rows()
        rows[0]["future"][0]["ball"]["position_m"][0] = float("nan")
        with self.assertRaises(ValueError):
            self.audit(rows)

    def test_halted_cohort_cannot_pass_after_ball_is_relocated(self):
        rows = self.support_rows()
        for row in rows:
            row["mode"] = "halted_zero_velocity"
            row["trigger"] = copy.deepcopy(row["history"][-1])
            row["initial"] = copy.deepcopy(row["history"][0])
            row["initial"]["ball"]["position_m"][0] = 1.
        result = self.audit(rows)
        self.assertEqual(result["intervention_state_hash_match"], 1.)
        self.assertEqual(result["halted_ball_displacement_max_m"], 1.)
        self.assertFalse(result["gate_support_cohort_pass"])

    def test_identical_kinematics_do_not_hide_a_changed_team_frame(self):
        rows = self.support_rows()
        rows[0]["decision_context"]["team_frame_inverted"] = True
        result = self.audit(rows)
        self.assertEqual(result["intervention_state_hash_match"], 1.)
        self.assertEqual(result["decision_context_match"], 0.)
        self.assertFalse(result["gate_support_cohort_pass"])

    def test_real_causal_history_rejects_duplicate_missing_and_future_frames(self):
        frames = [{"timestamp_ns": i * 50_000_000} for i in range(16)]
        self.assertEqual(causal_window(frames, 760_000_000), frames)
        for invalid in (frames[:-1], frames[:-1] + [frames[-2]], frames[1:] + [{"timestamp_ns": 800_000_000}]):
            with self.assertRaises(ValueError):
                causal_window(invalid, 760_000_000)

    def test_all_split_boundaries_are_disjoint(self):
        validate_ranges(SPLITS)
        invalid = copy.deepcopy(SPLITS)
        invalid["val"][0] = invalid["train"][1]
        with self.assertRaises(ValueError):
            validate_ranges(invalid)

    def test_hash_includes_velocity_identity_time_and_has_stable_order(self):
        frame = {"timestamp_ns": 900000000, "ball": {"position_m": [0, 0, 0], "velocity_mps": [0, 0, 0]},
                 "robots": [{"team": team, "id": 1, "pose_m_rad": [0, 1, 0],
                             "velocity_mps_radps": [0, 0, 0]} for team in ("BLUE", "YELLOW")]}
        original = state_hash(frame)
        frame["robots"].reverse()
        self.assertEqual(original, state_hash(frame))
        frame["robots"][0]["pose_m_rad"][2] += 2 * 3.141592653589793
        self.assertEqual(original, state_hash(frame))
        frame["robots"][0]["velocity_mps_radps"][0] = .001
        self.assertNotEqual(original, state_hash(frame))
