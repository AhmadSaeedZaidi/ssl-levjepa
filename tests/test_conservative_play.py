import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from ssl_levjepa.conservative_campaign import schedule_round
from ssl_levjepa.conservative_live import fixed_schedule, live_schedule
from ssl_levjepa.conservative_replay import CHECKS, compare_pairs, schedule
from ssl_levjepa.conservative_slate import (LAYOUTS_PER_SESSION, audit_coverage_inputs, coverage_masks,
                                            outcome_rank_credit, ridge_predictions,
                                            schedule as slate_schedule, summarize_slate)
from ssl_levjepa.conservative_value_audit import boundary_validation_value, first_horizon
from ssl_levjepa.experiment import write_json
from ssl_levjepa.play_campaign import EVALUATION_FIELDS
from ssl_levjepa.play_data import CONSERVATIVE_REWARD_WEIGHTS, scoreboard_deltas, verify_hold
from ssl_levjepa.play_evaluation import LIVE_ARMS, summarize_live
from ssl_levjepa.play_fqe import FittedQ, policy_choices, prefix_support
from ssl_levjepa.play_learning import PlayLearner, PlayValue, conservative_penalty, gated_play
from ssl_levjepa.play_rollout import CaptureFailed, capture_with_retry
from ssl_levjepa.train_play import batch, decision_boundary_rows, paired_advantage_loss


class ConservativePlayTest(unittest.TestCase):
    def test_coverage_cohort_and_probe_exclude_pilot_and_unobserved_labels(self):
        jobs = list(slate_schedule("coverage"))
        self.assertEqual(len(jobs), 60)
        pilot = {base + offset for _, _, base, _ in slate_schedule() for offset in range(LAYOUTS_PER_SESSION)}
        coverage = {base + offset for _, _, base, _ in jobs for offset in range(LAYOUTS_PER_SESSION)}
        self.assertEqual(len(coverage), 240)
        self.assertTrue(pilot.isdisjoint(coverage))
        for division in ("DIV_A", "DIV_B"):
            splits = [split for arena, _, _, split in jobs if arena == division]
            self.assertEqual([splits.count(split) for split in ("train", "validation", "test")], [18, 6, 6])

        train = np.arange(13) < 10
        masks = coverage_masks(train, 5, 11)
        sparse, broad = masks["single_uniform"], masks["full_slate"]
        np.testing.assert_array_equal(sparse.sum(axis=1), train.astype(int))
        np.testing.assert_array_equal(sparse.sum(axis=0), np.full(5, 2))
        np.testing.assert_array_equal(broad.sum(axis=1), 5 * train)
        features = np.random.default_rng(21).normal(size=(13, 4))
        target = np.random.default_rng(22).normal(size=(13, 5))
        prediction = ridge_predictions(features, target, train, observed=sparse)
        np.testing.assert_array_equal(ridge_predictions(features, np.where(sparse, target, 100), train,
                                                        observed=sparse), prediction)
        np.testing.assert_allclose(ridge_predictions(features, target, train, observed=broad),
                                   ridge_predictions(features, target, train))

        state = {"history": np.ones((16, 2, 26)), "valid": np.ones(2), "legal": np.ones(6),
                 "division": "DIV_A", "session": "train1", "split": "train", "intervention_ticks": [4] * 5}
        audit = audit_coverage_inputs([state])
        self.assertEqual(audit["strata"]["train/DIV_A"]["intervention_ticks"], [4] * 5)
        with self.assertRaisesRegex(ValueError, "multiple coverage splits"):
            audit_coverage_inputs([state, {**state, "split": "test", "session": "test1"}])

    def test_hysteresis_bootstrap_uses_the_reference_below_the_margin(self):
        learner = PlayLearner("raw_state", 11)
        history = torch.zeros(1, 16, 3, 26)
        valid = torch.ones(1, 3, dtype=torch.bool)
        legal = torch.ones(1, 6, dtype=torch.bool)
        estimate = learner.online(history, valid, legal)[0][0, 0]
        online = torch.tensor([[.50, .55, .00, .00, .00, .00]])
        target = torch.tensor([[.25, .90, .00, .00, .00, .00]])
        arguments = (history, valid, legal, torch.tensor([0]), history, valid,
                     torch.zeros(1), torch.ones(1), history, valid, legal)
        with patch.object(learner.online, "forward", return_value=(online, None)):
            with patch.object(learner.target, "forward", return_value=(target, None)):
                _, greedy = learner.loss(*arguments)
                _, gated = learner.loss(*arguments, torch.tensor([0]), bootstrap_margin=.075)
        torch.testing.assert_close(greedy["td"], torch.nn.functional.smooth_l1_loss(estimate, target[0, 1]))
        torch.testing.assert_close(gated["td"], torch.nn.functional.smooth_l1_loss(estimate, target[0, 0]))

    def test_decision_value_includes_native_prefix_and_terminal_rewards(self):
        legal = torch.tensor([[[True, False], [True, True], [True, False]],
                              [[True, False], [True, False], [True, False]]])
        rows = {"legal": legal, "hold_before": torch.zeros(2, 2, dtype=torch.long),
                "reward": torch.tensor([[1., 2.], [3., 4.]])}
        nuisance = SimpleNamespace(validation_x=torch.ones(2, 3, 1))
        scores = boundary_validation_value(nuisance, rows, torch.tensor([[0, 1, 0], [0, 0, 0]]),
                                           torch.tensor([[3., 5.]]))
        self.assertAlmostEqual(scores, ((1 + .97 * 5) + (3 + .97 * 4)) / 2, places=5)

    def test_prefix_support_removes_later_observations_after_a_policy_mismatch(self):
        actions = torch.tensor([[0, 1, 0], [1, 0, 0], [0, 1, 0]])
        choices = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        propensity = torch.tensor([[.5, 1., 1.], [.5, 1., 1.], [.5, .5, .5]])
        support = prefix_support(actions, choices, propensity, horizons=(1, 3))
        self.assertEqual(support[1]["matching_prefixes"], 3)
        self.assertEqual(support[3]["matching_prefixes"], 2)
        self.assertAlmostEqual(support[3]["effective_sample_size"], 25 / 17)

    def test_live_fqe_audit_uses_only_events_before_the_horizon(self):
        events = [{"timestamp_ns": time} for time in (29, 30, 31)]
        episode = {"duration_s": 20, "decisions": [{"timestamp_ns": i} for i in range(40)],
                   **{key: events for key in ("frames", "outcome_ticks_100hz", "offense_observations")}}
        cut = first_horizon(episode)
        self.assertEqual(cut["duration_s"], 15)
        self.assertEqual(len(cut["decisions"]), 30)
        for key in ("frames", "outcome_ticks_100hz", "offense_observations"):
            self.assertEqual(cut[key], events[:1])
        self.assertEqual(len(episode["decisions"]), 40)

    def test_paired_supervision_uses_native_relative_values(self):
        q = torch.tensor([[2., 1., 3., 4., 5., 6.]])
        advantage = torch.tensor([[-1., 1., 2., 3., 4.]])
        self.assertEqual(paired_advantage_loss(q + 7, advantage).item(), 0)
        self.assertGreater(paired_advantage_loss(q, -advantage).item(), 0)

    def test_repeat_ordering_treats_asymmetric_ties_as_half_agreement(self):
        signal = [0, 1, 0, 0, 0, 0]
        tied = [0] * 6
        self.assertEqual(outcome_rank_credit(signal, signal, .01), (5, 5))
        self.assertEqual(outcome_rank_credit(signal, tied, .01), (2.5, 5))
        self.assertEqual(outcome_rank_credit(signal, [0, -1, 0, 0, 0, 0], .01), (0, 5))
        self.assertEqual(outcome_rank_credit(tied, tied, .01), (0, 0))

    def test_raw_skip_keeps_the_encoder_frozen_and_round_trips_its_value_path(self):
        model = PlayLearner("random_encoder", 11, raw_skip=True)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.online.backbone.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.online.raw.parameters()))
        features = torch.zeros(1, 16, 3, 26)
        features[0, :, 0, 18] = 1
        features[0, :, 1, 19] = 1
        features[0, :, 2, 20] = 1
        valid = torch.ones(1, 3, dtype=torch.bool)
        legal = torch.ones(1, 6, dtype=torch.bool)
        saved = {"arm": "random_encoder", "raw_skip": True, "online": model.online.state_dict()}
        reloaded = PlayValue.from_checkpoint(saved)
        for out, restored in zip(model.online(features, valid, legal), reloaded(features, valid, legal), strict=True):
            torch.testing.assert_close(out, restored)

    def test_full_slate_uses_disjoint_sessions_and_requires_the_complete_action_set(self):
        jobs = list(slate_schedule())
        layouts = {split: {base + offset for _, _, base, label in jobs if label == split
                          for offset in range(LAYOUTS_PER_SESSION)}
                   for split in ("train", "validation", "test")}
        self.assertEqual({key: len(value) for key, value in layouts.items()}, {"train": 32, "validation": 8, "test": 8})
        self.assertEqual(len(set.union(*layouts.values())), 48)
        broken = [{"layout_seed": 1, "branch_slot": index, "warmup_replayed": index > 0, "fixed_play": 0}
                  for index in range(7)]
        with self.assertRaisesRegex(ValueError, "Missing fixed play"):
            summarize_slate(broken, 1)

    def test_slate_probe_fits_only_training_labels(self):
        features = np.array([[0.], [1.], [2.], [9.]])
        target = np.arange(20).reshape(4, 5).astype(float)
        train = np.array([True, True, False, False])
        expected = ridge_predictions(features, target, train)
        target[~train] += 1000
        np.testing.assert_array_equal(ridge_predictions(features, target, train), expected)

    def test_decision_targets_skip_held_and_native_only_ticks(self):
        rows = {
            "reward": torch.tensor([[1., 2., 3., 4., 5.]]),
            "done": torch.tensor([[False, False, False, False, True]]),
            "hold_before": torch.tensor([[0, 1, 0, 0, 1]]),
            "legal": torch.tensor([[[True, True], [True, True], [True, False],
                                    [True, True], [True, True], [True, False]]]),
        }
        targets = decision_boundary_rows(rows, gamma=.5)
        mask = targets["decision_mask"]
        self.assertEqual(mask.tolist(), [[True, False, False, True, False]])
        self.assertEqual(targets["bootstrap"][mask].tolist(), [3, 5])
        torch.testing.assert_close(targets["discount"][mask], torch.tensor([.125, 0.]))
        torch.testing.assert_close(targets["returns"][mask], torch.tensor([2.75, 6.5]))
        choices = torch.tensor([True, False])
        q = torch.tensor([[4., 0.], [12., 0.]])
        legal = torch.ones_like(q, dtype=torch.bool)
        logged = torch.tensor([0, 1])
        torch.testing.assert_close(conservative_penalty(q, legal, logged, choices),
                                   conservative_penalty(q[:1], legal[:1], logged[:1]))

    def test_replay_counts_physics_and_native_decision_parity_separately(self):
        frame = {"ball": {"position_m": [0, 0, 0]}, "robots": []}
        decision_state = {key: [] for key in CHECKS}
        episodes = []
        for layout in range(5):
            for replayed in (False, True):
                state = {**decision_state, "roles": ["attacker"] if replayed else ["defender"]}
                episodes.append({
                    "initial_state": frame, "frames": [frame] * 16, "layout_seed": layout,
                    "warmup_replayed": replayed, "fixed_play": 3 if replayed else 0,
                    "decisions": [{"legal_alternatives": True, "play": 3 if replayed else 0}],
                    "pre_decision": {"blue": state, "yellow": decision_state},
                })
        with patch("ssl_levjepa.conservative_replay.source_episodes", return_value=episodes):
            results = compare_pairs(Path("unused"), division="DIV_B", layout=0, branch_play=3)
            self.assertTrue(all(row["exact_history"] and not row["same_roles"] for row in results))
            self.assertEqual(results[0]["first_plays"], [0, 3])
            native_tick = {"legal_alternatives": True, "play": 0}
            for episode in episodes:
                episode["decisions"] = episode["decisions"] * 4 + [native_tick] * 12
            self.assertEqual(len(compare_pairs(
                Path("unused"), division="DIV_B", layout=0, branch_play=3, verify_release=True)), 5)
            episodes[1]["decisions"][4] = {"legal_alternatives": True, "play": 3}
            with self.assertRaisesRegex(ValueError, "did not take over"):
                compare_pairs(Path("unused"), division="DIV_B", layout=0, branch_play=3, verify_release=True)
            episodes[1]["layout_seed"] = 42
            with self.assertRaisesRegex(ValueError, "registered layout"):
                compare_pairs(Path("unused"), division="DIV_B", layout=0, branch_play=3)
        layouts = {start + i for _, _, start, _ in schedule() for i in range(5)}
        self.assertEqual(len(layouts), 120)

    def test_cql_penalty_uses_only_legal_actions_and_rewards_the_logged_action(self):
        q = torch.tensor([[2., 3., 100.], [-1., 40., 20.]], requires_grad=True)
        legal = torch.tensor([[True, True, False], [True, False, False]])
        loss = conservative_penalty(q, legal, torch.tensor([0, 0]))
        torch.testing.assert_close(loss, torch.nn.functional.softplus(torch.tensor(1.)) / 2)
        loss.backward()
        self.assertLess(q.grad[0, 0].item(), 0.)
        self.assertGreater(q.grad[0, 1].item(), 0.)
        self.assertEqual(q.grad[0, 2].item(), 0.)
        torch.testing.assert_close(q.grad[1], torch.zeros(3))

    def test_legal_hysteresis_current_and_native_thresholds(self):
        q = torch.tensor([[0., .25, 50.], [0., .25, 50.], [0., .25, 50.], [0., 0., 50.]])
        legal = torch.tensor([[True, True, False], [True, True, False], [True, False, False], [True, True, False]])
        current = torch.tensor([0, 1, 1, 1])
        torch.testing.assert_close(gated_play(q, legal, current, .25), torch.tensor([1, 1, 0, 1]))
        torch.testing.assert_close(gated_play(q, legal, current, .26), torch.tensor([0, 1, 0, 1]))
        torch.testing.assert_close(gated_play(q, legal, current, 0.), torch.tensor([1, 1, 0, 0]))

    def test_sticky_trace_rejects_early_switch_and_allows_referee_reset(self):
        def row(play, previous, before, after, probability, legal=True):
            return {"play": play, "previous_play": previous, "hold_before": before, "hold_after": after,
                    "propensity": probability, "legal_alternatives": legal}

        trace = [row(2, 0, 0, 2, 1 / 6), row(2, 2, 2, 1, 1), row(0, 0, 0, 0, 1, False),
                 row(4, 0, 0, 3, 1 / 6), row(4, 4, 3, 2, 1), row(4, 4, 2, 1, 1), row(4, 4, 1, 0, 1)]
        verify_hold({"decisions": trace}, uniform=True)
        trace[1]["play"] = 3
        with self.assertRaisesRegex(ValueError, "held action changed"):
            verify_hold({"decisions": trace}, uniform=True)

    def test_official_score_deltas_include_reversal_once(self):
        scores = [[0, 0], [1, 0], [1, 0], [1, 1], [0, 1]]
        ticks = [{"timestamp_ns": i, "score_blue_yellow": s} for i, s in enumerate(scores)]
        self.assertEqual(list(scoreboard_deltas(ticks, 0)), [(1, 1, 0), (3, 0, 1), (4, -1, 0)])
        self.assertEqual(list(scoreboard_deltas(ticks, 1)), [(1, 0, 1), (3, 1, 0), (4, 0, -1)])
        self.assertEqual([CONSERVATIVE_REWARD_WEIGHTS[key] for key in ("goal", "opponent_goal", "progression")], [5., -5., .15])

    def test_registered_rounds_are_disjoint_and_cover_every_roster(self):
        seen = set()
        for number in (1, 2, 3):
            schedule = list(schedule_round(number))
            self.assertEqual(sum(s["episodes"] for s in schedule if s["split"] == "train"), 700)
            self.assertEqual(len({tuple(s["roster"]) for s in schedule if s["split"] == "validation"}), 7)
            for row in schedule:
                ids = set(range(row["first"], row["first"] + row["episodes"]))
                self.assertFalse(seen & ids)
                seen.update(ids)

    def test_live_schedule_pairs_layouts_without_reusing_validation_or_episode_ids(self):
        tasks = list(live_schedule(3))
        validation_seeds = {seed for row in fixed_schedule() for seed in
                            range(row["layout_first"], row["layout_first"] + row["episodes"])}
        used_ids, layouts_by_arm = set(), {}
        for arm in LIVE_ARMS:
            rows = [row for row in tasks if row["policy"] == arm]
            self.assertEqual({arena: sum(row["episodes"] for row in rows if row["division"] == arena)
                              for arena in ("DIV_A", "DIV_B")}, {"DIV_A": 120, "DIV_B": 120})
            layouts_by_arm[arm] = set()
            for row in rows:
                self.assertEqual(row["seconds"], 20)
                ids = set(range(row["first"], row["first"] + row["episodes"]))
                self.assertFalse(used_ids & ids)
                used_ids.update(ids)
                layouts_by_arm[arm].update(range(row["layout_first"], row["layout_first"] + row["episodes"]))
        for seeds in layouts_by_arm.values():
            self.assertEqual(len(seeds), 240)
            self.assertEqual(seeds, layouts_by_arm["native"])
            self.assertFalse(seeds & validation_seeds)

    def test_capture_retry_preserves_failed_trace_and_reuses_completed_capture(self):
        def record(output, *, first):
            output.mkdir()
            if not (output.parent / "failed_attempts").exists():
                (output / "controller.log").write_text("panic", encoding="utf-8")
                write_json(output / "runtime.json", {"status": "failed"})
                raise CaptureFailed("controller exited")
            write_json(output / "runtime.json", {"status": "completed"})
            return output / "episodes.jsonl"

        with TemporaryDirectory() as folder, patch("ssl_levjepa.play_rollout.capture", side_effect=record) as capture:
            target = Path(folder).resolve() / "session"
            self.assertEqual(capture_with_retry(target, first=42), target / "episodes.jsonl")
            self.assertEqual(capture_with_retry(target, first=42), target / "episodes.jsonl")
            self.assertEqual(capture.call_args_list[0], capture.call_args_list[1])
            self.assertEqual(capture.call_count, 2)
            archive = target.parent / "failed_attempts/session/attempt_01/controller.log"
            self.assertEqual(archive.read_text(encoding="utf-8"), "panic")

    def test_paired_live_comparison_retains_native_and_matched_seed_contrasts(self):
        rows = []
        for layout, arena in enumerate(("DIV_A", "DIV_B")):
            for arm in LIVE_ARMS:
                episode = dict.fromkeys((*EVALUATION_FIELDS, "episode_reward", "eligible_switch_pairs"), 0)
                episode.update(episode_id=len(rows), layout_seed=layout, initial_kinematics_sha256=str(layout),
                               plays_on_eligible_ticks=[1, 0, 0, 0, 0, 0],
                               shots=2 if arm.startswith("pretrained_") else int(arm.startswith("native")))
                rows.append({"division": arena, "block": 0, "policy": arm, "seconds": 20, "layout_first": layout,
                             "episodes": 1, "metrics": {"per_episode": [episode]}})
        result = summarize_live(rows)
        self.assertEqual(result["paired_exact_initial_kinematics"], 2)
        self.assertEqual(result["seed_mean_metrics"]["pretrained"]["shots"]["session_ci95"], [1., 1.])
        self.assertEqual(result["pretrained_minus_matched_control"]["random_encoder"]["shots"]["session_ci95"], [2., 2.])

    def test_fqe_respects_existing_holds_and_does_not_bootstrap_terminals(self):
        q = torch.tensor([[0., .2, .5], [0., .25, .5], [0., .2, .5]])
        legal = torch.tensor([[True, True, True], [True, True, True], [True, False, False]])
        torch.testing.assert_close(policy_choices(q, legal, torch.tensor([1, 1, 1]),
                                                  torch.tensor([2, 0, 2]), .1), torch.tensor([1, 2, 0]))
        history = torch.zeros(6, 2, 16, 23, 26)
        rows = {"history": history, "valid": torch.ones(6, 2, 23, dtype=torch.bool),
                "action": torch.arange(6)[:, None], "previous_play": torch.zeros(6, 1, dtype=torch.long),
                "hold_before": torch.zeros(6, 1, dtype=torch.long), "reward": torch.ones(6, 1),
                "done": torch.ones(6, 1, dtype=torch.bool)}
        evaluator = FittedQ(rows, rows)
        reference = evaluator.estimate(torch.zeros(6, 2, dtype=torch.long), torch.zeros(6, 2, dtype=torch.long))
        self.assertGreater(reference["fqe_initial_value"], .95)
        self.assertLess(reference["fqe_initial_value"], 1.01)
        self.assertEqual(reference["fqe_training_action_counts"], [1] * 6)

    def test_td_bootstrap_and_conservative_loss_respect_executed_holds(self):
        legal = torch.ones(1, 4, 6, dtype=torch.bool)
        legal[0, -1, 1:] = False
        tensors = {"history": torch.zeros(1, 4, 16, 23, 26), "legal": legal,
                   "valid": torch.ones(1, 4, 23, dtype=torch.bool), "action": torch.tensor([[2, 2, 2]]),
                   "previous_play": torch.tensor([[0, 2, 2]]), "hold_before": torch.tensor([[0, 2, 1]]),
                   "returns": torch.zeros(1, 3), "discount": torch.zeros(1, 3), "bootstrap": torch.tensor([[1, 2, 3]])}
        features = batch(tensors, torch.arange(3), None)
        expected = torch.tensor([[True] * 6, [False, False, True, False, False, False],
                                 [False, False, True, False, False, False]])
        torch.testing.assert_close(features[2], expected)
        torch.testing.assert_close(features[-1], torch.vstack((expected[1:], legal[0, -1])))
        reflected = batch(tensors, torch.arange(3), torch.ones(3, dtype=torch.bool), with_bootstrap_reference=True)
        torch.testing.assert_close(reflected[-1], torch.tensor([3, 3, 0]))
