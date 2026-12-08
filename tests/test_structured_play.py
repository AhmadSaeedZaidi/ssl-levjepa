import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ssl_levjepa.attack_dagger import PILOT_ARMS, pilot_advances, pilot_schedule
from ssl_levjepa.attack_slate import BOUNDED_BONUS, bounded_scores, constrained_scores, pilot_schedule as slate_pilot_schedule
from ssl_levjepa.conservative_campaign import schedule_round
from ssl_levjepa.experiment import checksum, write_json
from ssl_levjepa.export_play import export
from ssl_levjepa.play_campaign import ROSTERS
from ssl_levjepa.play_data import CONSERVATIVE_REWARD_WEIGHTS, DENSE_TACTICAL_REWARD_WEIGHTS
from ssl_levjepa.play_learning import PlayLearner, PlayValue
from ssl_levjepa.tactical_live_eval import live_schedule
from ssl_levjepa.train_play import load
from ssl_levjepa.windows_cpu_load import load_summary


def synthetic_inputs(batch=2, entities=23, seed=11):
    rng = torch.Generator().manual_seed(seed)
    history = torch.randn(batch, 16, entities, 26, generator=rng) * .25
    history[..., 18:21] = 0.
    history[:, :, 0, 18] = 1.
    history[:, :, 1:7, 19] = 1.
    history[:, :, 7:13, 20] = 1.
    valid = torch.zeros(batch, entities, dtype=torch.bool)
    valid[:, :13] = True
    legal = torch.ones(batch, 6, dtype=torch.bool)
    return history, valid, legal


class StructuredPlayTest(unittest.TestCase):
    def test_bounded_slate_preserves_baseline_except_for_supported_attack(self):
        outcomes = torch.tensor([[[.5, .1, -.01, 0.], [.7, -.1, 0., 0.], [.8, .1, .3, 0.],
                                  [.9, .1, 0., 0.], [.5, .1, 0., -.1]]])
        base = torch.tensor([[.03, .04, .05, .06, -1e6, .07]])
        legal = torch.tensor([[True, True, True, True, False, True]])
        expected = base.clone()
        expected[0, 1] += BOUNDED_BONUS
        torch.testing.assert_close(bounded_scores(base, outcomes, legal), expected)

    def test_slate_policy_falls_back_when_quality_risk_or_legality_disqualifies_plays(self):
        outcomes = torch.tensor([[[.5, .1, .05, 0.], [.7, -.1, 0., 0.], [.8, .1, .3, 0.],
                                  [.9, .1, 0., 0.], [-.1, .1, 0., 0.]]])
        legal = torch.tensor([[True, True, True, True, False, True]])
        self.assertEqual(constrained_scores(outcomes, legal, .1).argmax().item(), 1)
        self.assertEqual(constrained_scores(outcomes, legal, 0.).argmax().item(), 0)
        self.assertEqual(constrained_scores(outcomes, legal, .4).argmax().item(), 3)

    def test_idle_qualification_checks_sample_count_and_load_tails(self):
        self.assertTrue(load_summary([3.] * 15)["pass"])
        self.assertFalse(load_summary([3.] * 14)["pass"])
        self.assertFalse(load_summary([6.] * 15)["pass"])
        self.assertFalse(load_summary([3.] * 13 + [25.] * 2)["pass"])

    def test_structured_pool_is_entity_permutation_invariant(self):
        torch.manual_seed(11)
        model = PlayValue(structured_pool=True, decoupled_heads=True, dropout=.15).eval()
        history, valid, legal = synthetic_inputs(batch=3)
        q_ref, latent_ref = model(history, valid, legal)
        permutation = torch.tensor([0, 4, 2, 6, 1, 5, 3, 10, 8, 12, 7, 11, 9, *range(13, 23)])
        q_perm, latent_perm = model(history[:, :, permutation], valid[:, permutation], legal)
        torch.testing.assert_close(q_perm, q_ref, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(latent_perm, latent_ref, atol=1e-6, rtol=1e-6)

    def test_decoupled_heads_isolates_q_gradients_from_future_loss(self):
        torch.manual_seed(29)
        model = PlayValue(structured_pool=True, decoupled_heads=True, dropout=.15).train()
        history, valid, legal = synthetic_inputs(batch=2)
        _, next_latent = model(history, valid, legal)
        next_latent.square().mean().backward()
        for module in (model.entity_readout, model.fuse, model.q):
            for parameter in module.parameters():
                self.assertIsNone(parameter.grad)
        for parameter in model.future_fuse.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)

    def test_zero_latent_and_reg_weights_produce_pure_td_cql_loss(self):
        learner = PlayLearner("random_encoder", 11, structured_pool=True, decoupled_heads=True, dropout=.1)
        history, valid, legal = synthetic_inputs(batch=4)
        action = torch.tensor([0, 1, 2, 3])
        returns = torch.tensor([.1, -.2, .3, -.1])
        discount = torch.full((4,), .97)
        loss_pure, terms_pure = learner.loss(
            history, valid, legal, action, history, valid, returns, discount, history, valid, legal,
            alpha_cql=0., latent_weight=0., reg_weight=0.,
        )
        torch.testing.assert_close(loss_pure, terms_pure["td"])
        self.assertIn("latent", terms_pure)
        loss_cql, terms_cql = learner.loss(
            history, valid, legal, action, history, valid, returns, discount, history, valid, legal,
            alpha_cql=.1, latent_weight=0., reg_weight=0., normalize_latent=True,
        )
        torch.testing.assert_close(loss_cql, terms_cql["td"] + .1 * terms_cql["cql"])
        self.assertTrue(torch.isfinite(terms_cql["latent"]))

    def test_reward_screen_and_dagger_use_disjoint_balanced_starts(self):
        pilot = list(pilot_schedule())
        dagger = list(schedule_round(4))
        expected = set(PILOT_ARMS)
        for division in ("DIV_A", "DIV_B"):
            for block in range(4):
                rows = [row for row in pilot if row["division"] == division and row["block"] == block]
                self.assertEqual({row["policy"] for row in rows}, expected)
                self.assertEqual(len({row["layout_first"] for row in rows}), 1)
        starts = {seed for row in pilot for seed in range(row["layout_first"], row["layout_first"] + row["episodes"])}
        rollout_ids = [seed for row in dagger for seed in range(row["first"], row["first"] + row["episodes"])]
        self.assertEqual(len(starts), 24)
        self.assertEqual(len(rollout_ids), 630)
        self.assertEqual(len(set(rollout_ids)), len(rollout_ids))
        self.assertTrue(starts.isdisjoint(rollout_ids))
        final_starts = {seed for row in live_schedule(fresh=True)
                        for seed in range(row["layout_first"], row["layout_first"] + row["episodes"])}
        self.assertEqual(len(final_starts), 240)
        self.assertTrue(final_starts.isdisjoint(starts | set(rollout_ids)))
        self.assertTrue(final_starts.isdisjoint(row["layout_first"] for row in live_schedule()))
        followup = list(slate_pilot_schedule())
        followup_starts = {seed for row in followup
                           for seed in range(row["layout_first"], row["layout_first"] + row["episodes"])}
        self.assertEqual(len(followup_starts), 24)
        self.assertTrue(followup_starts.isdisjoint(starts | set(rollout_ids) | final_starts))
        self.assertEqual(sum(row["episodes"] for row in followup), 264)
        for split, expected_episodes in (("train", 168), ("validation", 42)):
            for seed in (11, 29, 47):
                self.assertEqual(sum(row["episodes"] for row in dagger if row["split"] == split
                                     and row["behavior_seed"] == seed), expected_episodes)

        deltas = {key: {"delta": value} for key, value in (("shots", .10), ("same_possession_xg", .01),
                  ("turnovers", .03), ("goals", .01), ("opponent_goals", .02))}
        pilot_report = {"pretrained_minus_matched_control": {"stage19c": deltas}}
        self.assertTrue(pilot_advances(pilot_report))
        deltas["same_possession_xg"]["delta"] = -.001
        self.assertFalse(pilot_advances(pilot_report))

    def test_dense_tactical_recomputes_rewards_without_goal_spikes(self):
        fields = list(CONSERVATIVE_REWARD_WEIGHTS)
        full_weights = np.asarray([CONSERVATIVE_REWARD_WEIGHTS[name] for name in fields], dtype=np.float32)
        dense_weights = np.asarray([DENSE_TACTICAL_REWARD_WEIGHTS[name] for name in fields], dtype=np.float32)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = []
            next_id = 100
            for split in ("train", "validation"):
                for division, roster in ROSTERS:
                    name = f"{split}_{division}_{roster[0]}v{roster[1]}"
                    ep_id = [next_id]
                    next_id += 1
                    terms = np.zeros((1, 4, len(fields)), dtype=np.float32)
                    terms[0, 0, fields.index("progression")] = .5
                    terms[0, 1, fields.index("goal")] = 1.
                    terms[0, 2, fields.index("opponent_goal")] = 1.
                    terms[0, 3, fields.index("shot_xg")] = .2
                    reward = (terms @ full_weights).astype(np.float32)
                    path = root / f"{name}.npz"
                    np.savez_compressed(
                        path,
                        episode_id=np.asarray(ep_id),
                        history=np.zeros((1, 5, 23, 26), dtype=np.float32),
                        valid=np.ones((1, 5, 23), dtype=bool),
                        legal=np.ones((1, 5, 6), dtype=bool),
                        action=np.zeros((1, 4), dtype=np.int64),
                        reward=reward,
                        done=np.asarray([[False, False, False, True]]),
                        previous_play=np.zeros((1, 4), dtype=np.int64),
                        hold_before=np.zeros((1, 4), dtype=np.int64),
                        propensity=np.ones((1, 4), dtype=np.float32),
                        reward_terms=terms,
                    )
                    shards.append({
                        "name": name, "division": division, "roster": list(roster), "split": split,
                        "file": path.name, "sha256": checksum(path), "episode_ids": ep_id,
                    })
            write_json(root / "manifest.json", {
                "schema": "play-transitions-v2",
                "shards": shards,
                "reward_weights": CONSERVATIVE_REWARD_WEIGHTS,
                "reward_term_fields": fields,
            })
            full = load(root, torch.device("cpu"), dense_tactical=False)
            dense = load(root, torch.device("cpu"), dense_tactical=True)
            attack = load(root, torch.device("cpu"), attack_balanced=True)
            np.testing.assert_allclose(full["train"]["reward"][0].numpy(), [0.075, 5.0, -5.0, 0.2], atol=1e-6)
            np.testing.assert_allclose(dense["train"]["reward"][0].numpy(), [0.075, 0.0, 0.0, 0.2], atol=1e-6)
            expected_dense = (terms[0] @ dense_weights).astype(np.float32)
            np.testing.assert_allclose(dense["validation"]["reward"][0].numpy(), expected_dense, atol=1e-6)
            np.testing.assert_allclose(attack["validation"]["reward"][0].numpy(), [0.075, 0.0, 0.0, 0.8], atol=1e-6)

    def test_structured_decoupled_onnx_export_parity_and_latency(self):
        torch.manual_seed(47)
        model = PlayValue(structured_pool=True, decoupled_heads=True, dropout=.15).eval()
        history, valid, legal = synthetic_inputs(batch=2)
        examples = [(history[i:i + 1], valid[i:i + 1], legal[i:i + 1]) for i in range(2)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = {
                "online": model.state_dict(), "arm": "random_encoder", "seed": 47, "epoch": 1, "alpha_cql": .1,
                "structured_pool": True, "decoupled_heads": True, "dropout": .15,
            }
            restored = PlayValue.from_checkpoint(checkpoint).eval()
            report = export(restored, examples, root / "export", calls=200)
            self.assertTrue(report["parity_pass"])
            self.assertLess(max(report["max_abs_pytorch_ort_error"].values()), 1e-5)
            self.assertLess(report["standalone_q_ms_p50_p95_p99"][2], 2.5)
