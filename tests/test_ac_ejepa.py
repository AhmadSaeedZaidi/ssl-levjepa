import unittest
from unittest.mock import patch

import torch

from ssl_levjepa.ac_ejepa import (ActionFreeJEPA, CandidateValueJEPA, CausalEntityTemporal, EntityEncoder,
                                counterfactual_ranking, ema_momentum, pretraining_loss, shared_candidate_attention,
                                variance_covariance)


class EntityJEPATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)

    def test_action_evaluation_reuses_encoded_context_without_reencoding(self):
        model = CandidateValueJEPA(EntityEncoder(10, width=24, heads=3, layers=1, feedforward=48), 8, heads=3).eval()
        history = torch.randn(1, 16, 5, 10)
        valid = torch.tensor([[True, True, True, True, False]])
        opponent = torch.tensor([[False, False, True, True, False]])
        actions = torch.randn(1, 5, 8)
        controlled = torch.ones(1, 5, dtype=torch.long)
        with torch.no_grad():
            expected = model.predict(history, valid, opponent, actions, controlled)
            entities, _ = model.encoder(history, valid)
            with patch.object(model.encoder, "forward", side_effect=AssertionError("Context encoded twice")):
                actual = model.predict_encoded(entities, valid, opponent, actions, controlled)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b)

    def test_shared_query_attention_matches_original_mha_outputs_and_gradients(self):
        attention = torch.nn.MultiheadAttention(24, 3, batch_first=True)
        query = torch.randn(2, 6, 24, requires_grad=True)
        keys = torch.randn(2, 5, 4, 24, requires_grad=True)
        valid = torch.tensor([[True, True, False, False], [False, True, True, True]])
        original, _ = attention(query.repeat_interleave(5, dim=0), keys.flatten(0, 1), keys.flatten(0, 1),
                                key_padding_mask=(~valid).repeat_interleave(5, dim=0), need_weights=False)
        actual = shared_candidate_attention(attention, query, keys, valid)
        torch.testing.assert_close(actual.flatten(0, 1), original)
        parameters = (query, keys, *attention.parameters())
        expected_grad = torch.autograd.grad(original.square().sum(), parameters, retain_graph=True)
        actual_grad = torch.autograd.grad(actual.square().sum(), parameters)
        for a, b in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_candidate_batch_is_equivariant_to_action_order(self):
        model = CandidateValueJEPA(EntityEncoder(10, width=24, heads=3, layers=1, feedforward=48), 8, heads=3)
        state = torch.randn(2, 16, 5, 10)
        valid = torch.tensor([[True, True, True, True, False]] * 2)
        opponents = torch.tensor([[False, False, True, True, False]] * 2)
        actions = torch.randn(2, 5, 8)
        controlled = torch.ones(2, 5, dtype=torch.long)
        future, value = model(state, valid, opponents, actions, controlled)
        self.assertEqual(future.shape, (2, 5, 3, 5, 24))
        self.assertEqual(value.shape, (2, 5, 8))
        self.assertFalse(torch.allclose(value[:, 0], value[:, 1]))
        permuted_future, permuted_value = model(state, valid, opponents, actions.flip(1), controlled.flip(1))
        torch.testing.assert_close(permuted_future, future.flip(1))
        torch.testing.assert_close(permuted_value, value.flip(1))
        self.assertEqual(future[..., 4, :].count_nonzero().item(), 0)

    def test_ranking_ignores_invalid_and_tied_actions(self):
        observed = torch.tensor([[0., 1., 1., 2.]])
        legal = torch.tensor([[True, True, True, False]])
        correct = torch.tensor([[0., 2., 2., -100.]])
        incorrect = torch.tensor([[2., 0., 0., 100.]])
        self.assertLess(counterfactual_ranking(correct, observed, legal),
                        counterfactual_ranking(incorrect, observed, legal))
        self.assertEqual(counterfactual_ranking(correct, torch.ones_like(observed), legal).item(), 0.)

    def test_temporal_layer_is_causal_and_uses_the_oldest_observation(self):
        temporal = CausalEntityTemporal(10, width=24)
        state = torch.randn(2, 16, 5, 10, requires_grad=True)
        original = temporal(state)
        torch.testing.assert_close(temporal.last(state), original[:, -1])
        altered = state.detach().clone()
        altered[:, -1] += 100
        torch.testing.assert_close(original[:, :-1], temporal(altered)[:, :-1])
        original[:, -1, :, 0].sum().backward()
        self.assertGreater(state.grad[:, 0].abs().sum().item(), 0.)

    def test_entity_order_and_padding_do_not_change_valid_readouts(self):
        encoder = EntityEncoder(10, width=24, heads=3, layers=3, feedforward=48).eval()
        state = torch.randn(2, 16, 5, 10)
        valid = torch.tensor([[True, True, True, False, False]] * 2)
        entities, scene = encoder(state, valid)
        order = torch.tensor([2, 4, 0, 3, 1])
        permuted, permuted_scene = encoder(state[:, :, order], valid[:, order])
        torch.testing.assert_close(permuted, entities[:, order], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(scene, permuted_scene, atol=1e-5, rtol=1e-5)
        altered = state.clone()
        altered[:, :, 3:] = 1e4
        other_entities, other_scene = encoder(altered, valid)
        torch.testing.assert_close(entities, other_entities, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(scene, other_scene, atol=1e-5, rtol=1e-5)

    def test_target_is_stop_gradient_and_ema_updates_only_on_request(self):
        model = ActionFreeJEPA(10, width=24, heads=3, layers=1, feedforward=48).train()
        history = torch.randn(3, 16, 5, 10)
        valid = torch.tensor([[True, True, True, False, False]] * 3)
        future = torch.randn(3, 3, 16, 5, 10, requires_grad=True)
        predicted, entities = model(history, valid)
        target = model.targets(future, valid)
        loss, terms = pretraining_loss(predicted, target, entities, valid)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(terms), {"latent", "variance", "covariance"})
        loss.backward()
        self.assertIsNone(future.grad)
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))
        target_parameter = next(model.target_encoder.parameters())
        original = target_parameter.clone()
        with torch.no_grad():
            next(model.encoder.parameters()).add_(1.)
        torch.testing.assert_close(target_parameter, original)
        model.update_target(.5)
        torch.testing.assert_close(target_parameter, original + .5)
        self.assertFalse(model.target_encoder.training)

    def test_collapsed_samples_are_penalized_and_schedule_is_bounded(self):
        variance, covariance = variance_covariance(torch.zeros(4, 24))
        self.assertGreater(variance.item(), .9)
        self.assertEqual(covariance.item(), 0.)
        self.assertAlmostEqual(ema_momentum(0, 100), .996)
        self.assertAlmostEqual(ema_momentum(100, 100), .9995)
        with self.assertRaises(ValueError):
            variance_covariance(torch.zeros(1, 24))
        with self.assertRaises(ValueError):
            ema_momentum(101, 100)

    def test_compact_preset_reduces_parameters_and_supports_aux_kinematic_loss(self):
        from ssl_levjepa.ac_ejepa import ARCHITECTURE_PRESETS, CONTEXT

        base = ActionFreeJEPA(24, **ARCHITECTURE_PRESETS["base"])
        compact = ActionFreeJEPA(24, **ARCHITECTURE_PRESETS["compact"], aux_kinematic=True)
        base_params = sum(p.numel() for p in base.encoder.parameters())
        compact_params = sum(p.numel() for p in compact.encoder.parameters())
        self.assertLess(compact_params, base_params / 3)

        history = torch.randn(4, CONTEXT, 7, 24)
        targets = torch.randn(4, 3, CONTEXT, 7, 24)
        valid = torch.ones(4, 7, dtype=torch.bool)
        predicted, _ = compact(history, valid)
        # CUDA autocast leaves predicted latents in BF16 when this decoder runs.
        aux = compact.kinematic_auxiliary_loss(predicted.to(torch.bfloat16), targets, valid)
        self.assertTrue(torch.isfinite(aux))
        aux.backward()
        self.assertTrue(any(p.grad is not None for p in compact.encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in compact.target_encoder.parameters()))

    def test_cosine_learning_rate_is_indexed_by_optimizer_updates(self):
        from ssl_levjepa.train_entity import learning_rate_at_step

        self.assertEqual(learning_rate_at_step(.0003, 9000, 18000, False), .0003)
        self.assertAlmostEqual(learning_rate_at_step(.001, 0, 18000, True), .001)
        self.assertAlmostEqual(learning_rate_at_step(.001, 9000, 18000, True), .0005)
        self.assertAlmostEqual(learning_rate_at_step(.001, 18000, 18000, True), 0.)

    def test_preloaded_batches_match_disk_batches_deterministically(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from ssl_levjepa.train_entity import batches, preload_split, preloaded_batches

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            state = rng.normal(0.0, 0.5, size=(4, 45, 7, 24)).astype(np.float16)
            valid = np.ones((4, 7), dtype=bool)
            np.savez(root / "shard_0.npz", state=state, valid=valid)
            entries = [{"file": "shard_0.npz", "episodes": 4}]
            disk_out = list(batches(root, entries, batch_size=4, random=np.random.default_rng(1),
                                    windows_per_episode=3, shuffle=False))
            pre_states, pre_masks = preload_split(root, entries, torch.device("cpu"))
            mem_out = list(preloaded_batches(pre_states, pre_masks, batch_size=4, random=np.random.default_rng(1),
                                             windows_per_episode=3, shuffle=False))
            self.assertEqual(len(disk_out), len(mem_out))
            for (dh, dt, dm), (mh, mt, mm) in zip(disk_out, mem_out, strict=True):
                torch.testing.assert_close(dh, mh)
                torch.testing.assert_close(dt, mt)
                torch.testing.assert_close(dm, mm)


if __name__ == "__main__":
    unittest.main()
