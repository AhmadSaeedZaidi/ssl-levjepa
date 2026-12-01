import unittest

import torch

from ssl_levjepa.ac_ejepa import EntityEncoder
from ssl_levjepa.entity_data import FEATURES
from ssl_levjepa.support_learning import (CounterfactualJEPA, HEAD_FIELDS, RawStateSupportMLP, gated_choice,
                                         outcome_objective, reaction_weights)
from ssl_levjepa.support_outcomes import OUTCOME_FIELDS


class SupportLearningTest(unittest.TestCase):
    def test_outcome_losses_use_named_labels_and_mask_illegal_actions(self):
        labels = torch.zeros(1, 3, len(OUTCOME_FIELDS))
        labels[0, 1, OUTCOME_FIELDS.index("same_pos_shot")] = 1.
        scores = torch.zeros(1, 3, len(HEAD_FIELDS), requires_grad=True)
        legal = torch.tensor([[True, True, False]])
        loss, terms = outcome_objective(scores, labels, legal)
        loss.backward()
        shot_grad = scores.grad[0, :, HEAD_FIELDS.index("same_pos_shot")]
        self.assertGreater(shot_grad[0], 0)
        self.assertLess(shot_grad[1], 0)
        self.assertEqual(scores.grad[0, 2].count_nonzero(), 0)
        self.assertGreater(terms["rank"], 0)

    def test_context_weights_ignore_padding_and_farther_defenders(self):
        state = torch.zeros(1, 16, 6, len(FEATURES))
        field = FEATURES.index("ball_dx_m")
        state[0, -1, :, field] = torch.tensor([10., 0., 2., 1., 3., .01])
        valid = torch.tensor([[True, True, True, True, True, False]])
        opponent = torch.tensor([[False, False, True, True, True, False]])
        weights = reaction_weights(state, valid, opponent, torch.tensor([[1]]))
        torch.testing.assert_close(weights, torch.tensor([[[1.5, 1.5, 1.5, 1.5, 1., 0.]]]))

    def test_safety_gate_uses_the_native_risk_and_candidate_mask(self):
        outcomes = torch.zeros(3, 3, len(HEAD_FIELDS))
        outcomes[:, :, HEAD_FIELDS.index("same_pos_shot")] = torch.tensor([.2, .6, .9])
        outcomes[:, :, HEAD_FIELDS.index("turnover")] = torch.tensor([[.2, .27, .21], [.2, .21, .21], [.2, .21, .21]])
        legal = torch.tensor([[True, True, False], [True, True, False], [True, True, True]])
        torch.testing.assert_close(gated_choice(outcomes, legal, .1, .05), torch.tensor([0, 1, 2]))
        torch.testing.assert_close(gated_choice(outcomes, legal, 1., .05), torch.zeros(3, dtype=torch.long))

    def test_raw_control_ignores_padded_entities_and_matches_candidate_order(self):
        state = torch.randn(2, 16, 4, len(FEATURES))
        valid = torch.tensor([[True, True, True, False]] * 2)
        opponents = torch.tensor([[False, False, True, False]] * 2)
        descriptors = torch.randn(2, 5, 8)
        controlled = torch.ones((2, 5), dtype=torch.long)
        model = RawStateSupportMLP(len(FEATURES), 8, width=16).eval()
        original = model(state, valid, opponents, descriptors, controlled)
        state[:, :, 3] *= 100.
        reversed_candidates = model(state, valid, opponents, descriptors.flip(1), controlled.flip(1))
        torch.testing.assert_close(reversed_candidates, original.flip(1))

    def test_joint_loss_learns_predictor_without_updating_frozen_or_target_encoder(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        model = CounterfactualJEPA(EntityEncoder(len(FEATURES), width=24, heads=3, layers=1, feedforward=48),
                                   8, heads=3).train()
        history = torch.randn(2, 16, 5, len(FEATURES))
        windows = torch.randn(2, 5, 3, 16, 5, len(FEATURES), requires_grad=True)
        valid = torch.tensor([[True, True, True, True, False]] * 2)
        opponent = torch.tensor([[False, False, True, True, False]] * 2)
        controlled = torch.ones((2, 5), dtype=torch.long)
        legal = torch.ones((2, 5), dtype=torch.bool)
        descriptors = torch.randn(2, 5, 8)
        labels = torch.zeros(2, 5, len(OUTCOME_FIELDS))
        loss, terms = model(history, valid, opponent, descriptors, controlled, windows, labels, legal)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(terms), {"latent", "variance", "covariance", "value", "rank"})
        loss.backward()
        self.assertIsNone(windows.grad)
        self.assertTrue(all(p.grad is None for p in model.target.parameters()))
        self.assertTrue(all(p.grad is None for p in model.scorer.encoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.scorer.future.parameters()))
