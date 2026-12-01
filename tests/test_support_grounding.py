import unittest

import torch

from ssl_levjepa.ac_ejepa import counterfactual_difference_loss
from ssl_levjepa.support_corpus import enrich_action_descriptors
from ssl_levjepa.support_grounding import candidate_diagnostics, perturb_descriptors


class SupportGroundingTests(unittest.TestCase):
    def test_delta_loss_cancels_background_and_stops_targets(self):
        target = torch.tensor([0., 1., 100., 200.]).reshape(1, 2, 1, 2, 1).requires_grad_()
        predicted = torch.tensor([[[[[7.], [1000.]]], [[[9.], [-1000.]]], [[[555.], [999.]]]]],
                                 requires_grad=True)
        target_with_illegal = torch.cat((target, target[:, :1]), dim=1)
        legal = torch.tensor([[True, True, False]])
        valid = torch.tensor([[True, False]])
        loss = counterfactual_difference_loss(predicted, target_with_illegal, valid, legal)
        self.assertEqual(float(loss.detach()), 97.5)
        shifted = counterfactual_difference_loss(predicted + 25., target_with_illegal, valid, legal)
        self.assertEqual(float(shifted.detach()), float(loss.detach()))
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertEqual(predicted.grad[0, 2].count_nonzero().item(), 0)
        self.assertEqual(predicted.grad[..., 1, :].count_nonzero().item(), 0)

    def test_diagnostic_masks_padding_and_preserves_native_reference(self):
        descriptors = torch.arange(32.).reshape(1, 4, 8)
        legal = torch.tensor([[True, True, False, True]])
        zero, shuffled = perturb_descriptors(descriptors, legal)
        torch.testing.assert_close(zero[:, 0], descriptors[:, 0])
        torch.testing.assert_close(zero[:, 1:, 3:], descriptors[:, 1:, 3:])
        self.assertEqual(zero[:, 1:, :3].count_nonzero().item(), 0)
        torch.testing.assert_close(shuffled, descriptors[:, [0, 3, 2, 1]])
        target = torch.tensor([0., 200., 3., 200., -99., 200., 3., 200.]).reshape(1, 4, 1, 2, 1)
        value = torch.tensor([[0., 1., 500., 1.]])
        valid = torch.tensor([[True, False]])
        correct = candidate_diagnostics(target, target, value, value, valid, legal)
        ignored = candidate_diagnostics(target[:, :1].expand_as(target), target, value * 0, value, valid, legal)
        self.assertEqual(correct["latent_delta_error"].item(), 0.)
        self.assertEqual(ignored["latent_delta_error"].item(), 9.)
        self.assertEqual(ignored["value_delta_error"].item(), 1.)

    def test_geometry_uses_guarded_metric_frame_and_ignores_padding(self):
        state = torch.zeros(1, 16, 6, 24)
        state[0, -1, :, 12:14] = -torch.tensor([[0., 0.], [1., 0.], [0., 0.], [2., 2.], [1., 1.], [2., 0.]])
        state[0, -1, 2, 21] = 1.
        state[0, -1, 0, 15:18] = torch.tensor([4.5, 1., 0.])
        valid = torch.tensor([[True, True, True, True, True, False]])
        opponent = torch.tensor([[False, False, False, False, True, False]])
        actions = torch.zeros(1, 5, 8)
        actions[0, 1, :3] = torch.tensor([1., 0., 1.])
        enriched = enrich_action_descriptors(state, valid, opponent, actions, torch.ones(1, 5, dtype=torch.long))
        torch.testing.assert_close(enriched[..., :8], actions)
        torch.testing.assert_close(enriched[0, 1, 8:], torch.tensor([2. ** .5, 1., 2.5, 2.]))
