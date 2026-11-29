import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ssl_levjepa.ac_ejepa import (
    ACTION_DIM,
    ACEJEPAConfig,
    ActionConditionedEntityJEPA,
    RawStateScorer,
    SUPPORT_ACTIONS,
    composite_tactical_reward,
    jepa_latent_loss,
    latent_health_metrics,
    mirror_action,
    mirror_state,
    pairwise_counterfactual_ranking_loss,
    select_support_action,
    vicreg_regularization,
)
from ssl_levjepa.ac_ejepa_train import run_smoke, stage1_step, stage2_step
from ssl_levjepa.state_pretraining import CONTEXT, ENTITIES, INPUTS


def _make_state(bsz: int = 2, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    state = torch.randn(bsz, CONTEXT, ENTITIES, INPUTS, generator=gen) * 0.3
    # Canonical team signs: slot 0 ball (0), slots 1..6 allies (+1), slots 7..12 opponents (-1).
    state[:, :, 0, 6:] = 0.0
    state[:, :, 1:7, 9] = 1.0
    state[:, :, 7:, 9] = -1.0
    mask = torch.ones(bsz, ENTITIES, dtype=torch.bool)
    return state, mask


class ACEJEPATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.cfg = ACEJEPAConfig(d_model=48, n_heads=4, encoder_layers=2, predictor_layers=1)

    def test_padding_mask_completely_isolates_inactive_entities(self):
        model = ActionConditionedEntityJEPA(self.cfg).eval()
        state, mask = _make_state(bsz=2)
        mask[:, 9:] = False
        altered = state.clone()
        altered[:, :, 9:, :] += 25.0
        actions = torch.randn(2, ACTION_DIM)
        with torch.no_grad():
            out_a = model(state, mask, action=actions)
            out_b = model(altered, mask, action=actions)
        torch.testing.assert_close(out_a["z_ctx"][:, :9], out_b["z_ctx"][:, :9], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_a["z_pred"][:, :, :9], out_b["z_pred"][:, :, :9], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_a["value"], out_b["value"], atol=1e-5, rtol=1e-5)

    def test_pitch_mirror_is_exact_involution_and_mirror_averaged_scoring_is_invariant(self):
        state, mask = _make_state(bsz=1)
        actions = torch.randn(len(SUPPORT_ACTIONS), ACTION_DIM)
        torch.testing.assert_close(mirror_state(mirror_state(state)), state)
        torch.testing.assert_close(mirror_action(mirror_action(actions)), actions)

        model = ActionConditionedEntityJEPA(self.cfg).eval()
        actor_idx = torch.ones(len(SUPPORT_ACTIONS), dtype=torch.long)
        orig = model.score_candidates(state, mask, actions, actor_index=actor_idx, mirror_average=True)
        refl = model.score_candidates(
            mirror_state(state), mask, mirror_action(actions), actor_index=actor_idx, mirror_average=True
        )
        torch.testing.assert_close(orig["value"], refl["value"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(orig["binary_probs"], refl["binary_probs"], atol=1e-5, rtol=1e-5)

    def test_ema_target_encoder_is_frozen_and_updates_smoothly(self):
        model = ActionConditionedEntityJEPA(self.cfg)
        self.assertTrue(all(not p.requires_grad for p in model.target_encoder.parameters()))
        before = [p.clone() for p in model.target_encoder.parameters()]
        with torch.no_grad():
            for p in model.context_encoder.parameters():
                p.add_(1.0)
        model.update_target_encoder(momentum=0.9)
        for p_before, p_after in zip(before, model.target_encoder.parameters(), strict=True):
            torch.testing.assert_close(p_after, p_before + 0.1, atol=1e-5, rtol=1e-5)

    def test_vicreg_and_health_metrics_detect_representation_collapse(self):
        mask = torch.ones(4, ENTITIES, dtype=torch.bool)
        spread = torch.randn(4, ENTITIES, 32)
        collapsed = torch.ones(4, ENTITIES, 32) * 0.5 + 1e-5 * torch.randn(4, ENTITIES, 32)

        reg_spread = vicreg_regularization(spread, mask)
        reg_collapsed = vicreg_regularization(collapsed, mask)
        self.assertGreater(reg_collapsed.item(), reg_spread.item() + 0.5)

        h_spread = latent_health_metrics(spread, mask)
        h_collapsed = latent_health_metrics(collapsed, mask)
        self.assertGreater(h_spread["effective_rank"], 10.0)
        self.assertLess(h_collapsed["min_dim_std"], 1e-3)

    def test_pairwise_counterfactual_ranking_loss_rewards_correct_ordering(self):
        rewards = torch.tensor([[0.0, 1.0, 0.2, -0.3, 0.5]])
        good_preds = torch.tensor([[0.0, 2.0, 0.3, -1.0, 0.8]])
        bad_preds = -good_preds
        loss_good = pairwise_counterfactual_ranking_loss(good_preds, rewards)
        loss_bad = pairwise_counterfactual_ranking_loss(bad_preds, rewards)
        self.assertLess(loss_good.item(), loss_bad.item())

    def test_stackelberg_predictor_is_sensitive_to_candidate_action(self):
        model = ActionConditionedEntityJEPA(self.cfg).eval()
        state, mask = _make_state(bsz=1)
        act_a = torch.zeros(1, ACTION_DIM)
        act_b = torch.zeros(1, ACTION_DIM)
        act_a[0, 0] = 1.0
        act_b[0, 2] = 1.0
        act_b[0, 5] = 0.8
        act_b[0, 6] = -0.5
        with torch.no_grad():
            out_a = model(state, mask, action=act_a, actor_index=torch.tensor([2]))
            out_b = model(state, mask, action=act_b, actor_index=torch.tensor([2]))
        diff = (out_a["z_pred"] - out_b["z_pred"]).abs().max().item()
        self.assertGreater(diff, 1e-4)

    def test_safety_gated_support_selector_enforces_gain_and_turnover_constraints(self):
        # Index 0 is native Sumatra.
        self.assertEqual(select_support_action([0.40, 0.43, 0.44], [0.10, 0.10, 0.10], gain_margin=0.05), 0)
        # Candidate 1 has big gain but exceeds turnover tolerance; candidate 2 is safe and clears gain.
        self.assertEqual(
            select_support_action([0.40, 0.80, 0.55], [0.10, 0.20, 0.12], gain_margin=0.05, turnover_tolerance=0.04),
            2,
        )

    def test_raw_state_control_and_smoke_pipeline_run_cleanly(self):
        raw = RawStateScorer(self.cfg)
        state, mask = _make_state(bsz=2)
        out = raw(state, mask, action=torch.randn(2, ACTION_DIM))
        self.assertEqual(out["value"].shape, (2,))
        self.assertEqual(out["binary_logits"].shape, (2, 5))

        smoke = run_smoke("cpu")
        self.assertTrue(np.isfinite(smoke["stage1_loss"]))
        self.assertTrue(np.isfinite(smoke["stage2_loss"]))
        self.assertGreater(smoke["stage1_rank"], 1.0)


if __name__ == "__main__":
    unittest.main()
