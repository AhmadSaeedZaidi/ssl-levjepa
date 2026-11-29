import unittest

import torch

from ssl_levjepa.state_pretraining import CONTEXT, ENTITIES, FRAMES, HORIZONS, INPUTS, StateForecaster, batch
from ssl_levjepa.tactical_benchmark import layouts, plan_shard


class StateLearningTests(unittest.TestCase):
    def test_context_and_forecast_offsets_share_an_episode_without_overlap(self):
        timestamps = torch.arange(FRAMES, dtype=torch.float32)
        data = (timestamps[None, :, None, None].expand(2, FRAMES, ENTITIES, INPUTS),
                torch.ones(2, ENTITIES, dtype=torch.bool), None)
        context, target, mask = batch(data, torch.tensor([0, 1]), torch.tensor([0, 7]))
        torch.testing.assert_close(context[:, -1, 0, 0], torch.tensor([CONTEXT - 1., CONTEXT + 6.]))
        torch.testing.assert_close(target[:, :, 0, 0] - context[:, -1:, 0, 0],
                                   torch.tensor(HORIZONS, dtype=torch.float32).expand(2, -1))
        self.assertTrue(bool(mask.all()))

    def test_masked_robots_do_not_change_ball_or_active_robot_predictions(self):
        model = StateForecaster().eval()
        x = torch.randn(1, CONTEXT, ENTITIES, INPUTS)
        mask = torch.arange(ENTITIES)[None, :] < 5
        altered = x.clone()
        altered[:, :, 5:, :] += 15
        with torch.no_grad():
            torch.testing.assert_close(model(x, mask)[:, :, :5], model(altered, mask)[:, :, :5])

    def test_tactical_development_and_live_catalogs_have_disjoint_layouts(self):
        development = list(layouts(40000, 40, 59))
        held_out = list(layouts(50000, 120, 559))
        runs = plan_shard(development, 9, 59)
        self.assertEqual(len(runs), 120)
        self.assertTrue(all(r["split"] == "validation" and r["arm"] == "UNIFORM" for r in runs))
        self.assertTrue({r["block"] for r in runs}.isdisjoint(r["block"] for r in held_out))


if __name__ == "__main__":
    unittest.main()
