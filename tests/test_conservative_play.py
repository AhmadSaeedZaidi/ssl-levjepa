import unittest

import torch

from ssl_levjepa.conservative_campaign import schedule_round, verify_hold
from ssl_levjepa.play_data import CONSERVATIVE_REWARD_WEIGHTS, scoreboard_deltas
from ssl_levjepa.play_learning import conservative_penalty, gated_play


class ConservativePlayTest(unittest.TestCase):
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
