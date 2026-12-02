import unittest

import numpy as np
import torch

from ssl_levjepa.entity_data import MAX_ENTITIES, PERIOD_NS, canonical_play_history, mirror_batch
from ssl_levjepa.play_learning import INVALID_Q, PlayValue
from ssl_levjepa.play_campaign import exploration_plan
from ssl_levjepa.play_data import running_intervals
from ssl_levjepa.play_evaluation import fixed_schedule, live_schedule
from ssl_levjepa.train_play import multistep


ROSTERS = ((9., 6., 6, 6), (9., 6., 6, 5), (9., 6., 5, 6), (12., 9., 8, 8),
           (12., 9., 11, 11), (12., 9., 10, 11), (12., 9., 11, 10))


def fixture(length, width, blue, yellow, mirror=1):
    roster = [(team, index) for team, count in (("BLUE", blue), ("YELLOW", yellow)) for index in range(count)]
    frames = []
    for tick in range(16):
        ball = [tick * .025, mirror * .1, 0, .5, mirror * .02, 0]
        robots = [[.12 * index, mirror * (.10 + index * .02), mirror * .7,
                   (index + tick) * .05, mirror * tick * .01, mirror * .03, index % 2]
                  for index in range(len(roster))]
        frames.append((tick * PERIOD_NS, ball, robots))
    return {"field_size_m": (length, width), "roster": roster, "frames": frames}


class PlaySelectorTests(unittest.TestCase):
    def test_arena_scale_and_exact_lateral_reflection_for_all_rosters(self):
        for length, width, blue, yellow in ROSTERS:
            for sign, team in ((1, "BLUE"), (-1, "YELLOW")):
                with self.subTest(length=length, width=width, roster=(blue, yellow), team=team):
                    state, mask, timestamps = canonical_play_history(fixture(length, width, blue, yellow), sign, team)
                    reflected, reflected_mask, _ = canonical_play_history(
                        fixture(length, width, blue, yellow, mirror=-1), sign, team)
                    self.assertEqual(state.shape, (16, MAX_ENTITIES, 26))
                    self.assertEqual(mask.sum(), blue + yellow + 1)
                    np.testing.assert_array_equal(mask, reflected_mask)
                    np.testing.assert_array_equal(np.diff(timestamps), PERIOD_NS)
                    np.testing.assert_array_equal(state[:, mask, 24], np.full((16, mask.sum()), length / 12, np.float32))
                    np.testing.assert_array_equal(state[:, mask, 25], np.full((16, mask.sum()), width / 9, np.float32))
                    self.assertFalse(state[:, ~mask].any())
                    history = torch.from_numpy(state[None])
                    augmented, _ = mirror_batch(history, history[:, None], torch.tensor([True]))
                    np.testing.assert_array_equal(reflected, augmented[0].numpy())

    def test_masked_padding_cannot_change_either_output(self):
        torch.manual_seed(11)
        states, masks = zip(*(canonical_play_history(fixture(*config), 1, "BLUE")[:2] for config in ROSTERS))
        clean, valid = torch.from_numpy(np.stack(states)), torch.from_numpy(np.stack(masks))
        dirty = clean.masked_fill(~valid[:, None, :, None], 10_000.)
        legal = torch.ones((len(ROSTERS), 6), dtype=torch.bool)
        legal[:, 4] = False
        for raw in (False, True):
            model = PlayValue(raw=raw).eval()
            with torch.inference_mode():
                q, next_state = model(clean, valid, legal)
                other_q, other_next = model(dirty, valid, legal)
            torch.testing.assert_close(q, other_q, rtol=0, atol=0)
            torch.testing.assert_close(next_state, other_next, rtol=0, atol=0)
            self.assertTrue(torch.all(q[:, 4] == INVALID_Q))

    def test_three_step_returns_stop_at_terminal(self):
        reward = np.asarray([1, 2, 3, 4], dtype=np.float32)
        done = np.asarray([False, False, False, True])
        returns, discount, bootstrap = multistep(reward, done, gamma=.5)
        np.testing.assert_array_equal(returns, [2.75, 4.5, 5, 4])
        np.testing.assert_array_equal(discount, [.125, 0, 0, 0])
        np.testing.assert_array_equal(bootstrap, [3, 4, 4, 4])

    def test_referee_stoppage_separates_possession_intervals(self):
        ticks = [{"timestamp_ns": i * 10_000_000, "running": status}
                 for i, status in enumerate((False, True, True, False, True, True))]
        self.assertEqual(list(running_intervals(ticks).values()), [-1, 0, 0, -1, 1, 1])

    def test_registered_captures_keep_session_and_episode_splits_disjoint(self):
        plans = [list(exploration_plan()), list(fixed_schedule()), list(live_schedule(1))]
        seen = set()
        for plan in plans:
            for job in plan:
                assigned = set(range(job["first"], job["first"] + job["episodes"]))
                self.assertFalse(seen & assigned)
                seen.update(assigned)
        self.assertEqual(sum(job["episodes"] for job in plans[-1]), 360)
