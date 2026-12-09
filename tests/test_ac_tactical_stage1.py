import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ssl_levjepa.ac_ejepa import ARCHITECTURE_PRESETS, CONTEXT
from ssl_levjepa.ac_tactical_stage1 import (ActionConditionedPlayJEPA, HORIZONS, TACTICAL_CHANNELS,
                                            ac_tactical_loss, load_ac_transitions, mirror_ac_batch)
from ssl_levjepa.conservative_live import live_schedule as issue17_live_schedule
from ssl_levjepa.entity_data import PLAY_FEATURES
from ssl_levjepa.experiment import checksum, write_json
from ssl_levjepa.play_data import CONSERVATIVE_REWARD_WEIGHTS
from ssl_levjepa.play_learning import PlayValue, load_stage1
from ssl_levjepa.tactical_live_eval import live_schedule as issue19_live_schedule


def synthetic_ac_batch(batch=4, entities=23, seed=11):
    rng = torch.Generator().manual_seed(seed)
    history = torch.randn(batch, CONTEXT, entities, len(PLAY_FEATURES), generator=rng) * .25
    history[..., 18:21] = 0.
    history[:, :, 0, 18] = 1.
    history[:, :, 1:7, 19] = 1.
    history[:, :, 7:13, 20] = 1.
    valid = torch.zeros(batch, entities, dtype=torch.bool)
    valid[:, :13] = True
    future_windows = torch.randn(batch, len(HORIZONS), CONTEXT, entities, len(PLAY_FEATURES), generator=rng) * .25
    action = torch.tensor([0, 1, 2, 3][:batch], dtype=torch.long)
    dense_targets = torch.randn(batch, TACTICAL_CHANNELS, generator=rng) * .1
    return history, future_windows, valid, action, dense_targets


class ACTacticalStage1Test(unittest.TestCase):
    def test_action_conditioned_loader_rejects_repeated_episode_across_splits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fields = list(CONSERVATIVE_REWARD_WEIGHTS)
            shards = []
            for split, episode in (("train", 100), ("validation", 101)):
                path = root / f"{split}.npz"
                np.savez(path, episode_id=[episode], history=np.zeros((1, 31, 1, len(PLAY_FEATURES))),
                         valid=np.ones((1, 31, 1), dtype=bool), action=np.zeros((1, 30), dtype=np.int64),
                         reward_terms=np.zeros((1, 30, len(fields))))
                shards.append({"name": split, "split": split, "division": "DIV_A", "file": path.name,
                               "episode_ids": [episode], "sha256": checksum(path)})
            manifest = {"schema": "play-transitions-v2", "reward_term_fields": fields, "shards": shards}
            write_json(root / "manifest.json", manifest)
            splits, _ = load_ac_transitions(root, torch.device("cpu"))
            self.assertEqual(len(splits["validation"]["history"]), 1)
            shards[1]["episode_ids"] = [100]
            write_json(root / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "Invalid action-conditioned training shard validation"):
                load_ac_transitions(root, torch.device("cpu"))

    def test_forward_targets_loss_and_ema_update(self):
        torch.manual_seed(11)
        model = ActionConditionedPlayJEPA().train()
        history, future_windows, valid, action, dense_targets = synthetic_ac_batch(batch=4)
        pred, entities, scene, fut_tac, cur_tac = model(history, valid, action)
        self.assertEqual(pred.shape, (4, len(HORIZONS), 23, 96))
        self.assertEqual(entities.shape, (4, 23, 96))
        self.assertEqual(scene.shape, (4, 96))
        self.assertEqual(fut_tac.shape, (4, TACTICAL_CHANNELS))
        self.assertEqual(cur_tac.shape, (4, TACTICAL_CHANNELS))

        targets = model.targets(future_windows, valid)
        self.assertEqual(targets.shape, (4, len(HORIZONS), 23, 96))
        self.assertFalse(targets.requires_grad)

        loss, terms = ac_tactical_loss(model, pred, targets, entities, scene, future_windows, valid,
                                       fut_tac, cur_tac, dense_targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(terms), {"latent", "variance", "covariance", "kinematic", "tactical"})
        self.assertTrue(all(torch.isfinite(value) for value in terms.values()))

        before = [param.detach().clone() for param in model.target_encoder.parameters()]
        loss.backward()
        for param in model.target_encoder.parameters():
            self.assertIsNone(param.grad)
        with torch.no_grad():
            for param in model.encoder.parameters():
                if param.grad is not None:
                    param.add_(-0.1 * param.grad)
        for target_p, prev in zip(model.target_encoder.parameters(), before, strict=True):
            torch.testing.assert_close(target_p, prev)
        model.update_target(.9)
        changed = any(not torch.equal(target_p, prev)
                      for target_p, prev in zip(model.target_encoder.parameters(), before, strict=True))
        self.assertTrue(changed)

    def test_action_conditioning_changes_predicted_latents_and_tactical_heads(self):
        torch.manual_seed(29)
        model = ActionConditionedPlayJEPA().eval()
        history, _, valid, _, _ = synthetic_ac_batch(batch=2)
        pred0, ent0, _, ft0, ct0 = model(history, valid, torch.zeros(2, dtype=torch.long))
        pred2, ent2, _, ft2, ct2 = model(history, valid, torch.full((2,), 2, dtype=torch.long))
        torch.testing.assert_close(ent0, ent2)
        self.assertGreater((pred0 - pred2).abs().max().item(), 1e-4)
        self.assertGreater((ft0 - ft2).abs().max().item(), 1e-4)
        self.assertGreater((ct0 - ct2).abs().max().item(), 1e-4)

    def test_mirror_ac_batch_flips_wings_consistently(self):
        history, future_windows, _, _, _ = synthetic_ac_batch(batch=4)
        action = torch.tensor([0, 2, 3, 4], dtype=torch.long)  # native, left_overload, right_overload, press_shoot
        reflection = torch.tensor([False, True, True, True])
        mh, mf, ma = mirror_ac_batch(history, future_windows, action, reflection)
        self.assertEqual(ma.tolist(), [0, 3, 2, 4])
        torch.testing.assert_close(mh[0], history[0])
        torch.testing.assert_close(mh[1, :, :, 1], -history[1, :, :, 1])
        torch.testing.assert_close(mf[2, :, :, :, 1], -future_windows[2, :, :, :, 1])

    def test_load_stage1_loads_ac_tactical_checkpoint_strictly(self):
        torch.manual_seed(47)
        model = ActionConditionedPlayJEPA().eval()
        history, _, valid, _, _ = synthetic_ac_batch(batch=2)
        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "epoch_060.pt"
            torch.save({
                "model": model.state_dict(),
                "features": list(PLAY_FEATURES),
                "seed": 47,
                "epoch": 60,
                "architecture": ARCHITECTURE_PRESETS["compact"],
                "stage1_type": "ac_tactical_play_jepa",
            }, ckpt)
            backbone = PlayValue(structured_pool=True, decoupled_heads=True).backbone.eval()
            load_stage1(backbone, ckpt, 47)
            ent_expected, scene_expected = model.encoder(history, valid)
            ent_actual, scene_actual = backbone(history, valid)
            torch.testing.assert_close(ent_actual, ent_expected)
            torch.testing.assert_close(scene_actual, scene_expected)

    def test_stage19d_live_schedule_is_complete_and_disjoint_from_issue17(self):
        jobs19 = list(issue19_live_schedule())
        jobs17 = list(issue17_live_schedule(0))
        self.assertEqual(len(jobs19), 288)
        ep19 = {row["first"] + offset for row in jobs19 for offset in range(row["episodes"])}
        ep17 = {row["first"] + offset for row in jobs17 for offset in range(row["episodes"])}
        lay19 = {row["layout_first"] + offset for row in jobs19 for offset in range(row["episodes"])}
        lay17 = {row["layout_first"] + offset for row in jobs17 for offset in range(row["episodes"])}
        self.assertEqual(len(ep19), 2880)
        self.assertTrue(ep19.isdisjoint(ep17))
        self.assertTrue(lay19.isdisjoint(lay17))
