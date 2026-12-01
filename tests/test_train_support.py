import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ssl_levjepa.entity_data import FEATURES, MAX_ENTITIES
from ssl_levjepa.experiment import checksum
from ssl_levjepa.support_campaign import ACTIONS, SPLITS
from ssl_levjepa.support_corpus import ACTION_FEATURES, TARGET_PAIRING_FIELDS, verify
from ssl_levjepa.support_learning import HEAD_FIELDS
from ssl_levjepa.support_outcomes import OUTCOME_FIELDS
from ssl_levjepa.train_support import batches, tune_validation_gate


class TrainSupportTest(unittest.TestCase):
    def test_validation_excludes_illegal_actions_from_selection_and_concordance(self):
        predictions = torch.zeros(1, 3, len(HEAD_FIELDS))
        predictions[0, :, HEAD_FIELDS.index("same_pos_shot")] = torch.tensor([.1, .9, .8])
        labels = torch.zeros(1, 3, len(OUTCOME_FIELDS))
        labels[0, 2, OUTCOME_FIELDS.index("same_pos_shot")] = 1.
        gate, _, choices = tune_validation_gate(predictions, labels, torch.tensor([[True, False, True]]))
        self.assertEqual(choices.tolist(), [2])
        self.assertEqual(gate["informative_pairs"], 1)
        self.assertEqual(gate["pairwise_win_rate"], 1.)

    def test_training_split_verifier_does_not_open_locked_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audit = root / "layout_audit.jsonl"
            row = {"layout_id": SPLITS["train"][0], "split": "train", "included": False,
                   "matches": dict.fromkeys(TARGET_PAIRING_FIELDS, True), "eligible_by_action": [False] * len(ACTIONS)}
            audit.write_text(json.dumps(row) + "\n")
            manifest = {"schema": "support-counterfactual-v2", "development_only": False, "features": FEATURES,
                        "actions": ACTIONS, "action_features": ACTION_FEATURES, "outcomes": OUTCOME_FIELDS,
                        "max_entities": MAX_ENTITIES, "ranges": SPLITS, "layout_audit_sha256": checksum(audit),
                        "shards": [{"split": "locked_test", "file": "unavailable.npz", "sha256": ""}]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(verify(root, split_allowlist=("train", "val"))["verified_shards"], 0)
            with self.assertRaises(FileNotFoundError):
                verify(root)

    def test_policy_tuning_rejects_turnover_harm_and_accepts_a_safe_improvement(self):
        predictions = torch.zeros(2, 2, len(HEAD_FIELDS))
        predictions[:, 1, HEAD_FIELDS.index("same_pos_shot")] = .8
        labels = torch.zeros(2, 2, len(OUTCOME_FIELDS))
        labels[:, 1, OUTCOME_FIELDS.index("same_pos_shot")] = 1.
        labels[:, 1, OUTCOME_FIELDS.index("turnover")] = 1.
        gate, _, choices = tune_validation_gate(predictions, labels)
        self.assertTrue(gate["native_only"])
        self.assertEqual(choices.count_nonzero(), 0)
        labels[:, 1, OUTCOME_FIELDS.index("turnover")] = 0.
        gate, _, choices = tune_validation_gate(predictions, labels)
        self.assertFalse(gate["native_only"])
        self.assertEqual(choices.tolist(), [1, 1])
        self.assertEqual(gate["same_possession_shot_gain"], 1.)
        self.assertEqual(gate["turnover_change"], 0.)

    def test_batches_use_shared_context_and_do_not_require_targets_for_inference(self):
        layouts, actions, entities, features = 2, 5, 2, 4
        shared = np.zeros((layouts, actions, 16, entities, features), dtype=np.float16)
        shared[:, 1:] = 900
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            location = root / "shard.npz"
            np.savez(location, layout_id=[23, 24], family_id=[1, 2], history=shared,
                     valid=np.ones((layouts, entities), dtype=bool), opponent=np.ones((layouts, entities), dtype=bool),
                     actions=np.zeros((layouts, actions, 8), dtype=np.float32),
                     controlled=np.ones((layouts, actions), dtype=np.int64),
                     outcomes=np.zeros((layouts, actions, len(OUTCOME_FIELDS)), dtype=np.float32))
            rows = list(batches(root, [{"file": location.name, "layouts": layouts}], 1, torch.device("cpu")))
        self.assertEqual([int(batch[3][0]) for batch in rows], [23, 24])
        self.assertTrue(all(batch[2] is None for batch in rows))
        self.assertTrue(all(batch[0][0].count_nonzero() == 0 for batch in rows))
