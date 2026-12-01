import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from ssl_levjepa.support_campaign import SPLITS
from ssl_levjepa.support_controls import select_corpus, select_validation
from ssl_levjepa.support_outcomes import OUTCOME_FIELDS


class FixedSupportControlTests(unittest.TestCase):
    def fixture(self):
        return np.zeros((4, 5, len(OUTCOME_FIELDS))), np.arange(110000, 110004), np.arange(4)

    def test_strong_decoy_is_not_replaced_by_weaker_safe_control(self):
        values, layouts, families = self.fixture()
        shot, risk = (OUTCOME_FIELDS.index(name) for name in ("same_pos_shot", "turnover"))
        values[:2, 0, shot] = 1.
        values[:, 1, shot] = 1.
        values[:, 1, risk] = 1.
        values[:3, 4, shot] = 1.
        result = select_validation(values, layouts, families)
        self.assertEqual(result["selected_fixed_action"], 1)
        self.assertEqual(result["safe_native_inclusive_action"], 4)
        self.assertEqual(result["family_counts"], dict.fromkeys(result["family_counts"], 1))

    def test_native_wins_safe_ties_and_forced_decoy_can_be_inferior(self):
        values, layouts, families = self.fixture()
        values[:, 0, OUTCOME_FIELDS.index("same_pos_shot")] = 1.
        result = select_validation(values, layouts, families)
        self.assertEqual(result["selected_fixed_action"], 1)
        self.assertEqual(result["safe_native_inclusive_action"], 0)

    def test_training_locked_live_duplicate_and_nonfinite_labels_rejected(self):
        values, layouts, families = self.fixture()
        for invalid in (100000, 112000, 120000, 110001):
            altered = layouts.copy()
            altered[0] = invalid
            with self.assertRaises(ValueError):
                select_validation(values, altered, families)
        values[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            select_validation(values, layouts, families)

    def test_selector_opens_only_validation_shards(self):
        values, layouts, families = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "validation.npz", outcomes=values, layout_id=layouts, family_id=families)
            manifest = {"development_only": False, "ranges": SPLITS, "layout_audit_sha256": "fixture",
                        "shards": [{"split": "train", "file": "unread_train.npz"},
                                   {"split": "val", "file": "validation.npz"},
                                   {"split": "locked_test", "file": "unread_locked.npz"}]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            # Verification is independently exercised by corpus tests. This checks
            # which split the selector requests and that its own reader stays isolated.
            with patch("ssl_levjepa.support_controls.verify", return_value={"pairing_qualified": True}) as verify:
                result = select_corpus(root, root / "selected.json")
            verify.assert_called_once_with(root, split_allowlist={"val"})
            self.assertEqual(result["verified_splits"], ["val"])
            self.assertEqual(len(result["validation_shards"]), 1)
            self.assertEqual(result["selected_fixed_action"], 1)
