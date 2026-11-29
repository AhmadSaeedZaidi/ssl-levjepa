import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ssl_levjepa.ac_ejepa import ACTION_DIM, SUPPORT_ACTIONS
from ssl_levjepa.counterfactual_data import (
    BALANCED_FAMILIES,
    CounterfactualDataset,
    FUTURE_TICKS,
    OUTCOME_COLUMNS,
    cmdragons_heuristic_policy,
    encode_support_action,
    verify_counterfactual_corpus,
    write_counterfactual_shard,
    write_manifest,
)
from ssl_levjepa.state_pretraining import CONTEXT, ENTITIES, INPUTS


def _make_shard_kwargs(
    n: int = 8,
    k: int = len(SUPPORT_ACTIONS),
    first_layout: int = 1000,
    hash_match: bool = True,
    causal_guard_ns: int = 15_000_000,
    single_family: bool = False,
) -> dict:
    rng = np.random.default_rng(first_layout)
    obs_hist = rng.normal(0.0, 0.2, size=(n, k, CONTEXT, ENTITIES, INPUTS)).astype(np.float16)
    obs_fut = rng.normal(0.0, 0.2, size=(n, k, FUTURE_TICKS, ENTITIES, INPUTS)).astype(np.float16)
    obs_hist[..., 1:7, 9] = 1.0
    obs_hist[..., 7:, 9] = -1.0
    valid_mask = np.ones((n, k, ENTITIES), dtype=bool)
    actions = np.zeros((n, k, ACTION_DIM), dtype=np.float32)
    for idx, name in enumerate(SUPPORT_ACTIONS):
        actions[:, idx, :] = encode_support_action(name, 0.5 * idx, -0.3 * idx, 1.5)
    actor_index = np.full((n, k), 2, dtype=np.int64)
    outcomes = np.zeros((n, k, len(OUTCOME_COLUMNS)), dtype=np.float32)
    outcomes[..., 0] = 1.0
    outcomes[..., 2] = 1.0  # shot_2_5s across layouts
    xg_proxy = rng.uniform(0.0, 0.4, size=(n, k)).astype(np.float32)
    layout_id = np.arange(first_layout, first_layout + n, dtype=np.int64)
    family_id = np.zeros(n, dtype=np.int32) if single_family else (np.arange(n, dtype=np.int32) % len(BALANCED_FAMILIES))
    state_hash_match = np.full(n, hash_match, dtype=bool)
    decision_ns = np.full(n, 1_000_000_000, dtype=np.int64)
    hist_end_ns = decision_ns - causal_guard_ns
    return dict(
        obs_hist=obs_hist,
        obs_fut=obs_fut,
        valid_mask=valid_mask,
        actions=actions,
        actor_index=actor_index,
        outcomes=outcomes,
        xg_proxy=xg_proxy,
        layout_id=layout_id,
        family_id=family_id,
        state_hash_match=state_hash_match,
        decision_ns=decision_ns,
        hist_end_ns=hist_end_ns,
    )


class CounterfactualDataTests(unittest.TestCase):
    def test_valid_corpus_passes_verify_and_loads_in_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e_tr = {**write_counterfactual_shard(root / "train_0.npz", **_make_shard_kwargs(8, first_layout=100)), "split": "train"}
            e_va = {**write_counterfactual_shard(root / "val_0.npz", **_make_shard_kwargs(8, first_layout=200)), "split": "validation"}
            write_manifest(root, [e_tr, e_va])

            report = verify_counterfactual_corpus(root)
            self.assertEqual(report["total_layouts"], 16)
            self.assertEqual(report["state_hash_match_rate"], 1.0)
            self.assertEqual(report["layouts_per_split"], {"train": 8, "validation": 8})

            ds = CounterfactualDataset(root, "train", mirror_prob=1.0)
            self.assertEqual(len(ds), 8)
            sample = ds[0]
            self.assertEqual(sample["obs_hist"].shape, (len(SUPPORT_ACTIONS), CONTEXT, ENTITIES, INPUTS))
            self.assertEqual(sample["obs_fut_windows"].shape, (len(SUPPORT_ACTIONS), 3, CONTEXT, ENTITIES, INPUTS))

    def test_verify_rejects_causality_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = {**write_counterfactual_shard(root / "s0.npz", **_make_shard_kwargs(8, causal_guard_ns=5_000_000)), "split": "train"}
            write_manifest(root, [entry])
            with self.assertRaisesRegex(ValueError, "Causality violation"):
                verify_counterfactual_corpus(root)

    def test_verify_rejects_state_hash_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = {**write_counterfactual_shard(root / "s0.npz", **_make_shard_kwargs(8, hash_match=False)), "split": "train"}
            write_manifest(root, [entry])
            with self.assertRaisesRegex(ValueError, "state hash match rate"):
                verify_counterfactual_corpus(root)

    def test_verify_rejects_split_layout_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e_tr = {**write_counterfactual_shard(root / "train.npz", **_make_shard_kwargs(8, first_layout=500)), "split": "train"}
            e_va = {**write_counterfactual_shard(root / "val.npz", **_make_shard_kwargs(8, first_layout=504)), "split": "validation"}
            write_manifest(root, [e_tr, e_va])
            with self.assertRaisesRegex(ValueError, "Layout ID leakage"):
                verify_counterfactual_corpus(root)

    def test_verify_rejects_single_family_shot_dominance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = {**write_counterfactual_shard(root / "s0.npz", **_make_shard_kwargs(8, single_family=True)), "split": "train"}
            write_manifest(root, [entry])
            with self.assertRaisesRegex(ValueError, "accounts for"):
                verify_counterfactual_corpus(root)

    def test_verify_rejects_checksum_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = {**write_counterfactual_shard(root / "s0.npz", **_make_shard_kwargs(8)), "split": "train"}
            entry["sha256"] = "0" * 64
            write_manifest(root, [entry])
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verify_counterfactual_corpus(root)

    def test_cmdragons_heuristic_picks_open_forward_support_run(self):
        state = np.zeros((ENTITIES, INPUTS), dtype=np.float32)
        state[0, :2] = [0.0, 0.0]    # ball at center
        state[2, :2] = [0.2, 0.0]    # controlled support robot
        state[2, 9] = 1.0
        state[7, :2] = [0.25, 0.02]  # tight defender right on support robot
        state[7, 9] = -1.0
        mask = np.zeros(ENTITIES, dtype=bool)
        mask[[0, 2, 7]] = True

        candidates = np.stack([
            encode_support_action("native", 0.0, 0.0, 0.0),
            encode_support_action("stretch_wide", 0.0, 2.0, 2.0),
            encode_support_action("cut_behind_defender", 2.0, 1.5, 2.5),
        ])
        choice = cmdragons_heuristic_policy(state, mask, actor_slot=2, candidate_actions=candidates)
        self.assertEqual(choice, 2)


if __name__ == "__main__":
    unittest.main()
