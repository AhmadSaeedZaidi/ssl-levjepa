"""Paired counterfactual dataset schema, strict verification, and CMDragons heuristic baseline."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .ac_ejepa import (
    ACTION_DIM,
    JEPA_HORIZONS,
    SUPPORT_ACTIONS,
    mirror_action,
    mirror_state,
)
from .experiment import checksum, write_json
from .state_pretraining import CONTEXT, ENTITIES, INPUTS

SCHEMA_VERSION = "ssl-counterfactual-v1"
FUTURE_TICKS = 50  # 2.5 s at 20 Hz
MIN_CAUSAL_GUARD_NS = 10_000_000  # 10 ms
MIN_STATE_HASH_MATCH_RATE = 0.98
MAX_SINGLE_FAMILY_SHOT_SHARE = 0.35

BALANCED_FAMILIES: tuple[str, ...] = (
    "open_midfield_transition",
    "wing_overload",
    "central_press",
    "set_piece_indirect",
)

OUTCOME_COLUMNS: tuple[str, ...] = (
    "executed",
    "pass_completed",
    "shot_2_5s",
    "same_pos_shot",
    "goal",
    "turnover",
    "defender_disp_m",
    "lane_open_delta_m",
)

VALID_SPLITS: tuple[str, ...] = ("train", "validation", "locked_test", "live_eval")


def encode_support_action(action_name: str, target_dx_m: float = 0.0, target_dy_m: float = 0.0, speed_mps: float = 0.0) -> np.ndarray:
    """Encode a support-run candidate into the canonical ACTION_DIM=8 vector."""
    if action_name not in SUPPORT_ACTIONS:
        raise ValueError(f"Unknown support action: {action_name}")
    vec = np.zeros(ACTION_DIM, dtype=np.float32)
    vec[SUPPORT_ACTIONS.index(action_name)] = 1.0
    vec[len(SUPPORT_ACTIONS) + 0] = float(np.clip(target_dx_m / 4.5, -1.5, 1.5))
    vec[len(SUPPORT_ACTIONS) + 1] = float(np.clip(target_dy_m / 3.0, -1.5, 1.5))
    vec[len(SUPPORT_ACTIONS) + 2] = float(np.clip(speed_mps / 3.5, 0.0, 1.5))
    return vec


def write_counterfactual_shard(
    path: Path,
    *,
    obs_hist: np.ndarray,
    obs_fut: np.ndarray,
    valid_mask: np.ndarray,
    actions: np.ndarray,
    actor_index: np.ndarray,
    outcomes: np.ndarray,
    xg_proxy: np.ndarray,
    layout_id: np.ndarray,
    family_id: np.ndarray,
    state_hash_match: np.ndarray,
    decision_ns: np.ndarray,
    hist_end_ns: np.ndarray,
) -> dict[str, Any]:
    """Atomically write a compressed float16 paired counterfactual shard and return its manifest entry."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obs_hist_f16 = np.asarray(obs_hist, dtype=np.float16)
    obs_fut_f16 = np.asarray(obs_fut, dtype=np.float16)
    mask_b = np.asarray(valid_mask, dtype=bool)
    actions_f32 = np.asarray(actions, dtype=np.float32)
    actor_i64 = np.asarray(actor_index, dtype=np.int64)
    outcomes_f32 = np.asarray(outcomes, dtype=np.float32)
    xg_f32 = np.asarray(xg_proxy, dtype=np.float32)
    layout_i64 = np.asarray(layout_id, dtype=np.int64)
    family_i32 = np.asarray(family_id, dtype=np.int32)
    hash_b = np.asarray(state_hash_match, dtype=bool)
    dec_i64 = np.asarray(decision_ns, dtype=np.int64)
    end_i64 = np.asarray(hist_end_ns, dtype=np.int64)

    n, k = obs_hist_f16.shape[:2]
    if obs_hist_f16.shape != (n, k, CONTEXT, ENTITIES, INPUTS):
        raise ValueError(f"Unexpected obs_hist shape: {obs_hist_f16.shape}")
    if obs_fut_f16.shape[:4] != (n, k, FUTURE_TICKS, ENTITIES) or obs_fut_f16.shape[4] != INPUTS:
        raise ValueError(f"Unexpected obs_fut shape: {obs_fut_f16.shape}")
    if mask_b.shape != (n, k, ENTITIES):
        raise ValueError(f"Unexpected valid_mask shape: {mask_b.shape}")
    if actions_f32.shape != (n, k, ACTION_DIM):
        raise ValueError(f"Unexpected actions shape: {actions_f32.shape}")
    if actor_i64.shape != (n, k):
        raise ValueError(f"Unexpected actor_index shape: {actor_i64.shape}")
    if outcomes_f32.shape != (n, k, len(OUTCOME_COLUMNS)):
        raise ValueError(f"Unexpected outcomes shape: {outcomes_f32.shape}")
    if xg_f32.shape != (n, k):
        raise ValueError(f"Unexpected xg_proxy shape: {xg_f32.shape}")

    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            obs_hist=obs_hist_f16,
            obs_fut=obs_fut_f16,
            valid_mask=mask_b,
            actions=actions_f32,
            actor_index=actor_i64,
            outcomes=outcomes_f32,
            xg_proxy=xg_f32,
            layout_id=layout_i64,
            family_id=family_i32,
            state_hash_match=hash_b,
            decision_ns=dec_i64,
            hist_end_ns=end_i64,
        )
    tmp.replace(path)
    return {
        "file": path.name,
        "layouts": int(n),
        "candidates": int(k),
        "sha256": checksum(path),
    }


def write_manifest(root: Path, shards: list[dict[str, Any]], *, families: tuple[str, ...] = BALANCED_FAMILIES) -> Path:
    """Write versioned corpus manifest with explicit split metadata and checksums."""
    manifest = {
        "schema": SCHEMA_VERSION,
        "context_frames": CONTEXT,
        "future_ticks": FUTURE_TICKS,
        "entities": ENTITIES,
        "input_dim": INPUTS,
        "action_dim": ACTION_DIM,
        "support_actions": list(SUPPORT_ACTIONS),
        "outcome_columns": list(OUTCOME_COLUMNS),
        "families": list(families),
        "shards": shards,
    }
    target = Path(root) / "manifest.json"
    write_json(target, manifest)
    return target


def verify_counterfactual_corpus(
    root: Path,
    *,
    min_hash_match: float = MIN_STATE_HASH_MATCH_RATE,
    max_family_shot_share: float = MAX_SINGLE_FAMILY_SHOT_SHARE,
    min_shots_for_balance_check: int = 20,
) -> dict[str, Any]:
    """Strictly audit a paired counterfactual corpus before training.

    Raises ValueError on checksum mismatch, NaNs/Infs, causality violations (<10 ms guard),
    pre-trigger state hash drift, split layout_id leakage, or single-family shot dominance.
    """
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema: {manifest.get('schema')}")

    seen_layouts_by_split: dict[str, set[int]] = {split: set() for split in VALID_SPLITS}
    total_layouts = 0
    matched_layouts = 0
    shots_by_family: Counter[int] = Counter()
    total_shots = 0

    for entry in manifest["shards"]:
        split = entry.get("split")
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r} for shard {entry.get('file')}")
        shard_path = root / entry["file"]
        if not shard_path.exists():
            raise ValueError(f"Missing shard file: {shard_path}")
        if checksum(shard_path) != entry["sha256"]:
            raise ValueError(f"Checksum mismatch for shard {entry['file']}")

        with np.load(shard_path) as data:
            for key in ("obs_hist", "obs_fut", "actions", "outcomes", "xg_proxy"):
                arr = data[key]
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite values detected in {entry['file']}:{key}")

            # Causality check: latest history timestamp must precede decision_ns by >= 10 ms.
            guard = data["decision_ns"] - data["hist_end_ns"]
            if np.any(guard < MIN_CAUSAL_GUARD_NS):
                min_ms = float(guard.min()) / 1e6
                raise ValueError(f"Causality violation in {entry['file']}: min guard {min_ms:.2f} ms < 10.0 ms")

            layouts = [int(x) for x in data["layout_id"].tolist()]
            if len(layouts) != len(set(layouts)):
                raise ValueError(f"Duplicate layout_id inside shard {entry['file']}")
            seen_layouts_by_split[split].update(layouts)

            hash_ok = data["state_hash_match"].astype(bool)
            total_layouts += int(len(hash_ok))
            matched_layouts += int(hash_ok.sum())

            shot_counts = data["outcomes"][..., 2].sum(axis=1)  # shot_2_5s per layout
            for fam, shots in zip(data["family_id"].tolist(), shot_counts.tolist(), strict=True):
                shots_by_family[int(fam)] += int(shots)
                total_shots += int(shots)

    # Disjoint layout_id check across all splits.
    split_names = list(seen_layouts_by_split)
    for i, left in enumerate(split_names):
        for right in split_names[i + 1:]:
            overlap = seen_layouts_by_split[left] & seen_layouts_by_split[right]
            if overlap:
                raise ValueError(f"Layout ID leakage between {left} and {right}: {len(overlap)} shared layouts")

    if total_layouts == 0:
        raise ValueError("Corpus contains zero layouts")

    hash_match_rate = matched_layouts / total_layouts
    if hash_match_rate < min_hash_match:
        raise ValueError(
            f"Pre-trigger state hash match rate {hash_match_rate:.4f} < required {min_hash_match:.4f}"
        )

    family_shot_shares: dict[int, float] = {}
    if total_shots >= min_shots_for_balance_check:
        for fam, count in shots_by_family.items():
            share = count / total_shots
            family_shot_shares[fam] = share
            if share > max_family_shot_share:
                raise ValueError(
                    f"Scenario family {fam} accounts for {share:.1%} of shots (> {max_family_shot_share:.0%} limit)"
                )

    return {
        "schema": SCHEMA_VERSION,
        "shards": len(manifest["shards"]),
        "total_layouts": total_layouts,
        "state_hash_match_rate": hash_match_rate,
        "total_shots": total_shots,
        "family_shot_shares": family_shot_shares,
        "layouts_per_split": {k: len(v) for k, v in seen_layouts_by_split.items() if v},
    }


class CounterfactualDataset(Dataset):
    """In-memory paired counterfactual dataset with optional y -> -y pitch mirror augmentation."""

    def __init__(self, root: Path, split: str, *, mirror_prob: float = 0.0, horizons: tuple[int, ...] = JEPA_HORIZONS):
        self.root = Path(root)
        self.split = split
        self.mirror_prob = mirror_prob
        self.horizons = horizons
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        shard_entries = [row for row in manifest["shards"] if row["split"] == split]
        if not shard_entries:
            raise ValueError(f"No shards found for split {split!r} in {root}")

        obs_hist, obs_fut, valid_mask, actions, actor_index, outcomes, xg_proxy = [], [], [], [], [], [], []
        for entry in shard_entries:
            with np.load(self.root / entry["file"]) as data:
                obs_hist.append(data["obs_hist"])
                # Slice only the needed horizon windows to keep RAM compact.
                obs_fut.append(data["obs_fut"])
                valid_mask.append(data["valid_mask"])
                actions.append(data["actions"])
                actor_index.append(data["actor_index"])
                outcomes.append(data["outcomes"])
                xg_proxy.append(data["xg_proxy"])

        self.obs_hist = torch.from_numpy(np.concatenate(obs_hist, axis=0))      # (N, K, T_h, E, F) fp16
        self.obs_fut = torch.from_numpy(np.concatenate(obs_fut, axis=0))        # (N, K, T_f, E, F) fp16
        self.valid_mask = torch.from_numpy(np.concatenate(valid_mask, axis=0))  # (N, K, E) bool
        self.actions = torch.from_numpy(np.concatenate(actions, axis=0))        # (N, K, Da) fp32
        self.actor_index = torch.from_numpy(np.concatenate(actor_index, axis=0))# (N, K) int64
        self.outcomes = torch.from_numpy(np.concatenate(outcomes, axis=0))      # (N, K, 8) fp32
        self.xg_proxy = torch.from_numpy(np.concatenate(xg_proxy, axis=0))      # (N, K) fp32

    def __len__(self) -> int:
        return int(self.obs_hist.shape[0])

    def _future_windows(self, hist: torch.Tensor, fut: torch.Tensor) -> torch.Tensor:
        """Build 16-tick causal windows ending at each JEPA horizon delta (H, K, 16, E, F) -> (K, H, 16, E, F)."""
        full = torch.cat((hist, fut), dim=1)  # (K, 16 + 50, E, F)
        windows = [full[:, delta:delta + CONTEXT] for delta in self.horizons]
        return torch.stack(windows, dim=1)    # (K, H, 16, E, F)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        hist = self.obs_hist[idx].float()
        fut = self.obs_fut[idx].float()
        act = self.actions[idx].float()
        if self.mirror_prob > 0.0 and torch.rand(()).item() < self.mirror_prob:
            hist = mirror_state(hist)
            fut = mirror_state(fut)
            act = mirror_action(act)
        fut_windows = self._future_windows(hist, fut)
        return {
            "obs_hist": hist,
            "obs_fut_windows": fut_windows,
            "valid_mask": self.valid_mask[idx],
            "actions": act,
            "actor_index": self.actor_index[idx],
            "outcomes": self.outcomes[idx],
            "xg_proxy": self.xg_proxy[idx],
        }


def cmdragons_heuristic_policy(
    state_last_tick: np.ndarray,
    valid_mask: np.ndarray,
    actor_slot: int,
    candidate_actions: np.ndarray,
) -> int:
    """Strong non-learned CMDragons-inspired Coerce-and-Attack heuristic baseline.

    Evaluates each candidate support run by whether the target point:
      1. Increases separation from the nearest opponent defender,
      2. Moves into an attacking lane ahead of the ball, and
      3. Preserves safe clearance (> 0.25 normalized ~1.1 m) from the ball carrier.
    Returns index 0 (native) if no candidate improves upon native by a clear margin.
    """
    ball_xy = state_last_tick[0, :2]
    actor_xy = state_last_tick[actor_slot, :2]
    is_opp = (state_last_tick[:, 9] < -0.5) & valid_mask
    is_opp[0] = False
    opp_xy = state_last_tick[is_opp, :2]

    def score_point(pt: np.ndarray) -> float:
        opp_dist = float(np.min(np.linalg.norm(opp_xy - pt[None, :], axis=1))) if len(opp_xy) else 1.0
        ball_dist = float(np.linalg.norm(pt - ball_xy))
        clearance_penalty = -2.0 if ball_dist < 0.25 else 0.0
        forward_bonus = 0.35 * float(pt[0] - ball_xy[0])
        return opp_dist + forward_bonus + clearance_penalty

    scores = []
    for k in range(len(candidate_actions)):
        if k == 0:
            scores.append(score_point(actor_xy))
        else:
            offset = candidate_actions[k, len(SUPPORT_ACTIONS):len(SUPPORT_ACTIONS) + 2]
            target_pt = np.clip(actor_xy + offset, -0.95, 0.95)
            scores.append(score_point(target_pt))
    best = int(np.argmax(scores))
    return best if (best != 0 and scores[best] - scores[0] >= 0.12) else 0
