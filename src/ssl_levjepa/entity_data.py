"""Pack archived 20 Hz Sumatra episodes for state-only Entity-JEPA."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np

from .ac_ejepa import CONTEXT, HORIZONS_MS
from .experiment import checksum, write_json

PERIOD_NS = 50_000_000
HORIZON_TICKS = tuple(ms // 50 for ms in HORIZONS_MS)
MAX_ENTITIES = 23
FEATURES = (
    "x_field", "y_field", "height_m", "vx_mps", "vy_mps", "vz_mps", "speed_xy_mps",
    "ax_mps2", "ay_mps2", "heading_cos", "heading_sin", "angular_velocity_radps",
    "ball_dx_m", "ball_dy_m", "ball_distance_m", "goal_distance_m",
    "goal_bearing_cos", "goal_bearing_sin", "is_ball", "is_ally", "is_enemy",
    "ball_contact", "contact_known", "acceleration_known",
)
PLAY_FEATURES = (*FEATURES, "field_length_over_12m", "field_width_over_9m")
MIRROR_COLUMNS = tuple(FEATURES.index(name) for name in (
    "y_field", "vy_mps", "ay_mps2", "heading_sin", "angular_velocity_radps",
    "ball_dy_m", "goal_bearing_sin",
))


def canonical_episode(episode, attack_sign, attacking_team, *, minimum_frames=CONTEXT + max(HORIZON_TICKS)):
    """Canonicalize an episode with explicit team side and source field dimensions."""
    roster = [tuple(item) for item in episode["roster"]]
    if (not roster or len(roster) >= MAX_ENTITIES or len(set(roster)) != len(roster)
            or attacking_team not in {"BLUE", "YELLOW"} or attack_sign not in {-1, 1}
            or any(team not in {"BLUE", "YELLOW"} for team, _ in roster)):
        raise ValueError("Invalid roster or attacking side")
    half_field = np.asarray(episode["field_size_m"], dtype=np.float32) / 2
    if half_field.shape != (2,) or not np.all(np.isfinite(half_field) & (half_field > 0)):
        raise ValueError("Invalid field geometry")
    frames = episode["frames"]
    timestamps = np.asarray([frame[0] for frame in frames], dtype=np.int64)
    if len(frames) < minimum_frames or not np.all(np.diff(timestamps) == PERIOD_NS):
        raise ValueError("Episode needs contiguous real 20 Hz frames")
    ball = np.asarray([frame[1] for frame in frames], dtype=np.float32)
    robots = np.asarray([frame[2] for frame in frames], dtype=np.float32)
    if ball.shape != (len(frames), 6) or robots.shape != (len(frames), len(roster), 7):
        raise ValueError("Unexpected ball or robot state schema")
    if not np.isfinite(ball).all() or not np.isfinite(robots).all():
        raise ValueError("Nonfinite source state")
    if not np.isin(robots[..., 6], [-1, 0, 1]).all():
        raise ValueError("Expected binary or explicitly unknown source ball contact")
    entity_count = 1 + len(roster)
    state = np.zeros((len(frames), MAX_ENTITIES, len(FEATURES)), dtype=np.float32)
    values = state[:, :entity_count]
    values[:, 0, :6] = ball
    values[:, 1:, :2] = robots[..., :2]
    values[:, 1:, 3:5] = robots[..., 3:5]
    values[..., :2] *= attack_sign
    values[..., 3:5] *= attack_sign
    values[..., 6] = np.linalg.norm(values[..., 3:5], axis=-1)
    values[1:, :, 7:9] = np.diff(values[..., 3:5], axis=0) / .05
    values[1:, :, 23] = 1
    values[:, 1:, 9] = attack_sign * np.cos(robots[..., 2])
    values[:, 1:, 10] = attack_sign * np.sin(robots[..., 2])
    values[:, 1:, 11] = robots[..., 5]
    values[..., 12:14] = values[:, :1, :2] - values[..., :2]
    values[..., 14] = np.linalg.norm(values[..., 12:14], axis=-1)
    goal_delta = np.array([half_field[0], 0.], dtype=np.float32) - values[..., :2]
    values[..., 15] = np.linalg.norm(goal_delta, axis=-1)
    values[..., 16:18] = goal_delta / np.maximum(values[..., 15:16], 1e-6)
    values[:, 0, 18] = 1
    ally = np.asarray([team == attacking_team for team, _ in roster])
    values[:, 1:, 19] = ally
    values[:, 1:, 20] = ~ally
    values[:, 1:, 21] = robots[..., 6] == 1
    values[:, 1:, 22] = robots[..., 6] >= 0
    values[..., :2] /= half_field
    if not np.isfinite(state).all() or np.abs(state).max() > np.finfo(np.float16).max:
        raise ValueError("State is not representable as finite float16")
    valid = np.arange(MAX_ENTITIES) < entity_count
    return state.astype(np.float16), valid, timestamps


def canonical_play_history(episode, attack_sign, attacking_team):
    """Extend the archived feature prefix with the live play selector's arena scales."""
    if len(episode["frames"]) != CONTEXT:
        raise ValueError("A play choice needs exactly sixteen 20 Hz observations")
    return canonical_play_episode(episode, attack_sign, attacking_team, minimum_frames=CONTEXT)


def canonical_play_episode(episode, attack_sign, attacking_team, *, minimum_frames=CONTEXT + max(HORIZON_TICKS)):
    base, valid, timestamps = canonical_episode(episode, attack_sign, attacking_team, minimum_frames=minimum_frames)
    state = np.zeros((*base.shape[:-1], len(PLAY_FEATURES)), dtype=np.float32)
    state[..., :len(FEATURES)] = base
    state[:, valid, len(FEATURES):] = np.asarray(episode["field_size_m"], dtype=np.float32) / (12., 9.)
    return state, valid, timestamps


def paired_windows(state, start):
    """Target windows end at the requested offsets from the last context observation."""
    end = start + CONTEXT
    if start < 0 or end + max(HORIZON_TICKS) > len(state):
        raise ValueError("Window outside episode")
    history = state[start:end]
    targets = np.stack([state[start + h:end + h] for h in HORIZON_TICKS])
    return history, targets


def mirror_batch(history, targets, selected):
    """Reflect each selected context and its targets together across the pitch centerline."""
    import torch

    if (history.ndim != 4 or targets.ndim != 5 or targets.shape[0] != history.shape[0]
            or history.shape[-1] not in (len(FEATURES), len(PLAY_FEATURES)) or targets.shape[-1] != history.shape[-1]
            or selected.shape != (history.shape[0],) or selected.dtype != torch.bool):
        raise ValueError("Mirror augmentation requires aligned canonical context and target batches")
    signs = torch.ones(history.shape[-1], device=history.device, dtype=history.dtype)
    signs[list(MIRROR_COLUMNS)] = -1
    per_episode = torch.where(selected[:, None], signs[None, :], 1)
    return history * per_episode[:, None, None, :], targets * per_episode[:, None, None, None, :]


def pack_simulator(source, output, limit_shards=None):
    """Write independent float16 shards and publish a manifest after verification."""
    index_path = source / "dataset_index.json"
    index = json.loads(index_path.read_text())
    if index["schema"] != "ssl-state-v1" or (limit_shards is not None and limit_shards < 1):
        raise ValueError("Unsupported source schema or invalid shard limit")
    output.mkdir(parents=True, exist_ok=False)
    seen_episodes, split_by_layout, split_by_session = set(), {}, {}
    inputs = index["shards"][:limit_shards]
    packed = []
    for number, shard in enumerate(inputs):
        name = "state_20hz.jsonl.gz"
        path = source / shard["directory"] / name
        source_hash = checksum(path)
        if source_hash != shard["files"][name]["sha256"]:
            raise ValueError(f"Source checksum mismatch for {path}")
        records = []
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                episode = json.loads(line)
                split, layout, session = (episode[k] for k in ("split", "layout_id", "session"))
                identity = episode["episode_id"]
                if (split != shard["split"] or identity in seen_episodes
                        or split_by_layout.setdefault(layout, split) != split
                        or split_by_session.setdefault(session, split) != split):
                    raise ValueError(f"Duplicate episode or split isolation failure for {identity}")
                seen_episodes.add(identity)
                # Existing simulator assignment protocol alternates the attacking side by layout.
                sign = 1 if layout % 2 == 0 else -1
                state, mask, times = canonical_episode(episode, sign, "BLUE" if sign > 0 else "YELLOW")
                records.append((state, mask, times, layout, session, identity, episode["field_size_m"]))
        if not records or len(records) != shard["counts"]["episodes"]:
            raise ValueError(f"Unexpected episode count for {path}")
        state, mask, times, layouts, sessions, ids, field = zip(*records)
        target = output / f"sim_{number:04d}.npz"
        with target.open("xb") as file:
            np.savez_compressed(file, state=np.stack(state), valid=np.stack(mask), timestamp_ns=np.stack(times),
                                layout_id=np.asarray(layouts), session=np.asarray(sessions), episode_id=np.asarray(ids),
                                field_size_m=np.asarray(field, dtype=np.float32))
        packed.append({"file": target.name, "split": shard["split"], "episodes": len(records),
                       "source": shard["directory"], "source_sha256": source_hash, "sha256": checksum(target)})
    full = limit_shards is None
    if full and len(seen_episodes) != index["episodes"]:
        raise ValueError("Packed episode count differs from source index")
    manifest = {"schema": "entity-state-v1", "source_index_sha256": checksum(index_path),
                "features": FEATURES, "mirror_columns": MIRROR_COLUMNS, "max_entities": MAX_ENTITIES,
                "period_ns": PERIOD_NS, "context": CONTEXT, "horizons_ms": HORIZONS_MS,
                "complete_simulator_corpus": full, "episodes": len(seen_episodes),
                "public_match_episodes": 0, "shards": packed}
    write_json(output / "manifest.json", manifest)
    return manifest


def verify_packed(root):
    """Verify the tensor files independently of the original conversion process."""
    manifest = json.loads((root / "manifest.json").read_text())
    schema = {"entity-state-v1": (FEATURES, np.float16), "entity-play-state-v1": (PLAY_FEATURES, np.float32)}.get(manifest["schema"])
    if (schema is None or tuple(manifest["features"]) != schema[0]
            or manifest["period_ns"] != PERIOD_NS or manifest["context"] != CONTEXT
            or tuple(manifest["horizons_ms"]) != HORIZONS_MS):
        raise ValueError("Packed feature or cadence contract differs from this implementation")
    episodes, layouts, sessions, counts = set(), {}, {}, {}
    for entry in manifest["shards"]:
        path = root / entry["file"]
        if checksum(path) != entry["sha256"]:
            raise ValueError(f"Packed shard checksum differs for {path}")
        split = entry["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown simulator split {split}")
        with np.load(path, allow_pickle=False) as shard:
            state, valid, stamp = (shard[key] for key in ("state", "valid", "timestamp_ns"))
            count = entry["episodes"]
            if (state.ndim != 4 or state.shape[0] != count or state.shape[2:] != (MAX_ENTITIES, len(schema[0]))
                    or state.shape[1] < CONTEXT + max(HORIZON_TICKS) or state.dtype != schema[1]
                    or not np.isfinite(state).all() or valid.dtype != np.bool_
                    or valid.shape != (count, MAX_ENTITIES) or not valid[:, 0].all()
                    or np.any(np.diff(valid.astype(np.int8), axis=1) > 0)
                    or np.any(state.transpose(0, 2, 1, 3)[~valid] != 0)
                    or stamp.dtype != np.int64 or stamp.shape != state.shape[:2]
                    or not np.all(np.diff(stamp, axis=1) == PERIOD_NS)):
                raise ValueError(f"Invalid tensor data or cadence in {path}")
            if schema[0] == PLAY_FEATURES:
                field = shard["field_size_m"]
                if (field.shape != (count, 2) or not np.all(((field == [9, 6]).all(1)) | ((field == [12, 9]).all(1)))
                        or not np.array_equal(state[..., -2:], np.broadcast_to(
                            valid[:, None, :, None] * (field / np.asarray([12, 9], np.float32))[:, None, None, :],
                            state[..., -2:].shape))):
                    raise ValueError(f"Invalid arena scales in {path}")
            for identity, layout, session in zip(shard["episode_id"], shard["layout_id"], shard["session"], strict=True):
                if (identity in episodes or layouts.setdefault(int(layout), split) != split
                        or sessions.setdefault(int(session), split) != split):
                    raise ValueError(f"Episode duplicate or split leakage: {identity}")
                episodes.add(identity)
            if len(shard["episode_id"]) != count:
                raise ValueError(f"Episode metadata count mismatch for {path}")
            counts[split] = counts.get(split, 0) + count
    if not episodes or len(episodes) != manifest["episodes"]:
        raise ValueError("Packed manifest episode total differs from the files")
    return {"verified": True, "episodes": len(episodes), "layouts": len(layouts), "sessions": len(sessions),
            "episodes_per_split": counts, "manifest_sha256": checksum(root / "manifest.json")}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit-shards", type=int)
    args = parser.parse_args()
    if args.verify:
        result = verify_packed(args.verify)
        if args.output:
            write_json(args.output, result)
        print(result)
    else:
        if not args.output:
            parser.error("--source requires --output")
        print(pack_simulator(args.source, args.output, args.limit_shards))
