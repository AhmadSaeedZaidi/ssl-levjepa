"""Fit frozen state probes on archived training layouts and score on validation layouts."""
from argparse import ArgumentParser
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .ac_ejepa import ActionFreeJEPA, CONTEXT, checkpoint_architecture
from .entity_data import FEATURES, HORIZON_TICKS, canonical_episode
from .experiment import checksum, write_json
from .outcome_training import fit_binary, probability, scores
from .state_pretraining import StateForecaster, convert_episode
from .train_entity import latent_statistics


def labels(state, valid, times, field, outcome):
    """Predict one second after the last context observation with a 10 ms shot guard."""
    end = CONTEXT - 1
    future = end + HORIZON_TICKS[-1]
    half_field = np.asarray(field) / 2
    ball = state[future, 0, :2].astype(np.float64) * half_field
    opponents = valid & (state[future, :, FEATURES.index("is_enemy")] == 1)
    opponent_xy = state[future, opponents, :2].astype(np.float64) * half_field
    if not len(opponent_xy):
        raise ValueError("Lane label requires opponents")
    segment = np.array([half_field[0], 0.]) - ball
    offsets = opponent_xy - ball
    projection = np.clip((offsets @ segment) / max(segment @ segment, 1e-9), 0., 1.)
    lane = np.linalg.norm(offsets - projection[:, None] * segment, axis=1).min()
    guard, stop = times[end] + 10_000_000, times[future]
    shot = any(row["actor"][0] == outcome["team"] and guard <= row["timestamp_ns"] <= stop
               for row in outcome["team_outcome"]["shots"])
    return ball, float(lane), shot


def frozen_readout(tokens, valid):
    ball = tokens[:, 0]
    scene = (tokens * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
    return torch.cat((ball, scene), dim=-1)


def ridge(train_x, train_y, validation_x, penalty=.01):
    center = train_x.mean(0)
    scale = train_x.std(0).clip(min=1e-6)
    train_x = (train_x - center) / scale
    target_mean = train_y.mean(0)
    gram = train_x.T @ train_x + len(train_x) * penalty * np.eye(train_x.shape[1])
    coef = np.linalg.solve(gram, train_x.T @ (train_y - target_mean))
    return (validation_x - center) / scale @ coef + target_mean


@torch.inference_mode()
def features(records, new, old, device, batch_size=32):
    collected = {}
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        recent, masks, legacy, old_masks = zip(*(record[:4] for record in batch))
        x = torch.from_numpy(np.stack(recent)).float().to(device)
        x_old = torch.from_numpy(np.stack(legacy)).float().to(device)
        valid = torch.from_numpy(np.stack(masks)).to(device)
        valid_old = torch.from_numpy(np.stack(old_masks)).to(device)
        forecast, tokens = new(x, valid)
        old_tokens = old.encode(x_old, valid_old)
        for name, tensor in {
            "entity": frozen_readout(tokens, valid),
            "kinematic": frozen_readout(old_tokens, valid_old),
            "forecast_ball": forecast[:, -1, 0],
            "context_ball": tokens[:, 0],
        }.items():
            collected.setdefault(name, []).append(tensor.float().cpu().numpy())
    return {name: np.concatenate(parts).astype(np.float64) for name, parts in collected.items()}


def evaluate(source, checkpoint, kinematic_checkpoint, output, limit_shards=None, device="cuda"):
    started = perf_counter()
    index_path = source / "dataset_index.json"
    index = json.loads(index_path.read_text())
    if index["schema"] != "ssl-state-v1":
        raise ValueError("Unsupported simulator archive")
    new_checkpoint = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if tuple(new_checkpoint["features"]) != FEATURES:
        raise ValueError("Checkpoint feature schema differs")
    old_checkpoint = torch.load(kinematic_checkpoint, weights_only=True, map_location="cpu")
    new = ActionFreeJEPA(len(FEATURES), **checkpoint_architecture(new_checkpoint),
                        aux_kinematic="kinematic_head.1.weight" in new_checkpoint["model"]).to(device).eval()
    old = StateForecaster(old_checkpoint["config"]["width"]).to(device).eval()
    new.load_state_dict(new_checkpoint["model"])
    old.load_state_dict(old_checkpoint["model"])
    by_split, layouts, sessions, identities = {}, {}, {}, set()
    for split in ("train", "validation"):
        entries = [row for row in index["shards"] if row["split"] == split][:limit_shards]
        designs, targets, used_ids = {}, [], []
        for entry in entries:
            records = []
            with ExitStack() as stack:
                streams = []
                for name in ("state_20hz.jsonl.gz", "episodes.jsonl.gz"):
                    path = source / entry["directory"] / name
                    if checksum(path) != entry["files"][name]["sha256"]:
                        raise ValueError(f"Source checksum differs for {path}")
                    streams.append(stack.enter_context(gzip.open(path, "rt", encoding="utf-8")))
                for left, right in zip(*streams, strict=True):
                    episode, outcome = json.loads(left), json.loads(right)
                    episode_id, layout, session = (episode[k] for k in ("episode_id", "layout_id", "session"))
                    if (episode_id != outcome["episode_id"] or episode["split"] != split or outcome["split"] != split
                            or episode_id in identities or layouts.setdefault(layout, split) != split
                            or sessions.setdefault(session, split) != split):
                        raise ValueError(f"Probe record alignment or split leakage: {episode_id}")
                    identities.add(episode_id)
                    sign = 1 if layout % 2 == 0 else -1
                    team = "BLUE" if sign == 1 else "YELLOW"
                    if outcome["team"] != team:
                        raise ValueError("Attack sign differs from archived generator convention")
                    state, valid, times = canonical_episode(episode, sign, team)
                    legacy, legacy_valid = convert_episode(episode)
                    records.append((state[:CONTEXT], valid, legacy[:CONTEXT], legacy_valid))
                    targets.append(labels(state, valid, times, episode["field_size_m"], outcome))
                    used_ids.append(episode_id)
            for name, value in features(records, new, old, device).items():
                designs.setdefault(name, []).append(value)
        if not targets:
            raise ValueError(f"No {split} records")
        ball, lane, shot = map(np.asarray, zip(*targets))
        by_split[split] = ({name: np.concatenate(parts) for name, parts in designs.items()},
                           ball, lane, shot, used_ids)
    train, train_ball, train_lane, train_shot, train_ids = by_split["train"]
    validation, actual_ball, actual_lane, actual_shot, validation_ids = by_split["validation"]
    if len(np.unique(train_shot)) != 2 or len(np.unique(actual_shot)) != 2:
        raise ValueError("Both splits need positive and negative shot labels")
    ball = ridge(train["forecast_ball"], train_ball, validation["forecast_ball"])
    ball_rmse = float(np.sqrt(np.square(ball - actual_ball).sum(axis=1).mean()))
    measurements = {}
    predictions = {"episode_id": np.asarray(validation_ids), "ball_m": actual_ball, "ball_prediction_m": ball,
                   "lane_m": actual_lane, "shot": actual_shot}
    for name in ("entity", "kinematic"):
        shot = probability(validation[name], fit_binary(train[name], train_shot, .01))
        lane = ridge(train[name], train_lane, validation[name])
        metrics = scores(shot, actual_shot)
        measurements[name] = {"shot": metrics, "lane_rmse_m": float(np.sqrt(np.square(lane - actual_lane).mean()))}
        predictions[f"{name}_shot_probability"] = shot
        predictions[f"{name}_lane_m"] = lane
    result = {"scope": "Validation only. One first-context window per archived episode.",
              "forecast_ball_1s_rmse_m": ball_rmse, "frozen_probes": measurements,
              "context_ball_latent": latent_statistics(torch.from_numpy(validation["context_ball"])),
              "train_windows": len(train_ids), "validation_windows": len(validation_ids),
              "source_index_sha256": checksum(index_path), "checkpoint_sha256": checksum(checkpoint),
              "kinematic_checkpoint_sha256": checksum(kinematic_checkpoint), "seed": new_checkpoint["seed"],
              "diagnostic_shard_limit": limit_shards, "wall_seconds": perf_counter() - started}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "predictions.npz").open("xb") as file:
        np.savez_compressed(file, **predictions)
    write_json(output / "metrics.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--kinematic-checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit-shards", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(evaluate(args.source, args.checkpoint, args.kinematic_checkpoint, args.output, args.limit_shards, args.device))
