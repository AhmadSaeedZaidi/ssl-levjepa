"""Verify and score the three 60-epoch compact Entity-JEPA runs for issue #9."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path

from .experiment import checksum, write_json
from .train_entity import SEEDS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(root, random_root):
    rows = {}
    for seed in SEEDS:
        directory = root / f"seed_{seed}"
        train = directory / "training"
        protocol, result, epochs = (read(train / name) for name in
                                    ("protocol.json", "training_result.json", "epochs.json"))
        probe_path = directory / "probe/metrics.json"
        control_path = random_root / f"seed_{seed}/probe/metrics.json"
        probe, random = read(probe_path), read(control_path)
        checkpoint = train / result["final_checkpoint"]
        if (protocol["seed"] != seed or protocol["epochs"] != 60 or len(epochs) != 60
                or result["steps"] != 18000 or protocol["batch_size"] != 256 or not protocol["preload"]
                or protocol["architecture"]["preset"] != "compact" or protocol["learning_rate"] != .001
                or protocol["cosine_lr"] is not True or protocol["objective"]["regularization"] != .10
                or protocol["aux_kinematic_weight"] != .25
                or probe["checkpoint_sha256"] != result["checkpoint_sha256"]
                or checksum(checkpoint) != result["checkpoint_sha256"]
                or probe["seed"] != seed or random["seed"] != seed
                or probe["validation_windows"] != 1200 or random["validation_windows"] != 1200
                or probe["source_index_sha256"] != random["source_index_sha256"]
                or probe["kinematic_checkpoint_sha256"] != random["kinematic_checkpoint_sha256"]
                or probe["diagnostic_shard_limit"] is not None or random["diagnostic_shard_limit"] is not None
                or probe["context_ball_latent"]["width"] != 96 or random["context_ball_latent"]["width"] != 96):
            raise ValueError(f"Stage-1 protocol or probe provenance mismatch for seed {seed}")
        ball = probe["forecast_ball_1s_rmse_m"]
        lane = probe["frozen_probes"]["entity"]["lane_rmse_m"]
        std = probe["context_ball_latent"]["min_dim_std"]
        shot = probe["frozen_probes"]["entity"]["shot"]["log_loss"]
        legacy_lane = probe["frozen_probes"]["kinematic"]["lane_rmse_m"]
        random_ball = random["forecast_ball_1s_rmse_m"]
        random_lane = random["frozen_probes"]["entity"]["lane_rmse_m"]
        if not all(math.isfinite(value) and value >= 0
                   for value in (ball, lane, std, shot, legacy_lane, random_ball, random_lane)):
            raise ValueError(f"Invalid probe results for seed {seed}")
        checks = {"ball_beats_random": ball < random_ball, "lane_beats_random": lane < random_lane,
                  "minimum_dim_std_at_least_0_75": std >= .75,
                  "matches_kinematic_ball_or_lane": ball <= .927 or lane <= legacy_lane}
        rows[str(seed)] = {"checks": checks, "pass": all(checks.values()), "ball_rmse_m": ball,
                           "lane_rmse_m": lane, "min_dim_std": std, "shot_log_loss": shot,
                           "legacy_lane_rmse_m": legacy_lane,
                           "legacy_shot_log_loss": probe["frozen_probes"]["kinematic"]["shot"]["log_loss"],
                           "random_ball_rmse_m": random_ball, "random_lane_rmse_m": random_lane,
                           "effective_rank_fraction": probe["context_ball_latent"]["effective_rank"] / 96,
                           "optimizer_updates": result["steps"], "training_wall_seconds": result["wall_seconds"],
                           "peak_reserved_vram_bytes": max(epoch["peak_reserved_vram_bytes"] for epoch in epochs),
                           "training_windows_per_second": sum(epoch["train"]["windows"] for epoch in epochs)
                           / sum(epoch["train"]["seconds"] for epoch in epochs),
                           "checkpoint_sha256": result["checkpoint_sha256"],
                           "probe_metrics_sha256": checksum(probe_path),
                           "control_probe_metrics_sha256": checksum(control_path)}
    return {"gate1_pass": all(row["pass"] for row in rows.values()), "by_seed": rows,
            "kinematic_ball_rmse_threshold_m": .927, "minimum_dim_std_threshold": .75}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--random", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = evaluate(args.training, args.random)
    write_json(args.output, report)
    raise SystemExit(0 if report["gate1_pass"] else 1)
