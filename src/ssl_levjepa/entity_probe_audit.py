"""Audit frozen one-second forecasts against causal nonlearned state baselines.

Validation-only diagnosis of the registered Stage-1 gate; no policy selection,
training, replacement labels or claims about tactical decision quality.
"""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np

from .ac_ejepa import CONTEXT
from .experiment import checksum, write_json


def kinematic_predictions(ball_history, sign):
    history = np.asarray(ball_history, dtype=float)
    if history.shape != (CONTEXT, 6) or sign not in {-1, 1} or not np.isfinite(history).all():
        raise ValueError("Exactly sixteen finite causal ball observations in meters/mps required")
    last = history[-1]
    return {"persistence": last[:2] * sign,
            "constant_velocity": (last[:2] + last[3:5]) * sign,
            "speed_mps": float(np.linalg.norm(last[3:5])), "height_m": float(last[2])}


def summarize(actual, predictions, speed, height):
    masks = {"all": np.ones(len(actual), dtype=bool), "stationary_le_0.1_mps": speed <= .1,
             "slow_0.1_to_1_mps": (speed > .1) & (speed <= 1.), "fast_gt_1_mps": speed > 1.,
             "airborne_height_gt_0.05_m": height > .05}
    return {regime: {"episodes": int(mask.sum()), "models": {
        name: {"xy_rmse_m": float(np.sqrt(np.square((value - actual)[mask]).sum(axis=1).mean())),
               "mean_xy_distance_error_m": float(np.linalg.norm((value - actual)[mask], axis=1).mean())}
        for name, value in predictions.items()} if mask.any() else {}} for regime, mask in masks.items()}


def audit(source, probes, output, kinematic_checkpoint=None):
    output.mkdir(parents=True, exist_ok=False)
    source_index = source / "dataset_index.json"
    index = json.loads(source_index.read_text())
    if index["schema"] != "ssl-state-v1" or not probes:
        raise ValueError("Full simulator archive and saved frozen probes required")
    provenance, predictions, common_ids, actual = {}, {}, None, None
    for name, probe in probes.items():
        metrics = json.loads((probe / "metrics.json").read_text())
        if metrics["source_index_sha256"] != checksum(source_index) or metrics["diagnostic_shard_limit"] is not None:
            raise ValueError("Probe is partial or belongs to a different archive")
        with np.load(probe / "predictions.npz", allow_pickle=False) as data:
            ids = data["episode_id"].astype(str)
            target, forecast = data["ball_m"].copy(), data["ball_prediction_m"].copy()
        if (len(set(ids)) != len(ids) or target.shape != (len(ids), 2) or forecast.shape != target.shape
                or metrics["validation_windows"] != len(ids) or not np.isfinite(target).all()
                or not np.isfinite(forecast).all()):
            raise ValueError("Invalid full-cohort predictions")
        if common_ids is None:
            common_ids, actual = ids, target
        elif not np.array_equal(common_ids, ids) or not np.array_equal(actual, target):
            raise ValueError("Frozen probes do not share exactly aligned validation episodes and labels")
        predictions[name] = forecast
        provenance[name] = {"probe": str(probe.resolve()), "metrics_sha256": checksum(probe / "metrics.json"),
                            "predictions_sha256": checksum(probe / "predictions.npz"), "seed": metrics["seed"]}
    records, legacy_inputs = {}, {}
    if kinematic_checkpoint is not None:
        import torch
        from .state_pretraining import SCALE, StateForecaster, convert_episode

        torch.set_num_threads(2)
        checkpoint = torch.load(kinematic_checkpoint, weights_only=True, map_location="cpu")
        legacy_model = StateForecaster(checkpoint["config"]["width"]).eval()
        legacy_model.load_state_dict(checkpoint["model"], strict=True)
    sources = []
    for shard in index["shards"]:
        if shard["split"] != "validation":
            continue
        state_path, outcomes_path = [source / shard["directory"] / name for name in ("state_20hz.jsonl.gz", "episodes.jsonl.gz")]
        for path in (state_path, outcomes_path):
            if checksum(path) != shard["files"][path.name]["sha256"]:
                raise ValueError("Simulator archive changed")
        sources.append({"directory": shard["directory"], "files": shard["files"]})
        with gzip.open(state_path, "rt", encoding="utf-8") as states, gzip.open(outcomes_path, "rt", encoding="utf-8") as outcomes:
            for left, right in zip(states, outcomes, strict=True):
                episode, outcome = json.loads(left), json.loads(right)
                identity = str(episode["episode_id"])
                if (identity in records or episode["episode_id"] != outcome["episode_id"]
                        or episode["split"] != "validation" or outcome["split"] != "validation"):
                    raise ValueError("Repeated or misaligned validation episodes")
                sign = 1 if episode["layout_id"] % 2 == 0 else -1
                if outcome["team"] != ("BLUE" if sign == 1 else "YELLOW"):
                    raise ValueError("Archive attack side differs from the common probe convention")
                frames = episode["frames"]
                if len(frames) < CONTEXT + 20 or frames[CONTEXT + 19][0] - frames[CONTEXT - 1][0] != 1_000_000_000:
                    raise ValueError("Incorrect one-second target alignment")
                history = np.asarray([frame[1] for frame in frames[:CONTEXT]], dtype=float)
                record = kinematic_predictions(history, sign)
                record["actual_raw_m"] = np.asarray(frames[CONTEXT + 19][1][:2], dtype=float) * sign
                records[identity] = record
                if kinematic_checkpoint is not None:
                    legacy, valid = convert_episode(episode)
                    legacy_inputs[identity] = legacy[:CONTEXT].copy(), valid
    if set(records) != set(common_ids):
        raise ValueError("Saved probes do not cover the entire common validation set")
    source_targets = np.stack([records[identity]["actual_raw_m"] for identity in common_ids])
    # Existing probe labels are canonical float16 positions; retain their labels
    # exactly, but check agreement against the original simulator meters.
    if not np.allclose(source_targets, actual, rtol=0, atol=.005):
        raise ValueError("Saved targets disagree with original simulator positions beyond float16 rounding")
    for name in ("persistence", "constant_velocity"):
        if name in predictions:
            raise ValueError("Probe names collide with nonlearned controls")
        predictions[name] = np.stack([records[identity][name] for identity in common_ids])
    if kinematic_checkpoint is not None:
        if "kinematic_checkpoint" in predictions:
            raise ValueError("Probe name collides with the kinematic checkpoint control")
        batches = []
        with torch.inference_mode():
            for start in range(0, len(common_ids), 64):
                states, masks = zip(*(legacy_inputs[identity] for identity in common_ids[start:start + 64]))
                forecast = legacy_model(torch.from_numpy(np.stack(states)), torch.from_numpy(np.stack(masks)))
                batches.append(forecast[:, -1, 0, :2].numpy() * SCALE[:2])
        predictions["kinematic_checkpoint"] = np.concatenate(batches)
        provenance["kinematic_checkpoint"] = {"checkpoint_sha256": checksum(kinematic_checkpoint),
                                                "forecast": "Direct 1 s ball position from native kinematic forecast head"}
    speed, height = (np.asarray([records[identity][field] for identity in common_ids]) for field in ("speed_mps", "height_m"))
    result = {"scope": "Validation-only diagnosis of the one-second ball forecast. No tactical-quality or policy-selection claim.",
              "source_index_sha256": checksum(source_index), "probe_provenance": provenance,
              "regime_definitions": "Predefined from last causal observation: <=0.1 mps stationary, (0.1,1] slow, >1 fast; airborne z>0.05 m overlaps speed regimes.",
              "metrics": summarize(actual, predictions, speed, height),
              "baseline_assumptions": {"persistence": "No motion", "constant_velocity": "One-second extrapolation; ignores friction, collisions, kicks and future actions"},
              "limitations": "Prediction failure does not establish irreducible uncertainty. Regime metrics are descriptive and do not change Gate1.",
              "validation_sources": sources, "source_sha256": checksum(Path(__file__))}
    with (output / "predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, episode_id=common_ids, actual_ball_m=actual, speed_mps=speed,
                            height_m=height, **predictions)
    result["predictions_sha256"] = checksum(output / "predictions.npz")
    write_json(output / "report.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--probes", nargs="+", required=True, help="Unique NAME=PROBE_DIRECTORY entries")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kinematic-checkpoint", type=Path)
    args = parser.parse_args()
    pairs = [value.split("=", 1) for value in args.probes]
    if any(len(pair) != 2 for pair in pairs) or len({pair[0] for pair in pairs}) != len(pairs):
        parser.error("Specify unique NAME=PROBE_DIRECTORY entries")
    audit(args.source, {name: Path(path) for name, path in pairs}, args.output, args.kinematic_checkpoint)
