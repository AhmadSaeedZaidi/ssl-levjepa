"""Pack continuous multi-arena state and qualify compact Stage-1 forecasts."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from .ac_ejepa import ARCHITECTURE_PRESETS, CONTEXT, HORIZONS_MS, ActionFreeJEPA
from .entity_data import PERIOD_NS, PLAY_FEATURES, HORIZON_TICKS, MIRROR_COLUMNS, MAX_ENTITIES, verify_packed
from .entity_probe import ridge
from .experiment import checksum, write_json
from .play_data import canonical_observation, source_episodes
from .train_entity import SEEDS, latent_statistics, run


def pack(rounds, output):
    output.mkdir(parents=True, exist_ok=False)
    shards, seen = [], set()
    for round_dir in rounds:
        schedule = json.loads((round_dir / "schedule.json").read_text(encoding="utf-8"))
        for task in schedule["schedule"]:
            records = []
            ids = set(range(task["first"], task["first"] + task["episodes"]))
            folder = round_dir / task["name"]
            expected_field = [12., 9.] if task["division"] == "DIV_A" else [9., 6.]
            for row in source_episodes(folder):
                identity = row["episode_id"]
                if identity not in ids or identity in seen or row["field_size_m"] != expected_field or row["roster"] != task["roster"]:
                    raise ValueError("Stage-1 source episode differs from the registered identity, roster or arena")
                seen.add(identity)
                sign = -1 if row["decisions"][0]["inverted"] else 1
                state, valid = canonical_observation(row["frames"], row["team"], sign, row["field_size_m"])
                records.append((state, valid, [frame["timestamp_ns"] for frame in row["frames"]], identity, expected_field))
            if len(records) != len(ids):
                raise ValueError("An entire registered simulator session is missing episodes")
            state, valid, ticks, identifiers, field = zip(*records, strict=True)
            path = output / f'{task["name"]}.npz'
            with path.open("xb") as stream:
                np.savez_compressed(stream, state=np.stack(state), valid=np.stack(valid), timestamp_ns=np.asarray(ticks, dtype=np.int64),
                                    episode_id=np.asarray(identifiers), layout_id=np.asarray(identifiers),
                                    session=np.full(len(records), len(shards)), field_size_m=np.asarray(field, dtype=np.float32))
            shards.append({"file": path.name, "split": task["split"], "episodes": len(records), "division": task["division"],
                           "roster": task["roster"], "sha256": checksum(path), "source_sha256": checksum(folder / "episodes.jsonl")})
    write_json(output / "manifest.json", {"schema": "entity-play-state-v1", "features": PLAY_FEATURES, "period_ns": PERIOD_NS,
                                          "context": CONTEXT, "horizons_ms": HORIZONS_MS, "mirror_columns": MIRROR_COLUMNS,
                                          "max_entities": MAX_ENTITIES, "complete_simulator_corpus": True,
                                          "public_match_episodes": 0, "episodes": len(seen), "shards": shards})
    return verify_packed(output)


def label_future(future, field, valid):
    xy = future[..., :2] * (field[:, None, :] / 2)
    ball = xy[:, 0]
    goal = np.column_stack((field[:, 0] / 2, np.zeros(len(field))))
    lane_vector = goal - ball
    relative = xy - ball[:, None]
    along = np.einsum("bed,bd->be", relative, lane_vector) / np.maximum(np.square(lane_vector).sum(-1, keepdims=True), 1e-8)
    clearance = np.linalg.norm(relative - along.clip(0, 1)[..., None] * lane_vector[:, None], axis=-1)
    opponent = (future[..., 20] > .5) & valid
    lane = np.where(opponent, clearance, np.inf).min(axis=-1)
    if not np.isfinite(lane).all():
        raise ValueError("Lane forecast needs at least one valid opponent")
    return np.column_stack((ball, lane))


@torch.inference_mode()
def forecast_features(data, entries, model, device):
    features, targets, tokens = [], [], []
    for entry in entries:
        with np.load(data / entry["file"], allow_pickle=False) as source:
            state, masks, fields = (source[key] for key in ("state", "valid", "field_size_m"))
        grid = np.linspace(0, state.shape[1] - CONTEXT - HORIZON_TICKS[-1], 8, dtype=np.int64)
        ids, starts = np.repeat(np.arange(len(state)), len(grid)), np.tile(grid, len(state))
        for offset in range(0, len(ids), 128):
            ep, start = ids[offset:offset + 128], starts[offset:offset + 128]
            history = state[ep[:, None], start[:, None] + np.arange(CONTEXT)]
            mask = torch.from_numpy(masks[ep]).to(device)
            pred, entities = model(torch.from_numpy(history).to(device), mask)
            pred = pred[:, -1]
            opponent = torch.from_numpy(history[:, -1, :, 20] > .5).to(device) & mask
            features.append(torch.cat((pred[:, 0], (pred * opponent[..., None]).sum(1) /
                                       opponent.sum(1, keepdim=True).clamp_min(1)), dim=-1).cpu().numpy())
            tokens.append(entities[:, 0].cpu())
            actual = state[ep, start + CONTEXT - 1 + HORIZON_TICKS[-1]]
            targets.append(label_future(actual, fields[ep], masks[ep]))
    return np.concatenate(features), np.concatenate(targets), torch.cat(tokens)


def compare_forecasts(data, checkpoint, seed, device, *, evaluation_data=None):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    evaluation_data = data if evaluation_data is None else evaluation_data
    evaluation = json.loads((evaluation_data / "manifest.json").read_text(encoding="utf-8"))
    trained = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (tuple(trained["features"]) != PLAY_FEATURES or trained["seed"] != seed
            or trained["manifest_sha256"] != checksum(data / "manifest.json")):
        raise ValueError("Checkpoint does not belong to the registered 26-feature data and seed")
    result = {}
    for arm in ("pretrained", "random"):
        torch.manual_seed(seed)
        model = ActionFreeJEPA(len(PLAY_FEATURES), **ARCHITECTURE_PRESETS["compact"], aux_kinematic=True)
        if arm == "pretrained":
            model.load_state_dict(trained["model"], strict=True)
        model.eval().to(device)
        result[arm] = {}
        for division in ("DIV_A", "DIV_B"):
            train_entries = [entry for entry in manifest["shards"] if entry["division"] == division and entry["split"] == "train"]
            eval_entries = [entry for entry in evaluation["shards"] if entry["division"] == division and entry["split"] == "validation"]
            train_x, train_y, _ = forecast_features(data, train_entries, model, device)
            val_x, val_y, latents = forecast_features(evaluation_data, eval_entries, model, device)
            predicted = ridge(train_x, train_y, val_x)
            error = np.square(predicted - val_y)
            result[arm][division] = {"ball_rmse_m": float(np.sqrt(error[:, :2].sum(-1).mean())),
                                     "lane_rmse_m": float(np.sqrt(error[:, 2].mean())),
                                     "min_dim_std": latent_statistics(latents)["min_dim_std"], "validation_windows": len(val_y)}
    result["gate_17a"] = all(result["pretrained"][division][key] < result["random"][division][key]
                             for division in ("DIV_A", "DIV_B") for key in ("ball_rmse_m", "lane_rmse_m")) and all(
                                 row["min_dim_std"] >= .75 for row in result["pretrained"].values())
    return result


def replicate(data, evaluation_data, stage1, output):
    """Evaluate fixed checkpoint endpoints on separately collected validation episodes."""
    torch.set_num_threads(2)
    checked = {root: verify_packed(root) for root in (data, evaluation_data)}
    identities = []
    for root in (data, evaluation_data):
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        ids = set()
        for row in manifest["shards"]:
            with np.load(root / row["file"], allow_pickle=False) as source:
                ids.update(source["episode_id"].tolist())
        identities.append(ids)
    if identities[0] & identities[1]:
        raise ValueError("Cross-round replication requires disjoint episodes")
    endpoints = {}
    for epoch in (80, 100):
        rows = {}
        for seed in SEEDS:
            checkpoint = stage1 / f"seed_{seed}/epoch_{epoch:03}.pt"
            rows[str(seed)] = compare_forecasts(data, checkpoint, seed, "cpu", evaluation_data=evaluation_data)
            rows[str(seed)]["checkpoint_sha256"] = checksum(checkpoint)
            print(f"Epoch {epoch}, seed {seed}, pass={rows[str(seed)]['gate_17a']}", flush=True)
        endpoints[str(epoch)] = {"seeds": rows, "pass": all(row["gate_17a"] for row in rows.values())}
    write_json(output, {"scope": "Readouts fit on Round-1 train, evaluated on independent Round-2 validation episodes",
                        "train_manifest_sha256": checked[data]["manifest_sha256"],
                        "evaluation_manifest_sha256": checked[evaluation_data]["manifest_sha256"], "endpoints": endpoints})


def campaign(data, output, epochs):
    if not 80 <= epochs <= 120:
        raise ValueError("The registered full-scale Stage-1 schedule is 80–120 epochs")
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    for seed in SEEDS:
        folder = output / f"seed_{seed}"
        checkpoint = folder / f"epoch_{epochs:03}.pt"
        if not (folder / "training_result.json").exists():
            run(data, folder, seed, epochs=epochs, batch_size=256, windows=16, preload=True, lr=.001,
                cosine_lr=True, reg_weight=.10, aux_kinematic_weight=.25, preset="compact",
                compile_backend="aot_eager", resume=folder.exists())
        result[str(seed)] = compare_forecasts(data, checkpoint, seed, "cuda") | {"checkpoint_sha256": checksum(checkpoint)}
        write_json(output / "partial_gate.json", result)
    write_json(output / "gate_17a.json", {"epochs": epochs, "seeds": result,
                                        "pass": all(row["gate_17a"] for row in result.values())})


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("pack")
    packing.add_argument("--rounds", type=Path, nargs="+", required=True)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--epochs", type=int, default=100)
    replication = commands.add_parser("replicate")
    for name in ("data", "evaluation-data", "stage1"):
        replication.add_argument(f"--{name}", type=Path, required=True)
    for command in (packing, training, replication):
        command.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    print({"pack": pack, "train": campaign, "replicate": replicate}[args.pop("command")](**args))


if __name__ == "__main__":
    main()
