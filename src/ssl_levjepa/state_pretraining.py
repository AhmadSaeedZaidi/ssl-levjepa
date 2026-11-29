"""Forecast structured RoboCup state with a masked set encoder."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .experiment import checksum, write_json
from .state_collection import VERSION as DATA_SCHEMA, read_json_lines


CONTEXT = 16
HORIZONS = (2, 5, 10, 20)
FRAMES = 86
ENTITIES = 13
INPUTS = 10
SCALE = (4.5, 3.0, 1.0, 3.0, 3.0, 3.0)
SPLITS = ("train", "validation", "test")
OUTPUT_XYV = (0, 1, 3, 4)


def convert_episode(episode):
    """Canonicalize the starting team's attack direction and preserve robot masks."""
    assert len(episode["frames"]) == FRAMES
    # The original generator uses BLUE for even layout IDs and YELLOW for odd IDs.
    team = "BLUE" if episode["layout_id"] % 2 == 0 else "YELLOW"
    return convert_history(episode["frames"], episode["roster"], team)


def convert_history(frames, roster, team):
    assert len(roster) < ENTITIES
    sign = 1 if team == "BLUE" else -1
    out = np.zeros((len(frames), ENTITIES, INPUTS), dtype=np.float32)
    out[:, 0, :6] = np.asarray([row[1] for row in frames])
    robots = np.asarray([row[2] for row in frames])
    slots = slice(1, len(roster) + 1)
    out[:, slots, :2] = robots[..., :2]
    out[:, slots, 3:5] = robots[..., 3:5]
    out[:, :, (0, 1, 3, 4)] *= sign
    out[:, :, :6] /= SCALE
    out[:, slots, 6] = sign * np.sin(robots[..., 2])
    out[:, slots, 7] = sign * np.cos(robots[..., 2])
    out[:, slots, 8] = robots[..., 6]
    out[:, slots, 9] = [1 if color == team else -1 for color, _ in roster]
    mask = np.arange(ENTITIES) <= len(roster)
    assert np.isfinite(out).all()
    return out, mask


def pack(data, output, protocol):
    """Cache the verified split-indexed state files in an accelerator-friendly layout."""
    index_path = data / "dataset_index.json"
    assert checksum(index_path) == protocol["index_sha256"]
    index = json.loads(index_path.read_text())
    assert index["schema"] == DATA_SCHEMA
    output.mkdir(exist_ok=True)
    for split in SPLITS:
        target = output / f"{split}.npz"
        if target.exists():
            continue
        shards = [row for row in index["shards"] if row["split"] == split]
        count = sum(row["counts"]["episodes"] for row in shards)
        state = np.zeros((count, FRAMES, ENTITIES, INPUTS), dtype=np.float16)
        mask = np.zeros((count, ENTITIES), dtype=bool)
        crowded = np.zeros(count, dtype=bool)
        i = 0
        for shard in shards:
            path = data / shard["directory"] / "state_20hz.jsonl.gz"
            assert checksum(path) == shard["files"][path.name]["sha256"]
            for episode in read_json_lines(path):
                assert episode["split"] == split
                state[i], mask[i] = convert_episode(episode)
                crowded[i] = episode["scenario_family"] == "crowded_flank"
                i += 1
        assert count and i == count
        temporary = target.with_suffix(".partial")
        with temporary.open("wb") as file:
            np.savez(file, state=state, mask=mask, crowded=crowded)
        temporary.replace(target)
        print(f"Packed {split}: {count} episodes", flush=True)


class StateForecaster(nn.Module):
    """Embed the history of each entity, then exchange information across the field."""
    def __init__(self, width=96):
        super().__init__()
        self.history = nn.Sequential(nn.Linear(CONTEXT * INPUTS, width), nn.GELU(),
                                     nn.Linear(width, width), nn.LayerNorm(width))
        self.interactions = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, dim_feedforward=2 * width,
                                       dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.forecast = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(HORIZONS) * 6))

    def encode(self, state, mask):
        entities = self.history(state.transpose(1, 2).flatten(2))
        for layer in self.interactions:
            entities = layer(entities, src_key_padding_mask=~mask)
        return entities

    def forward(self, state, mask):
        entities = self.encode(state, mask)
        change = self.forecast(entities).reshape(state.shape[0], ENTITIES, len(HORIZONS), 6)
        return change.transpose(1, 2) + state[:, -1:, :, :6]


def corpus(path, device):
    with np.load(path) as packed:
        return (torch.from_numpy(packed["state"]).to(device), torch.from_numpy(packed["mask"]).to(device),
                packed["crowded"])


def batch(corpus_data, episode, offset):
    states, masks, _ = corpus_data
    ctx = torch.arange(CONTEXT, device=offset.device) + offset[:, None]
    fut = torch.tensor(HORIZONS, device=offset.device) + ctx[:, -1:]
    return states[episode[:, None], ctx].float(), states[episode[:, None], fut, :, :6].float(), masks[episode]


def objective(predicted, actual, mask):
    loss = F.smooth_l1_loss(predicted.float(), actual, reduction="none", beta=0.10)
    players = loss[:, :, 1:, OUTPUT_XYV].mean(dim=(1, 3))
    valid = mask[:, 1:]
    return loss[:, :, 0].mean() + (players * valid).sum() / valid.sum()


def stable_windows(data, offsets_per_episode, seed=None):
    count = FRAMES - CONTEXT - max(HORIZONS) + 1
    if seed is None:
        offsets = np.broadcast_to(np.linspace(0, count - 1, offsets_per_episode, dtype=int),
                                  (len(data[0]), offsets_per_episode))
    else:
        rng = np.random.default_rng(seed)
        offsets = np.argsort(rng.random((len(data[0]), count)), axis=1)[:, :offsets_per_episode]
    episode_ids = np.repeat(np.arange(len(data[0])), offsets_per_episode)
    order = np.arange(len(episode_ids)) if seed is None else rng.permutation(len(episode_ids))
    device = data[0].device
    return torch.as_tensor(episode_ids[order], device=device), torch.as_tensor(offsets.ravel()[order], device=device)


@torch.no_grad()
def evaluate(model, data, batch_size, novel_only=False):
    model.eval()
    episodes, offsets = stable_windows(data, 8)
    if novel_only:
        keep = torch.as_tensor(data[2], device=episodes.device)[episodes]
        episodes, offsets = episodes[keep], offsets[keep]
    device = episodes.device
    scale = torch.tensor(SCALE, device=device)
    tau = torch.tensor(HORIZONS, device=device)[None, :, None, None] * 0.05
    groups = ("all", "ball_moving")
    methods = ("forecast", "hold", "constant_velocity")
    statistics = torch.zeros((len(methods), len(groups), len(HORIZONS)), device=device)
    robot_error = torch.zeros((len(methods), len(HORIZONS)), device=device)
    events = torch.zeros((len(groups), len(HORIZONS)), device=device)
    players = 0
    loss_total = 0.0
    for ids, starts in zip(episodes.split(batch_size), offsets.split(batch_size), strict=True):
        x, y, mask = batch(data, ids, starts)
        predicted = model(x, mask)
        loss_total += objective(predicted, y, mask).item() * len(ids)
        held = x[:, -1:, :, :6] * scale
        truth = y * scale
        cv = held.expand_as(truth).clone()
        cv[..., :3] += held[..., 3:] * tau
        moving = ((truth[:, :, 0, :2] - held[:, :, 0, :2]).square().sum(-1) >= 0.15**2)
        events[0] += len(ids)
        events[1] += moving.sum(0)
        players += int(mask[:, 1:].sum())
        for i, pred in enumerate((predicted * scale, held, cv)):
            errors = (pred[..., :2] - truth[..., :2]).square().sum(-1)
            ball = errors[:, :, 0]
            statistics[i, 0] += ball.sum(0)
            statistics[i, 1] += (ball * moving).sum(0)
            robot_error[i] += (errors[:, :, 1:] * mask[:, None, 1:]).sum(dim=(0, 2))
    ball_m = (statistics / events.clamp_min(1)).sqrt().cpu().tolist()
    ball_rmse = {method: {g: ball_m[i][j] for j, g in enumerate(groups)} for i, method in enumerate(methods)}
    robot_rmse = dict(zip(methods, (robot_error / players).sqrt().cpu().tolist(), strict=True))
    return {"windows": len(episodes), "loss": loss_total / len(episodes),
            "ball_moving_windows": events[1].int().cpu().tolist(),
            "ball_xy_rmse_m": ball_rmse, "robot_xy_rmse_m": robot_rmse}


def save_checkpoint(path, value):
    temporary = path.with_suffix(".partial")
    torch.save(value, temporary)
    temporary.replace(path)


def train_seed(out, datasets, config, seed):
    out.mkdir(exist_ok=True)
    train, validation, test = datasets
    device = train[0].device
    amp = device.type == "cuda"
    torch.manual_seed(seed)
    model = StateForecaster(config["width"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    start_epoch, best, history = 0, float("inf"), []
    last = out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best, history = state["epoch"], state["best_loss"], state["history"]
    for epoch in range(start_epoch, config["epochs"]):
        if amp:
            torch.cuda.reset_peak_memory_stats()
        model.train()
        ids, offsets = stable_windows(train, config["windows_per_episode"], seed * 100_000 + epoch)
        start_time = perf_counter()
        loss_sum = 0.0
        for episode, offset in zip(ids.split(config["batch_size"]), offsets.split(config["batch_size"]), strict=True):
            x, y, mask = batch(train, episode, offset)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                prediction = model(x, mask)
            loss = objective(prediction, y, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach().item() * len(episode)
        duration = perf_counter() - start_time
        validation_metrics = evaluate(model, validation, config["batch_size"])
        record = {"epoch": epoch + 1, "training_loss": loss_sum / len(ids), "training_seconds": duration,
                  "windows_per_second": len(ids) / duration, "validation": validation_metrics,
                  "cuda_peak_bytes": torch.cuda.max_memory_allocated() if amp else None}
        history.append(record)
        if validation_metrics["loss"] < best:
            best = validation_metrics["loss"]
            save_checkpoint(out / "best.pt", {"model": model.state_dict(), "epoch": epoch + 1,
                                              "seed": seed, "config": config})
        save_checkpoint(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scaler": scaler.state_dict(), "epoch": epoch + 1, "best_loss": best, "history": history})
        write_json(out / "epochs.json", history)
        print(f"seed={seed} epoch={epoch + 1} val={validation_metrics['loss']:.5f} "
              f"windows/s={record['windows_per_second']:.0f}", flush=True)
    selected = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(selected["model"])
    result = {"seed": seed, "selected_epoch": selected["epoch"],
              "test": evaluate(model, test, config["batch_size"]),
              "test_crowded_flank": evaluate(model, test, config["batch_size"], novel_only=True)}
    write_json(out / "test.json", result)
    return result


def run(args):
    import fcntl

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required with --device cuda")
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        config = {"index_sha256": checksum(args.dataset / "dataset_index.json"),
                  "seeds": args.seeds, "epochs": args.epochs, "batch_size": args.batch_size,
                  "windows_per_episode": args.windows, "learning_rate": 0.0005, "width": 96,
                  "context_frames": CONTEXT, "horizons_ms": [50 * h for h in HORIZONS],
                  "architecture": "Entity temporal MLP plus two masked set-attention layers",
                  "objective": "Multi-horizon ball XYZ/velocity and robot XY/velocity Huber forecast",
                  "selection": "Lowest validation loss within each seed; fixed 8 evaluation windows per episode.",
                  "torch": str(torch.__version__), "device": device.type}
        config_file = args.output / "config.json"
        if config_file.exists() and json.loads(config_file.read_text()) != config:
            raise ValueError("Resume using the saved configuration or select a fresh output")
        write_json(config_file, config)
        progress = args.output / "progress.json"
        write_json(progress, {"status": "packing", "seeds": args.seeds})
        cache = args.output / "packed"
        pack(args.dataset, cache, config)
        data = tuple(corpus(cache / f"{split}.npz", device) for split in SPLITS)
        summaries = []
        for seed in args.seeds:
            write_json(progress, {"status": "training", "current_seed": seed, "finished_seeds": len(summaries)})
            summaries.append(train_seed(args.output / f"seed_{seed}", data, config, seed))
        write_json(args.output / "results.json", summaries)
        write_json(progress, {"status": "complete", "finished_seeds": len(summaries)})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.windows) <= 0 or args.windows > FRAMES - CONTEXT - max(HORIZONS) + 1:
        parser.error("Use positive budgets and choose at most 51 distinct windows per episode")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct nonnegative seeds")
    run(args)


if __name__ == "__main__":
    main()
