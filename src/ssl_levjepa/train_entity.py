"""Train the action-free Entity-JEPA on verified structured-state shards."""
from argparse import ArgumentParser
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .ac_ejepa import ARCHITECTURE_PRESETS, ActionFreeJEPA, CONTEXT, ema_momentum, pretraining_loss
from .entity_data import HORIZON_TICKS, mirror_batch, paired_windows, verify_packed
from .experiment import checksum, snapshot_sources, write_json

SEEDS = (11, 29, 47)


def learning_rate_at_step(lr, step, total_steps, cosine_lr):
    """Compute the optimizer rate from its completed update count."""
    return lr * .5 * (1. + math.cos(math.pi * step / total_steps)) if cosine_lr else lr


def latent_statistics(samples):
    centered = samples.float() - samples.float().mean(0)
    covariance = centered.T @ centered / max(1, len(samples) - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    weights = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
    rank = torch.exp(-(weights * weights.clamp_min(1e-12).log()).sum())
    std = covariance.diagonal().clamp_min(0).sqrt()
    return {"min_dim_std": std.min().item(), "median_dim_std": std.median().item(),
            "effective_rank": rank.item(), "width": std.numel()}


def batches(data, entries, batch_size, random, windows_per_episode, shuffle):
    entries = list(entries)
    if shuffle:
        random.shuffle(entries)
    for entry in entries:
        with np.load(data / entry["file"], allow_pickle=False) as shard:
            states, masks = shard["state"], shard["valid"]
            last_start = states.shape[1] - CONTEXT - max(HORIZON_TICKS)
            if windows_per_episode > last_start + 1:
                raise ValueError("Too many distinct windows requested")
            if shuffle:
                schedule = [(episode, int(start)) for episode in range(len(states))
                            for start in random.choice(last_start + 1, windows_per_episode, replace=False)]
                random.shuffle(schedule)
            else:
                offsets = np.linspace(0, last_start, windows_per_episode, dtype=int)
                schedule = [(episode, int(start)) for episode in range(len(states)) for start in offsets]
            for index in range(0, len(schedule), batch_size):
                group = schedule[index:index + batch_size]
                if len(group) < 2:
                    raise ValueError("A singleton batch cannot support variance estimation; change batch size")
                contexts, targets = zip(*(paired_windows(states[episode], start) for episode, start in group))
                yield (torch.from_numpy(np.stack(contexts)), torch.from_numpy(np.stack(targets)),
                       torch.from_numpy(masks[[episode for episode, _ in group]]))


def preload_split(data, entries, device):
    """Load all shards of a split into contiguous float16/bool tensors once to eliminate per-epoch disk IO."""
    states_list, masks_list = [], []
    for entry in entries:
        with np.load(data / entry["file"], allow_pickle=False) as shard:
            states_list.append(shard["state"])
            masks_list.append(shard["valid"])
    states = torch.from_numpy(np.concatenate(states_list, axis=0)).to(device)
    masks = torch.from_numpy(np.concatenate(masks_list, axis=0)).to(device)
    return states, masks


def preloaded_batches(states, masks, batch_size, random, windows_per_episode, shuffle):
    """Vectorized window sampler over preloaded (N, T, E, F) tensors for high-throughput GPU training."""
    num_episodes, frames = states.shape[:2]
    last_start = frames - CONTEXT - max(HORIZON_TICKS)
    if windows_per_episode > last_start + 1:
        raise ValueError("Too many distinct windows requested")
    if shuffle:
        offsets = np.argsort(random.random((num_episodes, last_start + 1)), axis=1)[:, :windows_per_episode]
        episodes = np.repeat(np.arange(num_episodes), windows_per_episode)
        starts = offsets.ravel()
        order = random.permutation(len(episodes))
        episodes, starts = episodes[order], starts[order]
    else:
        offsets = np.linspace(0, last_start, windows_per_episode, dtype=int)
        episodes = np.repeat(np.arange(num_episodes), windows_per_episode)
        starts = np.tile(offsets, num_episodes)

    device = states.device
    ep_t = torch.as_tensor(episodes, dtype=torch.long, device=device)
    st_t = torch.as_tensor(starts, dtype=torch.long, device=device)
    ctx_grid = torch.arange(CONTEXT, device=device)
    hor_grid = torch.tensor(HORIZON_TICKS, device=device)
    for index in range(0, len(ep_t), batch_size):
        ep = ep_t[index:index + batch_size]
        st = st_t[index:index + batch_size]
        if len(ep) < 2:
            raise ValueError("A singleton batch cannot support variance estimation; change batch size")
        ctx_idx = st[:, None] + ctx_grid[None, :]  # (B, CONTEXT)
        history = states[ep[:, None], ctx_idx]
        # (B, H, CONTEXT)
        tgt_idx = st[:, None, None] + hor_grid[None, :, None] + ctx_grid[None, None, :]
        targets = states[ep[:, None, None], tgt_idx]
        yield history, targets, masks[ep]


def run(data, output, seed, *, smoke=False, epochs=12, batch_size=32, windows=8, cuda=True,
        compile_encoder=True, compile_backend="inductor", resume=False, preset="base",
        preload=False, aux_kinematic_weight=0.0, lr=.0003, cosine_lr=False, reg_weight=.05):
    if seed not in SEEDS or epochs < 1 or batch_size < 2 or windows < 1 or aux_kinematic_weight < 0:
        raise ValueError("Invalid seed, epochs, batch size, window count or aux_kinematic_weight")
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(reg_weight) or reg_weight < 0:
        raise ValueError("Learning rate must be positive and regularization weight must be nonnegative")
    if preset not in ARCHITECTURE_PRESETS:
        raise ValueError(f"Unknown architecture preset: {preset}")
    arch = ARCHITECTURE_PRESETS[preset]
    if cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("The configured CUDA run requires native bf16 support")
    if not smoke and not (cuda and compile_encoder):
        raise ValueError("Full campaign training requires CUDA bf16 and torch.compile")
    if smoke:
        epochs = 2
        windows = 1
    manifest = json.loads((data / "manifest.json").read_text())
    verification = verify_packed(data)
    features = tuple(manifest["features"])
    train = [shard for shard in manifest["shards"] if shard["split"] == "train"]
    validation = [shard for shard in manifest["shards"] if shard["split"] == "validation"]
    if not train or not validation:
        raise ValueError("Train and validation shards are both required")
    if smoke:
        if len(train) != 1 or len(validation) != 1 or len(manifest["shards"]) != 2:
            raise ValueError("Use the verified two-shard pack for the smoke")
    elif not manifest["complete_simulator_corpus"]:
        raise ValueError("Full training requires the complete simulator corpus")
    window_counts = [row["episodes"] * windows for row in train]
    if preload:
        window_counts = [sum(window_counts)]
    total_steps = epochs * sum((count + batch_size - 1) // batch_size for count in window_counts)
    device = torch.device("cuda" if cuda else "cpu")
    source_paths = [Path(__file__).with_name(name) for name in
                    ("train_entity.py", "entity_data.py", "ac_ejepa.py", "experiment.py", "layout.py")]
    protocol = {"seed": seed, "epochs": epochs, "batch_size": batch_size,
               "windows_per_episode": windows, "device": str(device), "torch": torch.__version__,
               "compile_backend": compile_backend if compile_encoder else None, "amp_bf16": cuda, "smoke": smoke,
               "data_verification": verification, "learning_rate": lr, "cosine_lr": cosine_lr,
               "weight_decay": .01,
               "public_match_episodes": manifest["public_match_episodes"], "mirror_probability": .5,
               "gpu": torch.cuda.get_device_name() if cuda else None,
               "numpy": np.__version__, "torch_cuda": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
               "source_sha256": {path.name: checksum(path) for path in source_paths},
               "architecture": {"preset": preset, "width": arch["width"], "heads": arch["heads"],
                                "spatial_layers": arch["layers"], "feedforward": arch["feedforward"]},
               "preload": preload, "aux_kinematic_weight": aux_kinematic_weight,
               "objective": {"prediction": "layer-normalized smooth L1", "regularization": reg_weight,
                             "covariance_multiplier": .04, "variance_hinge_std": 1.,
                             "gradient_clip_norm": 1., "ema_start": .996, "ema_end": .9995}}
    if resume:
        if json.loads((output / "protocol.json").read_text()) != protocol:
            raise ValueError("Resume requires the original seed, data, backend and run configuration")
        if (output / "training_result.json").exists():
            raise FileExistsError("This run is already complete")
        if any(checksum(output / "source" / name) != digest for name, digest in protocol["source_sha256"].items()):
            raise ValueError("Archived training source changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        if snapshot_sources(output / "source", source_paths) != protocol["source_sha256"]:
            raise ValueError("Training source changed during launch")
        write_json(output / "protocol.json", protocol)
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    model = ActionFreeJEPA(
        len(features),
        width=arch["width"],
        heads=arch["heads"],
        layers=arch["layers"],
        feedforward=arch["feedforward"],
        aux_kinematic=aux_kinematic_weight > 0,
    ).to(device)
    preloaded = {
        "train": preload_split(data, train, device),
        "validation": preload_split(data, validation, device),
    } if preload else None
    forward = torch.compile(model, backend=compile_backend, fullgraph=True) if compile_encoder else model
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=.01)
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext()
    started = perf_counter()
    step = 0
    epochs_logged = []
    initial_epoch = 1
    duration_before_resume = 0.
    if resume:
        checkpoints = sorted(output.glob("epoch_*.pt"))
        if checkpoints:
            saved = torch.load(checkpoints[-1], weights_only=True, map_location="cpu")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            random.bit_generator.state = saved["numpy_rng"]
            torch.set_rng_state(saved["torch_rng"])
            if cuda:
                torch.cuda.set_rng_state(saved["cuda_rng"])
            epochs_logged = saved["epoch_history"]
            write_json(output / "epochs.json", epochs_logged)
            duration_before_resume = epochs_logged[-1]["cumulative_seconds"]
            step = saved["optimizer_steps"]
            initial_epoch = saved["epoch"] + 1
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(initial_epoch, epochs + 1):
        epoch_started = perf_counter()
        metrics = {}
        for name, entries, training in (("train", train, True), ("validation", validation, False)):
            split_started = perf_counter()
            model.train(training)
            total_loss = 0.
            term_totals = {"latent": 0., "variance": 0., "covariance": 0.}
            if aux_kinematic_weight > 0:
                term_totals["aux_kinematic"] = 0.
            samples = 0
            ball_latents = []
            iterator = (
                preloaded_batches(*preloaded[name], batch_size, random, windows, training)
                if preloaded is not None else batches(data, entries, batch_size, random, windows, training)
            )
            for history, targets, mask in iterator:
                history = history.float().to(device, non_blocking=True)
                targets = targets.float().to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                if training:
                    selected = torch.rand(history.shape[0], device=device) < .5
                    history, targets = mirror_batch(history, targets, selected)
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training):
                    with amp():
                        predicted, entities = forward(history, mask)
                        target = model.targets(targets, mask)
                    loss, terms = pretraining_loss(predicted, target, entities, mask, regularization=reg_weight)
                    if aux_kinematic_weight > 0:
                        aux_loss = model.kinematic_auxiliary_loss(predicted, targets, mask)
                        loss = loss + aux_kinematic_weight * aux_loss
                        terms["aux_kinematic"] = aux_loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite latent loss in {name}, epoch {epoch}")
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate_at_step(lr, step, total_steps, cosine_lr)
                    optimizer.step()
                    step += 1
                    model.update_target(ema_momentum(step, total_steps))
                else:
                    ball_latents.append(entities[:, 0].detach().float().cpu())
                samples += len(history)
                total_loss += loss.item() * len(history)
                for term in term_totals:
                    term_totals[term] += float(terms[term].detach()) * len(history)
            split_seconds = perf_counter() - split_started
            metrics[name] = {"windows": samples, "loss": total_loss / samples, "seconds": split_seconds,
                             "windows_per_second": samples / split_seconds,
                             "loss_terms": {term: total / samples for term, total in term_totals.items()}}
            if ball_latents:
                metrics[name]["ball_latent"] = latent_statistics(torch.cat(ball_latents))
        metrics.update(epoch=epoch, last_update_learning_rate=optimizer.param_groups[0]["lr"],
                       cumulative_seconds=duration_before_resume + perf_counter() - started,
                       epoch_seconds=perf_counter() - epoch_started,
                       peak_vram_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
                       peak_reserved_vram_bytes=torch.cuda.max_memory_reserved() if cuda else 0)
        if metrics["peak_reserved_vram_bytes"] >= 10_000_000_000:
            raise RuntimeError("Configured run exceeded the 10 GB reserved VRAM limit")
        epochs_logged.append(metrics)
        checkpoint = output / f"epoch_{epoch:03d}.pt"
        partial = output / f".{checkpoint.name}.{os.getpid()}.partial"
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        with partial.open("xb") as file:
            torch.save({"epoch": epoch, "seed": seed, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "features": features,
                        "architecture": protocol["architecture"],
                        "manifest_sha256": verification["manifest_sha256"],
                        "epoch_history": epochs_logged, "optimizer_steps": step,
                        "numpy_rng": random.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if cuda else None}, file)
        partial.rename(checkpoint)
        write_json(output / "epochs.json", epochs_logged)
        print(metrics, flush=True)
    checkpoint = output / f"epoch_{epochs:03d}.pt"
    result = {"steps": step, "wall_seconds": duration_before_resume + perf_counter() - started,
              "final_checkpoint": checkpoint.name, "checkpoint_sha256": checksum(checkpoint),
              "probe_evaluation_complete": False}
    write_json(output / "training_result.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--compile-backend", choices=("inductor", "aot_eager"), default="inductor")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preset", choices=tuple(ARCHITECTURE_PRESETS), default="base")
    parser.add_argument("--preload", action="store_true")
    parser.add_argument("--aux-kinematic-weight", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--reg-weight", type=float, default=.05)
    args = parser.parse_args()
    print(run(args.data, args.output, args.seed, smoke=args.smoke, epochs=args.epochs,
              batch_size=args.batch_size, windows=args.windows, cuda=not args.cpu, compile_encoder=not args.eager,
              compile_backend=args.compile_backend, resume=args.resume, preset=args.preset,
              preload=args.preload, aux_kinematic_weight=args.aux_kinematic_weight,
              lr=args.lr, cosine_lr=args.cosine_lr, reg_weight=args.reg_weight))
