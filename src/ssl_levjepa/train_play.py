"""Train matched play selectors on whole-session-disjoint 2 Hz transitions."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .entity_data import mirror_batch
from .experiment import checksum, write_json
from .conservative_campaign import schedule_round, verify_dagger_protocol
from .play_campaign import ROSTERS, exploration_plan
from .play_data import (ATTACK_BALANCED_REWARD_WEIGHTS, CONSERVATIVE_REWARD_WEIGHTS,
                        DENSE_TACTICAL_REWARD_WEIGHTS, REWARD_WEIGHTS,
                        source_episodes, transitions, verify_hold)
from .play_learning import PlayLearner
from .train_entity import SEEDS


ARMS = ("pretrained", "random_encoder", "raw_state")
GAMMA = .97
N_STEP = 3
ADVANTAGE_WEIGHT = .15
ADVANTAGE_BATCH_INTERVAL = 16
BOOTSTRAP_MARGIN = .075


def pack(captures, output):
    roots = [captures] if isinstance(captures, Path) else captures
    planned = [(root, json.loads((root / "schedule.json").read_text(encoding="utf-8"))) for root in roots]
    rounds = [plan.get("round", 0) for _, plan in planned]
    if rounds not in ([0], [1], [1, 2], [1, 2, 3], [1, 2, 3, 4]):
        raise ValueError("Aggregate the registered exploration rounds in capture order")
    for (_, plan), phase in zip(planned, rounds, strict=True):
        expected = list(schedule_round(phase) if phase else exploration_plan())
        if plan["schedule"] != expected:
            raise ValueError("Training requires the registered session-separated exploration plan")
    weights = CONSERVATIVE_REWARD_WEIGHTS if rounds[0] else REWARD_WEIGHTS
    output.mkdir(parents=True, exist_ok=False)
    entries, seen = [], set()
    for root, plan, task in ((root, plan, job) for root, plan in planned for job in plan["schedule"]):
        directory = root / task["name"]
        protocol_path = directory / "protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if plan["round"] == 4:
            verify_dagger_protocol(protocol, task, plan)
        elif (protocol["autoref_mode"] != "ACTIVE" or protocol["division"] != task["division"]
                or protocol["build_sha256"] != plan["build_sha256"]
                or protocol["onnx_sha256"] != plan.get("graph_sha256")):
            raise ValueError("Training requires the registered arena and active-referee build")
        if rounds[0] and plan["round"] < 4 and (protocol["controller_sha256"] != plan["controller_sha256"]
                          or protocol["duration_s"] != task["seconds"] or protocol["roster"] != task["roster"]
                          or protocol["hold_ticks"] != (1 if plan["round"] == 1 else 4)
                          or protocol["temperature"] != plan["temperature"]
                          or protocol["advantage_margin"] != plan["advantage_margin"]):
            raise ValueError("Exploration capture differs from the registered behavior policy")
        records = list(source_episodes(directory))
        identities = [episode["episode_id"] for episode in records]
        if (identities != list(range(task["first"], task["first"] + task["episodes"])) or seen.intersection(identities)
                or any(episode["roster"] != task["roster"] or episode["fixed_play"] != task["play"] for episode in records)):
            raise ValueError("Missing, duplicate, or mixed-policy exploration episode")
        seen.update(identities)
        if rounds[0]:
            for record in records:
                verify_hold(record, uniform=plan["round"] == 1)
        rows = [transitions(record, reward_weights=weights)[0] for record in records]
        path = output / f"{task['name']}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, episode_id=np.asarray(identities),
                                **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
        entry = {**task, "round": plan.get("round", 0), "file": path.name, "sha256": checksum(path), "episode_ids": identities,
                 "transitions": sum(len(row["action"]) for row in rows),
                 "action_counts": np.bincount(np.concatenate([row["action"] for row in rows]), minlength=6).tolist(),
                 "moving_initial_histories": sum(bool(np.ptp(row["history"][0, :, :, :2], axis=0).any()) for row in rows),
                 "protocol_sha256": checksum(protocol_path), "source_sha256": checksum(directory / "episodes.jsonl")}
        if rounds[0]:
            decisions = [decision for record in records for decision in record["decisions"]]
            entry["sticky_starts"] = sum(not decision["hold_before"] and bool(decision["hold_after"]) for decision in decisions)
            entry["selector_calls"] = sum("latency_ms" in decision for decision in decisions)
            entry["selector_fallbacks"] = sum(bool(decision.get("fallback")) for decision in decisions)
        entries.append(entry)
    sources = [checksum(root / "schedule.json") for root, _ in planned]
    write_json(output / "manifest.json", {"schema": "play-transitions-v2" if rounds[0] else "play-transitions-v1", "shards": entries,
                                          "source_schedule_sha256": sources if rounds[0] else sources[0], "reward_weights": weights,
                                          "reward_term_fields": list(weights)})


def multistep(reward, done, gamma=GAMMA, steps=N_STEP):
    """Build finite-horizon returns without bootstrapping after the logged final transition."""
    if reward.shape != done.shape or not done[-1] or done[:-1].any():
        raise ValueError("A complete segment needs exactly one terminal transition")
    length = len(reward)
    totals = np.zeros(length, dtype=np.float32)
    for offset in range(steps):
        if offset < length:
            totals[:length - offset] += gamma ** offset * reward[offset:]
    end = np.minimum(np.arange(length) + steps, length)
    discount = np.where(end < length, gamma ** steps, 0).astype(np.float32)
    return totals, discount, end


def decision_boundary_rows(rows, gamma=GAMMA):
    """Accumulate each free choice's rewards until the next free choice or segment end."""
    reward, done = rows["reward"], rows["done"]
    if "hold_before" not in rows or done[:, :-1].any() or not done[:, -1].all():
        raise ValueError("Decision-boundary targets require complete sticky episodes")
    ticks = reward.shape[-1]
    clock = torch.arange(ticks, device=reward.device)
    choices = (rows["hold_before"] == 0) & (rows["legal"][:, :-1].sum(dim=-1) > 1)
    next_choice = torch.where(choices, clock, ticks).flip(-1).cummin(-1).values.flip(-1)
    next_choice = torch.cat((next_choice[:, 1:], torch.full_like(next_choice[:, :1], ticks)), dim=-1)
    returns = reward.clone()
    for tick in range(ticks - 2, -1, -1):
        returns[:, tick] += gamma * (~choices[:, tick + 1]) * returns[:, tick + 1]
    discount = (gamma ** (next_choice - clock).float()) * (next_choice < ticks)
    return {**rows, "returns": returns, "discount": discount, "bootstrap": next_choice, "decision_mask": choices}


def load_paired_supervision(root, device):
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = root / "advantages.npz"
    layouts = manifest["layout_seeds"]
    if (manifest["schema"] != "paired-play-advantages-v1" or manifest["split"] != "train" or not layouts
            or len(set(layouts)) != len(layouts) or checksum(path) != manifest["sha256"]):
        raise ValueError("Paired supervision must come from an immutable training-only slate dataset")
    with np.load(path, allow_pickle=False) as source:
        if (source["layout_seed"].tolist() != layouts or source["advantages"].shape != (len(layouts), 5)
                or not np.isfinite(source["advantages"]).all() or source["legal"].shape != (len(layouts), 6)
                or not source["legal"].all()):
            raise ValueError("Paired supervision has missing or ineligible candidate outcomes")
        inputs = tuple(torch.as_tensor(source[key], device=device) for key in ("history", "valid", "legal"))
        target = torch.as_tensor(source["advantages"], device=device)
    return {"inputs": inputs, "target": target, "protocol": {
        "manifest_sha256": checksum(manifest_path), "layout_count": len(layouts),
        "weight": ADVANTAGE_WEIGHT, "batch_interval": ADVANTAGE_BATCH_INTERVAL,
    }}


def paired_advantage_loss(q, target):
    return torch.nn.functional.smooth_l1_loss(q[:, 1:] - q[:, :1], target)


def load(root, device, *, dense_tactical=False, attack_balanced=False):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    weights = {"play-transitions-v1": REWARD_WEIGHTS, "play-transitions-v2": CONSERVATIVE_REWARD_WEIGHTS}.get(manifest["schema"])
    if weights is None or manifest["reward_weights"] != weights:
        raise ValueError("Unknown play-transition schema or reward")
    relabel = dense_tactical or attack_balanced
    if relabel:
        if manifest["schema"] != "play-transitions-v2" or manifest.get("reward_term_fields") != list(CONSERVATIVE_REWARD_WEIGHTS):
            raise ValueError("Dense tactical rewards require play-transitions-v2 shards with reward_terms")
        target_weights = ATTACK_BALANCED_REWARD_WEIGHTS if attack_balanced else DENSE_TACTICAL_REWARD_WEIGHTS
        dense_weights = np.asarray([target_weights[field] for field in manifest["reward_term_fields"]],
                                   dtype=np.float32)
    partitions = {"train": [], "validation": []}
    sessions, identities = set(), set()
    for row in manifest["shards"]:
        file = root / row["file"]
        if checksum(file) != row["sha256"] or row["name"] in sessions or identities.intersection(row["episode_ids"]):
            raise ValueError("Changed dataset shard or leakage across training sessions")
        sessions.add(row["name"])
        identities.update(row["episode_ids"])
        with np.load(file, allow_pickle=False) as source:
            if source["episode_id"].tolist() != row["episode_ids"]:
                raise ValueError("Dataset manifest episode IDs disagree with the shard")
            keys = ("history", "valid", "legal", "action", "reward", "done")
            if manifest["schema"] == "play-transitions-v2":
                keys += ("previous_play", "hold_before", "propensity")
            if relabel:
                keys += ("reward_terms",)
            arrays = {key: source[key] for key in keys}
        if relabel:
            arrays["reward"] = (arrays.pop("reward_terms") @ dense_weights).astype(np.float32)
        for index in range(len(row["episode_ids"])):
            episode = {key: value[index] for key, value in arrays.items()}
            totals, discount, bootstrap = multistep(episode["reward"], episode["done"])
            partitions[row["split"]].append({**episode, "returns": totals, "discount": discount, "bootstrap": bootstrap})
    expected = set((division, roster) for division, roster in ROSTERS)
    for split, rows in partitions.items():
        if {(shard["division"], tuple(shard["roster"])) for shard in manifest["shards"] if shard["split"] == split} != expected:
            raise ValueError("Each split must cover every registered arena and roster")
        partitions[split] = {key: torch.as_tensor(np.stack([row[key] for row in rows]), device=device) for key in rows[0]}
    return partitions


def batch(rows, index, reflection, *, with_bootstrap_reference=False):
    ticks = rows["action"].shape[1]
    episode, tick = index // ticks, index % ticks
    last = rows["bootstrap"][episode, tick]
    h, v, l = (rows[key] for key in ("history", "valid", "legal"))
    action = rows["action"][episode, tick]
    history, immediate, bootstrap = h[episode, tick], h[episode, tick + 1], h[episode, last]
    legal, last_legal = l[episode, tick], l[episode, last]
    if "hold_before" in rows:
        actions = torch.arange(legal.shape[-1], device=index.device)
        held = rows["hold_before"][episode, tick] > 0
        previous = rows["previous_play"][episode, tick]
        legal = legal & (~held[:, None] | (actions == previous[:, None]))
        # A terminal has no logged decision. Its mask must stay native-only.
        last_logged = last.clamp_max(ticks - 1)
        last_held = (last < ticks) & (rows["hold_before"][episode, last_logged] > 0)
        last_play = rows["previous_play"][episode, last_logged]
        last_legal = last_legal & (~last_held[:, None] | (actions == last_play[:, None]))
    if reflection is not None:
        history, future = mirror_batch(history, torch.stack((immediate, bootstrap), 1), reflection)
        immediate, bootstrap = future.unbind(1)
        mirror = torch.tensor([0, 1, 3, 2, 4, 5], device=index.device)
        action = torch.where(reflection, mirror[action], action)
        legal = torch.where(reflection[:, None], legal[:, mirror], legal)
        last_legal = torch.where(reflection[:, None], last_legal[:, mirror], last_legal)
    inputs = (history, v[episode, tick], legal, action, immediate, v[episode, tick + 1],
              rows["returns"][episode, tick], rows["discount"][episode, tick], bootstrap, v[episode, last], last_legal)
    if with_bootstrap_reference:
        if "hold_before" not in rows:
            raise ValueError("Bootstrap references require sticky play metadata")
        reference = torch.where(last < ticks, last_play, 0)
        if reflection is not None:
            reference = torch.where(reflection, mirror[reference], reference)
        return (*inputs, reference)
    return inputs


def run(data, output, arm, seed, stage1, *, epochs=20, batch_size=64, alpha_cql=0., splits=None, resume=False,
        decision_boundary=False, raw_skip=False, paired_supervision=None, hysteresis_bootstrap=False,
        structured_pool=False, decoupled_heads=False, dropout=0., weight_decay=.01,
        latent_weight=.5, reg_weight=.05, normalize_latent=False, freeze_encoder=False,
        dense_tactical=False, attack_balanced=False):
    if seed not in SEEDS or epochs < 1 or batch_size < 2 or not math.isfinite(alpha_cql) or alpha_cql < 0:
        raise ValueError("Invalid play training seed or schedule")
    output.mkdir(parents=True, exist_ok=resume)
    checkpoint, latest = output / "best.pt", output / "resume.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_structured = structured_pool and arm != "raw_state"
    protocol = {"arm": arm, "seed": seed, "epochs": epochs, "batch_size": batch_size, "alpha_cql": alpha_cql,
                "manifest_sha256": checksum(data / "manifest.json"), "stage1_sha256": checksum(stage1) if stage1 else None,
                "device_type": device.type}
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if splits is None:
        splits = load(data, device, dense_tactical=dense_tactical, attack_balanced=attack_balanced)
    if decision_boundary:
        splits = {**splits, "train": decision_boundary_rows(splits["train"])}
        protocol["training_target"] = "next_free_choice"
    if raw_skip:
        protocol["representation"] = "raw_plus_frozen_entity"
    if use_structured:
        protocol["structured_pool"] = True
    if decoupled_heads:
        protocol["decoupled_heads"] = True
    if dropout:
        protocol["dropout"] = dropout
    if weight_decay != .01:
        protocol["weight_decay"] = weight_decay
    if latent_weight != .5:
        protocol["latent_weight"] = latent_weight
    if reg_weight != .05:
        protocol["reg_weight"] = reg_weight
    if normalize_latent:
        protocol["normalize_latent"] = True
    if freeze_encoder:
        protocol["freeze_encoder"] = True
    if attack_balanced:
        protocol["reward_weights"] = ATTACK_BALANCED_REWARD_WEIGHTS
    elif dense_tactical:
        protocol["dense_tactical"] = True
    if paired_supervision is not None:
        protocol["paired_supervision"] = paired_supervision["protocol"]
    if hysteresis_bootstrap:
        if "hold_before" not in splits["train"]:
            raise ValueError("A hysteresis-aware update requires the logged play state")
        protocol["bootstrap_margin"] = BOOTSTRAP_MARGIN
    model = PlayLearner(arm, seed, stage1, raw_skip=raw_skip, structured_pool=use_structured,
                        decoupled_heads=decoupled_heads, dropout=dropout, freeze_encoder=freeze_encoder).to(device)
    encoder = list(model.online.backbone.parameters()) if model.online.backbone is not None else []
    ids = {id(parameter) for parameter in encoder}
    groups = [{"params": [parameter for parameter in model.online.parameters() if id(parameter) not in ids]}]
    if encoder and not raw_skip and not freeze_encoder:
        groups.append({"params": encoder, "lr": .0003 * .05})
    optimizer = torch.optim.AdamW(groups, lr=.0003, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    started, best, previous_seconds, first_epoch = perf_counter(), float("inf"), 0., 1
    epochs_log = []
    if resume and latest.exists():
        saved = torch.load(latest, weights_only=True, map_location="cpu")
        if saved["protocol"] != protocol:
            raise ValueError("Saved play selector training uses a different protocol")
        model.load_state_dict(saved["learner"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        epochs_log, best = saved["epochs_log"], saved["best"]
        previous_seconds = epochs_log[-1]["elapsed_seconds"]
        first_epoch = epochs_log[-1]["epoch"] + 1
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(first_epoch, epochs + 1):
        result = {}
        for split, rows in splits.items():
            training = split == "train"
            use_hysteresis = training and hysteresis_bootstrap
            model.train(training)
            total = rows["action"].numel()
            indexes = torch.randperm(total, device=device) if training else torch.arange(total, device=device)
            sums = {}
            advantage_batches = []
            decision_mask = rows.get("decision_mask")
            if decision_mask is not None:
                decision_mask = decision_mask.flatten()
            with torch.set_grad_enabled(training):
                for index, selected in enumerate(indexes.split(batch_size)):
                    mirror = torch.rand(len(selected), device=device) < .5 if training else None
                    mask = decision_mask[selected] if decision_mask is not None else None
                    inputs = batch(rows, selected, mirror, with_bootstrap_reference=use_hysteresis)
                    loss, terms = model.loss(*inputs, alpha_cql=alpha_cql if training else 0., decision_mask=mask,
                                             bootstrap_margin=BOOTSTRAP_MARGIN if use_hysteresis else None,
                                             latent_weight=latent_weight, reg_weight=reg_weight,
                                             normalize_latent=normalize_latent)
                    if training and paired_supervision is not None and index % ADVANTAGE_BATCH_INTERVAL == 0:
                        q = model.online(*paired_supervision["inputs"])[0]
                        auxiliary = paired_advantage_loss(q, paired_supervision["target"])
                        loss = loss + ADVANTAGE_WEIGHT * auxiliary
                        advantage_batches.append(auxiliary.detach())
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.online.parameters(), 1.)
                        optimizer.step()
                        model.update_target()
                    choice_count = mask.sum() if mask is not None else len(selected)
                    for name, value in {**terms, "objective": loss.detach()}.items():
                        observations = choice_count if name in {"td", "cql"} else len(selected)
                        sums[name] = sums.get(name, 0.) + value * observations
            valid_total = decision_mask.sum() if decision_mask is not None else total
            means = [value / (valid_total if name in {"td", "cql"} else total) for name, value in sums.items()]
            result[split] = dict(zip(sums, torch.stack(means).tolist(), strict=True))
            if advantage_batches:
                result[split]["paired_advantage"] = torch.stack(advantage_batches).mean().item()
            if not all(math.isfinite(value) for value in result[split].values()):
                raise RuntimeError("Nonfinite play training objective")
        if result["validation"]["td"] < best:
            best = result["validation"]["td"]
            temp = output / ".best.pt.partial"
            saved = {"online": model.online.state_dict(), "arm": arm, "seed": seed, "epoch": epoch, "alpha_cql": alpha_cql}
            if raw_skip:
                saved["raw_skip"] = True
            if use_structured:
                saved["structured_pool"] = True
            if decoupled_heads:
                saved["decoupled_heads"] = True
            if dropout:
                saved["dropout"] = dropout
            torch.save(saved, temp)
            temp.replace(checkpoint)
        scheduler.step()
        epochs_log.append({"epoch": epoch, "elapsed_seconds": previous_seconds + perf_counter() - started, **result})
        if resume:
            temporary = output / ".resume.pt.partial"
            torch.save({"protocol": protocol, "learner": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                        "epochs_log": epochs_log, "best": best}, temporary)
            temporary.replace(latest)
        write_json(output / "epochs.json", epochs_log)
        print(epochs_log[-1], flush=True)
    result = {**protocol, "step_discount": GAMMA,
              "n_step": N_STEP, "selection": "minimum validation TD loss", "best_validation_td": best,
              "counts": {name: rows["action"].numel() for name, rows in splits.items()},
              "checkpoint_sha256": checksum(checkpoint), "wall_seconds": previous_seconds + perf_counter() - started,
              "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
              "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None}
    if decision_boundary:
        result["choice_ticks"] = int(splits["train"]["decision_mask"].sum())
    write_json(output / "training.json", result)
    return result


def campaign(data, output, stage1, *, epochs=20, batch_size=64):
    from .export_play import export

    outputs = []
    examples = []
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = checksum(manifest_path)
    for shard in manifest["shards"]:
        if shard["split"] == "validation":
            with np.load(data / shard["file"], allow_pickle=False) as source:
                for index in (0, 10, 20):
                    examples.append(tuple(torch.from_numpy(source[name][0, index:index + 1])
                                          for name in ("history", "valid", "legal")))
    output.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}_{seed}"
            destination = output / "training" / name
            initializer = stage1 / f"seed_{seed}/training/epoch_060.pt" if arm == "pretrained" else None
            training = (json.loads((destination / "training.json").read_text(encoding="utf-8")) if destination.exists()
                        else run(data, destination, arm, seed, initializer, epochs=epochs, batch_size=batch_size))
            checkpoint = destination / "best.pt"
            if (training["checkpoint_sha256"] != checksum(checkpoint) or training["manifest_sha256"] != manifest_hash
                    or training["seed"] != seed or training["arm"] != arm or training["epochs"] != epochs):
                raise ValueError("Incompatible training checkpoint or campaign registration")
            publication = output / "exports" / name
            if publication.exists():
                report = json.loads((publication / "export.json").read_text(encoding="utf-8"))
            else:
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                from .play_learning import PlayValue
                model = PlayValue.from_checkpoint(saved)
                report = export(model, examples, publication, calls=100)
                report["checkpoint_sha256"] = checksum(checkpoint)
                write_json(publication / "export.json", report)
            if (not report["parity_pass"] or report["checkpoint_sha256"] != checksum(checkpoint)
                    or report["model_sha256"] != checksum(publication / "play_selector.onnx")):
                raise ValueError(f"ONNX export does not qualify for live scoring at {publication}")
            outputs.append({"training": training, "export": report})
            write_json(output / "partial_results.json", {"models": outputs})
            print(f"Qualified {name}", flush=True)
    write_json(output / "results.json", {"models": outputs, "manifest_sha256": manifest_hash})


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("pack")
    packing.add_argument("--captures", type=Path, nargs="+", required=True)
    training = commands.add_parser("train")
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--arm", choices=ARMS, required=True)
    training.add_argument("--seed", type=int, choices=SEEDS, required=True)
    training.add_argument("--stage1", type=Path)
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--alpha-cql", type=float, default=0.)
    main_campaign = commands.add_parser("campaign")
    main_campaign.add_argument("--data", type=Path, required=True)
    main_campaign.add_argument("--stage1", type=Path, required=True)
    main_campaign.add_argument("--epochs", type=int, default=20)
    main_campaign.add_argument("--batch-size", type=int, default=64)
    for command in (packing, training, main_campaign):
        command.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    print({"pack": pack, "train": run, "campaign": campaign}[command](**args))


if __name__ == "__main__":
    main()
