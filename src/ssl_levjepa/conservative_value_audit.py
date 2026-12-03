"""Compare fixed fitted-Q predictions with realized returns on the registered live starts."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from .conservative_live import BLOCKS_PER_ARENA, SEGMENTS_PER_BLOCK
from .experiment import checksum, write_json
from .play_data import CONSERVATIVE_REWARD_WEIGHTS, source_episodes, transitions
from .play_evaluation import DIVISIONS, LIVE_ARMS
from .play_fqe import FQE_GAMMA, FittedQ, context, model_values, policy_choices, prefix_support, shared_features
from .play_learning import PlayValue, gated_play
from .train_entity import SEEDS
from .train_play import ARMS, BOOTSTRAP_MARGIN, N_STEP, batch, decision_boundary_rows, load


SECONDS = 15
TERMINAL_SWEEPS = ("fit_round3", "fit_expanded", "fit_decision_boundary", "fit_raw_skip", "fit_paired_replay")


def first_horizon(episode):
    end = episode["decisions"][SECONDS * 2]["timestamp_ns"]
    return {**episode, "duration_s": SECONDS, "decisions": episode["decisions"][:SECONDS * 2],
            **{key: [row for row in episode[key] if row["timestamp_ns"] < end]
               for key in ("frames", "outcome_ticks_100hz", "offense_observations")}}


def read_session(directory, task, decision_boundary=False):
    capture = directory / task["name"]
    protocol = json.loads((capture / "protocol.json").read_text(encoding="utf-8"))
    output, initial_states = [], []
    for episode in source_episodes(capture):
        data, _ = transitions(first_horizon(episode), reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
        discounted = data["reward"] * FQE_GAMMA ** np.arange(SECONDS * 2)
        item = {"episode_id": episode["episode_id"], "layout_seed": episode["layout_seed"],
                "return": float(discounted.sum()), "delivered_play": int(data["action"][0])}
        index = 0
        if decision_boundary:
            eligible = np.flatnonzero((data["hold_before"] == 0) & (data["legal"][:-1].sum(axis=1) > 1))
            first = int(eligible[0]) if len(eligible) else SECONDS * 2
            index = first if len(eligible) else 0
            if len(eligible) and data["previous_play"][index] != 0:
                raise ValueError("The first legal decision did not follow native control")
            item.update(first_choice_tick=first, forced_return=float(discounted[:first].sum()),
                        continuation=FQE_GAMMA ** first if len(eligible) else 0.,
                        delivered_play=int(data["action"][index]))
        output.append(item)
        initial_states.append({key: data[key][index] for key in ("history", "valid", "legal")})
    if ([row["episode_id"] for row in output] != list(range(task["first"], task["first"] + task["episodes"]))
            or [row["layout_seed"] for row in output] != list(range(task["layout_first"], task["layout_first"] + task["episodes"]))):
        raise ValueError(f"Live episode ledger changed in {task['name']}")
    return ({**task, "onnx_sha256": protocol["onnx_sha256"], "results": output}, initial_states)


def summarize(sessions):
    groups = {(division, block): {} for division, _ in DIVISIONS for block in range(BLOCKS_PER_ARENA)}
    fields = ("return", "fqe_at_live_start")
    for row in sessions:
        group = groups[row["division"], row["block"]]
        if row["policy"] in group:
            raise ValueError("Duplicate live arm in fitted-Q audit")
        group[row["policy"]] = [float(np.mean([item[field] for item in row["results"]])) for field in fields]
    if any(set(group) != set(LIVE_ARMS) for group in groups.values()):
        raise ValueError("The fitted-Q audit requires every original live arm")
    values = np.asarray([[group[arm] for arm in LIVE_ARMS] for group in groups.values()])
    values = values.reshape(len(DIVISIONS), -1, len(LIVE_ARMS), len(fields))
    rng = np.random.default_rng(171512)
    draws = np.stack([arena[rng.integers(len(arena), size=(8_000, len(arena)))].mean(1)
                      for arena in values]).mean(0)
    point = values.mean((0, 1))
    report = {}
    for index, arm in enumerate(LIVE_ARMS):
        lo, hi = np.quantile(draws[:, index], [.025, .975], axis=0)
        report[arm] = {field: {"mean": float(point[index, k]), "ci95": [float(lo[k]), float(hi[k])]}
                       for k, field in enumerate(fields)}
    learned = [i for i, arm in enumerate(LIVE_ARMS) if arm not in ("native", "native_repeat", "fixed")]
    difference = draws[:, learned, 1].mean(axis=1) - draws[:, learned, 0].mean(axis=1)
    gap = float(point[learned, 1].mean() - point[learned, 0].mean())
    return report, {"fqe_minus_return": gap, "ci95": np.quantile(difference, [.025, .975]).tolist()}


def diagnostics(sessions, metrics, validation_estimates, gap):
    arms = sorted(validation_estimates)
    realized = {arm: metrics[arm]["return"]["mean"] for arm in arms}
    estimates = {"validation": validation_estimates,
                 "live_start": {arm: metrics[arm]["fqe_at_live_start"]["mean"] for arm in arms}}
    comparisons = list(combinations(arms, 2))
    matches = {name: sum(int(np.sign(scores[a] - scores[b]) == np.sign(realized[a] - realized[b]))
                         for a, b in comparisons) for name, scores in estimates.items()}
    starts = [item for session in sessions for item in session["results"]]
    return {"learned_mean_gap": gap, "policy_pair_count": len(comparisons), "policy_order_matches": matches,
            "first_plays_compared": len(starts),
            "first_play_mismatches": sum(item["expected_first_play"] != item["delivered_play"] for item in starts)}


def boundary_validation_value(nuisance, validation, choices, weights):
    free = (validation["hold_before"] == 0) & (validation["legal"][:, :-1].sum(dim=-1) > 1)
    has_choice = free.any(dim=1)
    first = free.long().argmax(dim=1)
    ticks = torch.arange(free.shape[1], device=free.device)
    prefix_mask = (ticks < first[:, None]) | ~has_choice[:, None]
    prefix = (validation["reward"] * FQE_GAMMA ** ticks * prefix_mask).sum(dim=1)
    rows = torch.arange(len(first), device=free.device)
    value = (nuisance.validation_x[rows, first] @ weights).gather(-1, choices[rows, first, None]).flatten()
    return (prefix + FQE_GAMMA ** first * value * has_choice).mean().item()


@torch.inference_mode()
def audit(run, output, workers, decision_boundary=False):
    live_path = run / "live/results.json"
    sweep_path = run / "fit_round3/results.json"
    packed = run / "packed_round3"
    live = json.loads(live_path.read_text(encoding="utf-8"))
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    if (checksum(packed / "manifest.json") != sweep["manifest_sha256"]
            or sweep["fqe"]["step_discount"] != FQE_GAMMA
            or live["matched_segments_per_arm"] != len(DIVISIONS) * BLOCKS_PER_ARENA * SEGMENTS_PER_BLOCK):
        raise ValueError("The archived rollout budget or fitted-Q training protocol differs")
    tasks = [{key: row[key] for key in ("name", "policy", "division", "block", "episodes", "first", "layout_first")}
             for row in live["sessions"]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        observations = list(pool.map(lambda task: read_session(live_path.parent, task, decision_boundary), tasks))
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    packed_splits = load(packed, device)
    training, validation = packed_splits["train"], packed_splits["validation"]
    targets = decision_boundary_rows(training, gamma=FQE_GAMMA) if decision_boundary else None
    nuisance = FittedQ(training, validation, decision_targets=targets)
    train_policy_inputs = (training["legal"], *context(training))
    validation_policy_inputs = (validation["legal"], *context(validation))
    validation_estimates = {}
    overlap = {}
    for arm in LIVE_ARMS:
        records = [(row, inputs) for row, inputs in observations if row["policy"] == arm]
        samples = [state for _, inputs in records for state in inputs]
        live_rows = {key: torch.as_tensor(np.stack([row[key] for row in samples]), device=device).unsqueeze(1)
                     for key in ("history", "valid", "legal")}
        live_rows["previous_play"] = live_rows["hold_before"] = torch.zeros((len(samples), 0), dtype=torch.long, device=device)
        if decision_boundary:
            live_rows["time_remaining"] = torch.as_tensor(
                [[1 - item["first_choice_tick"] / (SECONDS * 2)] for row, _ in records for item in row["results"]],
                dtype=live_rows["history"].dtype, device=device)
        live_actions = torch.zeros(len(samples), dtype=torch.long, device=device)
        if arm in sweep["members"]:
            member = sweep["members"][arm]
            if any(row["onnx_sha256"] != member["export"]["model_sha256"] for row, _ in records):
                raise ValueError(f"The live campaign used a different graph for {arm}")
            selected = member["selected"]
            checkpoint = sweep_path.parent / "candidates" / selected["candidate"] / "best.pt"
            if checksum(checkpoint) != selected["checkpoint_sha256"]:
                raise ValueError(f"The fitted-Q model changed for {arm}")
            model = PlayValue.from_checkpoint(torch.load(checkpoint, weights_only=True, map_location="cpu")).eval().to(device)
            def choose(rows, policy_inputs):
                return policy_choices(model_values(rows, model), *policy_inputs, selected["margin"])
            train_choices = choose(training, train_policy_inputs)
            val_choices = choose(validation, validation_policy_inputs)
            live_actions = choose(live_rows, (live_rows["legal"], *context(live_rows))).squeeze(1)
            validation_estimates[arm] = selected["fqe_initial_value"]
            overlap[arm] = prefix_support(validation["action"], val_choices[:, :-1], validation["propensity"])
        else:
            train_choices = torch.zeros_like(training["legal"][..., 0], dtype=torch.long)
            val_choices = None
        weights = nuisance.fit_weights(train_choices)
        if val_choices is not None:
            if decision_boundary:
                validation_estimates[arm] = boundary_validation_value(nuisance, validation, val_choices, weights)
            else:
                registered = (nuisance.validation_x[:, 0] @ weights).gather(-1, val_choices[:, :1]).mean().item()
                if abs(registered - validation_estimates[arm]) > 1e-6:
                    raise ValueError(f"Cannot reproduce held-out fitted-Q prediction for {arm}")
        fitted = nuisance.transform(shared_features(live_rows)[:, 0]) @ weights
        predicted = fitted.gather(-1, live_actions[:, None]).flatten().tolist()
        telemetry = (item for row, _ in records for item in row["results"])
        for item, action, initial in zip(telemetry, live_actions.tolist(), predicted, strict=True):
            if decision_boundary:
                initial = item["forced_return"] + initial * item["continuation"]
            item.update(expected_first_play=action, fqe_at_live_start=initial)
        print(f"Verified {arm} on {len(samples)} original live starts", flush=True)
    sessions = [row for row, _ in observations]
    metrics, gap = summarize(sessions)
    validation_key = "decision_validation_estimates" if decision_boundary else "original_validation_estimates"
    write_json(output, {"live_results_sha256": checksum(live_path), "sweep_sha256": checksum(sweep_path),
                        "duration_s": SECONDS, "discount": FQE_GAMMA, "decision_boundary": decision_boundary,
                        validation_key: validation_estimates,
                        "logged_validation_prefix_support": overlap,
                        "sessions": sessions, "metrics": metrics,
                        "diagnostics": diagnostics(sessions, metrics, validation_estimates, gap)})


@torch.inference_mode()
def terminal_target_audit(run, output):
    """Evaluate all selected checkpoints on the same observed, non-bootstrapped targets."""
    packed = run / "packed_round3"
    manifest_path = packed / "manifest.json"
    manifest_hash = checksum(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sessions = [row for row in manifest["shards"] if row["split"] == "validation"]
    episode_ids = [episode for session in sessions for episode in session["episode_ids"]]
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load(packed, device)["validation"]
    episode, tick = (rows["discount"] == 0).nonzero(as_tuple=True)
    count = len(episode)
    expected = len(episode_ids) * N_STEP
    if count != expected or rows["action"].shape[0] != len(episode_ids):
        raise ValueError("The common terminal target audit needs every held-out three-tick suffix")
    indexes = episode * rows["action"].shape[1] + tick
    history, valid, legal, actions, _, _, targets, _, _, _, _ = batch(rows, indexes, None)
    eligible = (rows["legal"][episode, tick].sum(dim=1) > 1) & (rows["hold_before"][episode, tick] == 0)
    reward_event = targets.abs() > 1e-8
    block = np.repeat(np.arange(len(sessions)), [len(session["episode_ids"]) for session in sessions])
    blocks = block[episode.cpu().numpy()]
    random = np.random.default_rng(171503)
    sampled_blocks = random.integers(len(sessions), size=(8_000, len(sessions)))
    totals = np.bincount(blocks, minlength=len(sessions))
    record = {"dataset_sha256": manifest_hash, "targets": count, "validation_free_choices": int(eligible.sum()),
              "nonzero_reward_targets": int(reward_event.sum()),
              "targets_by_session": dict(zip((row["name"] for row in sessions), totals.tolist(), strict=True)),
              "sweeps": {}}
    for sweep_name in TERMINAL_SWEEPS:
        sweep = run / sweep_name
        result_path = sweep / "results.json"
        ledger = json.loads(result_path.read_text(encoding="utf-8"))
        if ledger["manifest_sha256"] != manifest_hash or set(ledger["members"]) != set(LIVE_ARMS[3:]):
            raise ValueError(f"Selected checkpoints came from a different validation corpus in {sweep_name}")
        scores, differences = {}, {}
        losses = {}
        for arm, member in ledger["members"].items():
            selected = member["selected"]
            checkpoint = sweep / "candidates" / selected["candidate"] / "best.pt"
            digest = checksum(checkpoint)
            if digest != selected["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint identity changed for {sweep_name}/{arm}")
            model = PlayValue.from_checkpoint(torch.load(checkpoint, weights_only=True, map_location="cpu")).eval().to(device)
            q = model(history, valid, legal)[0].gather(-1, actions[:, None]).flatten()
            error = torch.nn.functional.smooth_l1_loss(q.float(), targets.float(), reduction="none")
            losses[arm] = error.cpu().numpy()
            scores[arm] = {"checkpoint_sha256": digest, "huber": error.mean().item(),
                           "free_choice_huber": error[eligible].mean().item() if eligible.any() else None,
                           "reward_event_huber": error[reward_event].mean().item() if reward_event.any() else None}
        for seed in SEEDS:
            diffs = {}
            for control in ARMS[1:]:
                difference = losses[f"pretrained_{seed}"] - losses[f"{control}_{seed}"]
                sums = np.bincount(blocks, weights=difference, minlength=len(sessions))
                drawn = sums[sampled_blocks].sum(axis=1) / totals[sampled_blocks].sum(axis=1)
                diffs[control] = {"delta": float(difference.mean()), "ci95": np.quantile(drawn, [.025, .975]).tolist()}
            differences[str(seed)] = diffs
        record["sweeps"][sweep_name] = {"results_sha256": checksum(result_path), "scores": scores,
                                         "pretrained_minus_control": differences}
        print(f"Verified common targets for {sweep_name}", flush=True)
    write_json(output, record)


@torch.inference_mode()
def bootstrap_margin_audit(run, output):
    """Count changed bootstrap choices on the fixed raw-state sweep."""
    packed = run / "packed_round3"
    sweep = run / "fit_raw_skip"
    path = sweep / "results.json"
    ledger = json.loads(path.read_text(encoding="utf-8"))
    manifest_hash = checksum(packed / "manifest.json")
    if ledger["manifest_sha256"] != manifest_hash:
        raise ValueError("Fixed bootstrap reference sweep uses a different corpus")
    torch.set_num_threads(2)
    rows = load(packed, torch.device("cpu"))["validation"]
    indexes = (rows["discount"].flatten() > 0).nonzero(as_tuple=True)[0]
    members = {}
    for arm, member in ledger["members"].items():
        selected = member["selected"]
        checkpoint = sweep / "candidates" / selected["candidate"] / "best.pt"
        digest = checksum(checkpoint)
        if digest != selected["checkpoint_sha256"]:
            raise ValueError(f"Bootstrap reference model changed for {arm}")
        model = PlayValue.from_checkpoint(torch.load(checkpoint, weights_only=True, map_location="cpu")).eval()
        changed, free = 0, 0
        for index in indexes.split(256):
            *_, history, valid, legal, reference = batch(rows, index, None, with_bootstrap_reference=True)
            q = model(history, valid, legal)[0]
            choices = gated_play(q, legal, reference, BOOTSTRAP_MARGIN)
            changed += int((choices != q.argmax(dim=-1)).sum())
            free += int((legal.sum(dim=-1) > 1).sum())
        members[arm] = {"checkpoint_sha256": digest, "changed": changed,
                        "multiaction_bootstraps": free, "total_bootstraps": len(indexes)}
    write_json(output, {"reference_sha256": checksum(path), "manifest_sha256": manifest_hash,
                        "margin": BOOTSTRAP_MARGIN, "members": members})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    audits = parser.add_mutually_exclusive_group()
    audits.add_argument("--decision-boundary", action="store_true")
    audits.add_argument("--terminal-targets", action="store_true")
    audits.add_argument("--bootstrap-margin", action="store_true")
    args = vars(parser.parse_args())
    if args.pop("terminal_targets"):
        terminal_target_audit(args["run"], args["output"])
    elif args.pop("bootstrap_margin"):
        bootstrap_margin_audit(args["run"], args["output"])
    else:
        audit(**args)


if __name__ == "__main__":
    main()
