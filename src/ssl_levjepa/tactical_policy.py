"""Fit and commission candidate scorers on causal structured-state histories."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
from socket import create_connection

import numpy as np
import torch

from .coordination_sim import episodes_from_trace
from .experiment import checksum, write_json
from .outcome_training import decision_inputs, fit_binary, logged_value, probability, scores
from .pass_history_study import rollout
from .passing_experiment import MS, SUCCESS, simulate_schedule
from .state_collection import read_json_lines
from .state_pretraining import CONTEXT, StateForecaster, convert_history
from .tactical_benchmark import layouts
from .tactical_study import TICKS


MODES = {"raw": "TACTICAL_RAW", "random": "TACTICAL_RANDOM", "pretrained": "TACTICAL_PRETRAINED"}
TARGETS = ("launch", "shot")
DEADLINE_MS = 5
SHOT_MARGIN = .05
LAUNCH_TOLERANCE = .05


def causal_history(frames, decision_ns, context=CONTEXT):
    selected = [row for row in frames if row[0] <= decision_ns - 10 * MS][-context:]
    if len(selected) < context or any(b[0] - a[0] != 50 * MS for a, b in zip(selected, selected[1:])):
        raise ValueError("short_history")
    return selected


def compact_history(rows):
    roster = sorted((b["team"], b["id"]) for b in rows[-1]["robots"])
    frames = []
    for row in rows:
        bots = {(b["team"], b["id"]): b for b in row["robots"]}
        if set(bots) != set(roster):
            raise ValueError("roster_changed")
        frames.append([row["timestamp_ns"], row["ball"]["position_m"] + row["ball"]["velocity_mps"],
                       [bots[key]["pose_m_rad"] + bots[key]["velocity_mps_radps"]
                        + [int(bots[key]["ball_contact"])] for key in roster]])
    return frames, roster, rows[-1]["field_size_m"]


def raw_design(request, frames, roster, field_size):
    # Reuse the candidate geometry and kinematic features at the common 20 Hz cadence.
    history = [{"timestamp_ns": at, "field_size_m": field_size,
                "ball": {"position_m": ball[:3], "velocity_mps": ball[3:]},
                "robots": [{"team": team, "id": bot, "pose_m_rad": vector[:3], "velocity_mps_radps": vector[3:6]}
                           for (team, bot), vector in zip(roster, robots, strict=True)]}
               for at, ball, robots in frames]
    values, _, selected, ids = decision_inputs({**request, "history": history}, include_image_positions=False)
    index = {bot: row for bot, row, eligible in zip(ids, values, selected, strict=True) if eligible}
    return np.stack([index[bot] for bot in request["candidates"]])


class Features:
    def __init__(self, checkpoint):
        loaded = torch.load(checkpoint, weights_only=True, map_location="cpu")
        width = loaded["config"]["width"]
        torch.manual_seed(20261129)
        self.encoders = {key: StateForecaster(width).eval() for key in ("random", "pretrained")}
        self.encoders["pretrained"].load_state_dict(loaded["model"])

    @torch.inference_mode()
    def design(self, request, frames, roster, field_size, variants):
        # Repeat observations to preserve the frozen encoder's input width in the short-context arm.
        if len(frames) != CONTEXT:
            if 2 * len(frames) != CONTEXT:
                raise ValueError("unsupported_context")
            frames = [frame for frame in frames for _ in range(2)]
        raw = raw_design(request, frames, roster, field_size)
        result = {"raw": raw}
        if tuple(variants) == ("raw",):
            return result
        x, mask = convert_history(frames, roster, request["team"])
        entities = {tuple(bot): i for i, bot in enumerate(roster, 1)}
        team = request["team"]
        sender = entities[team, request["sender"]]
        receivers = [entities[team, bot] for bot in request["candidates"]]
        for label in variants:
            if label == "raw":
                continue
            embedding = self.encoders[label].encode(torch.from_numpy(x[None]), torch.from_numpy(mask[None]))[0].numpy()
            anchor = np.broadcast_to(embedding[[0, sender]].ravel(), (len(receivers), 2 * embedding.shape[1]))
            result[label] = np.concatenate((raw, anchor, embedding[receivers]), axis=1)
        return result


def receiver_policy(shot, launch, shot_margin=SHOT_MARGIN, launch_tolerance=LAUNCH_TOLERANCE):
    """Keep native as the default unless estimated upside clears both margins."""
    best = int(np.argmax(shot))
    if best != 0 and shot[best] - shot[0] >= shot_margin and launch[best] >= launch[0] - launch_tolerance:
        return best
    return 0


def event_labels(passing, team_outcome):
    assignment = passing.get("assignment")
    last = passing.get("last_pass", {})
    launch = bool(assignment and last.get("intended_receiver") == assignment["assigned_receiver"]
                  and last.get("sender_has_pass"))
    completion = passing["outcome"] in SUCCESS
    shot = completion and any(row["actor"][0] == passing["team"] and row["timestamp_ns"] >= passing["outcome_ns"]
                              for row in team_outcome["shots"])
    return {"launch": launch, "completion": completion, "shot": shot}


def development_examples(dataset, features, context=CONTEXT):
    index = json.loads((dataset / "dataset_index.json").read_text())
    coverage = defaultdict(Counter)
    examples = []
    for shard in index["shards"]:
        folder = dataset / shard["directory"]
        with gzip.open(folder / "state_20hz.jsonl.gz", "rt", encoding="utf-8") as states:
            pairs = zip(states, read_json_lines(folder / "episodes.jsonl.gz"), strict=True)
            for line, episode in pairs:
                passing = episode["pass_outcome"]
                assignment = passing.get("assignment")
                if assignment is None or passing["missed_ai_ticks"]:
                    continue
                stats = coverage[episode["split"]]
                stats["eligible"] += 1
                state = json.loads(line)
                assert state["episode_id"] == episode["episode_id"]
                try:
                    history = causal_history(state["frames"], assignment["timestamp_ns"], context)
                except ValueError:
                    stats["short_history"] += 1
                    continue
                stats["scored"] += 1
                assert len(assignment["candidates"]) == 2 and assignment["propensity"] == .5
                choice = assignment["candidates"].index(assignment["assigned_receiver"])
                assert assignment["candidates"][0] == assignment["native_receiver"]
                examples.append({"split": episode["split"], "block": episode["block"],
                                 "family": episode["scenario_family"], "choice": choice, "propensity": .5,
                                 **event_labels(passing, episode["team_outcome"]),
                                 "design": features.design(assignment, history, state["roster"], state["field_size_m"], MODES)})
    return examples, coverage


def paired_policy_delta(policy, logged, reward, propensity, groups):
    """Compare the learned and native choices on the same randomized decisions."""
    matched = (policy == logged).astype(float) - (logged == 0).astype(float)
    contribution = matched * reward / propensity
    _, weighted_groups, counts = np.unique(groups, return_inverse=True, return_counts=True)
    totals = np.bincount(weighted_groups, weights=contribution)
    draws = np.random.default_rng(20261129).integers(len(counts), size=(10_000, len(counts)))
    sampled = totals[draws].sum(1) / counts[draws].sum(1)
    return {"difference": float(contribution.mean()),
            "cluster_ci95": np.quantile(sampled, [.025, .975]).tolist()}


def paired_dr_delta(policy, logged, reward, propensity, groups, estimates):
    rows = np.arange(len(policy))
    residual = reward - estimates[rows, logged]
    advantage = estimates[rows, policy] - estimates[:, 0]
    augmented = advantage + ((policy == logged).astype(float) - (logged == 0)) * residual / propensity
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    totals = np.bincount(inverse, weights=augmented)
    draws = np.random.default_rng(20261129).integers(len(counts), size=(10_000, len(counts)))
    samples = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"difference": float(augmented.mean()), "cluster_ci95": np.quantile(samples, [.025, .975]).tolist()}


def fit(dataset, checkpoint, output, *, context=CONTEXT, shot_margin=SHOT_MARGIN):
    features = Features(checkpoint)
    examples, coverage = development_examples(dataset, features, context)
    train = [r for r in examples if r["split"] == "train"]
    validation = [r for r in examples if r["split"] == "validation"]
    if {r["block"] for r in train} & {r["block"] for r in validation}:
        raise ValueError("Training and validation share layout IDs")
    groups = np.array([r["block"] for r in validation])
    logged_actions = np.array([r["choice"] for r in validation])
    propensities = np.array([r["propensity"] for r in validation])
    native = {metric: logged_value(logged_actions == 0, np.array([r[metric] for r in validation]),
                                  propensities, groups) for metric in TARGETS}
    metrics = {"coverage": coverage, "native_off_policy": native, "models": {}}
    for variant in MODES:
        train_taken = np.stack([r["design"][variant][r["choice"]] for r in train])
        candidates = np.stack([r["design"][variant] for r in validation])
        predictions = {}
        report = metrics["models"][variant] = {}
        for target in TARGETS:
            model = fit_binary(train_taken, np.array([r[target] for r in train]), .02)
            np.savez(output / f"{variant}_{target}.npz", center=model[0], scale=model[1], weight=model[2], bias=model[3])
            predicted = probability(candidates, model)
            predictions[target] = predicted
            report[target] = scores(predicted[np.arange(len(validation)), logged_actions],
                                    np.array([r[target] for r in validation]))
        policy_choice = np.array([receiver_policy(shot, launch, shot_margin)
                                  for shot, launch in zip(predictions["shot"], predictions["launch"], strict=True)])
        report["override_count"] = int(policy_choice.sum())
        report["off_policy"] = {metric: logged_value(policy_choice == logged_actions, np.array([r[metric] for r in validation]),
                                                    propensities, groups) for metric in TARGETS}
        report["paired_ips_vs_native"] = {
            metric: paired_policy_delta(policy_choice, logged_actions, np.array([r[metric] for r in validation]),
                                        propensities, groups) for metric in TARGETS}
        report["paired_dr_vs_native"] = {
            metric: paired_dr_delta(policy_choice, logged_actions, np.array([r[metric] for r in validation]),
                                   propensities, groups, predictions[metric]) for metric in TARGETS}
        np.savez_compressed(output / f"{variant}_validation.npz", block=groups, logged_action=logged_actions,
                            propensity=propensities, selected_action=policy_choice,
                            actual_launch=[r["launch"] for r in validation], actual_shot=[r["shot"] for r in validation],
                            predicted_launch=predictions["launch"], predicted_shot=predictions["shot"])
    write_json(output / "offline.json", metrics)
    return metrics


class LiveScorer:
    runtime_device = "cpu"

    def __init__(self, checkpoint, models, *, context=CONTEXT, shot_margin=SHOT_MARGIN):
        self.features = Features(checkpoint)
        self.weights = {}
        self.by_mode = {mode: name for name, mode in MODES.items()}
        self.context = context
        self.shot_margin = shot_margin
        for name in MODES:
            self.weights[name] = {}
            for target in TARGETS:
                with np.load(models / f"{name}_{target}.npz") as data:
                    self.weights[name][target] = tuple(data[k] for k in ("center", "scale", "weight", "bias"))
        robots = [{"team": team, "id": index, "pose_m_rad": [float(index), y, 0.0],
                   "velocity_mps_radps": [0.0, 0.0, 0.0], "ball_contact": False}
                  for team, y in (("BLUE", .5), ("YELLOW", -.5)) for index in range(6)]
        self.warm_request = {
            "timestamp_ns": 800 * MS, "team": "BLUE", "sender": 0, "candidates": [1, 2],
            "pass_targets_field_m": {"1": [1.0, .5], "2": [2.0, .5]},
            "history": [{"timestamp_ns": (11 + 50 * i) * MS, "field_size_m": [12.0, 9.0],
                         "ball": {"position_m": [0.0, 0.0, 0.0], "velocity_mps": [0.0, 0.0, 0.0]},
                         "robots": robots} for i in range(context)],
        }

    def warm_server(self, address):
        """Prime the request handler's own thread before the first timed decision."""
        for mode in self.by_mode:
            request = {**self.warm_request, "mode": mode, "layout": -1}
            payload = (json.dumps(request) + "\n").encode()
            for _ in range(8):
                with create_connection(address, timeout=5) as client:
                    client.sendall(payload)
                    with client.makefile("rb") as response:
                        assert json.loads(response.readline())["receiver"] in request["candidates"]

    def choose(self, request):
        variant = self.by_mode[request["mode"]]
        frames, roster, field = compact_history(request["history"])
        history = causal_history(frames, request["timestamp_ns"], self.context)
        design = self.features.design(request, history, roster, field, (variant,))[variant]
        launch = probability(design, self.weights[variant]["launch"])
        shot = probability(design, self.weights[variant]["shot"])
        choice = receiver_policy(shot, launch, self.shot_margin)
        return {"receiver": request["candidates"][choice], "status": "policy_override" if choice else "policy_native",
                "last_observed_ns": history[-1][0], "predicted_launch": launch.tolist(), "predicted_shot": shot.tolist()}


def live_plan(first, count):
    rng = random.Random(20261129)
    arms = {"native": "NATIVE", **MODES}
    schedule = []
    for layout in layouts(first, count, 2026112901):
        group = [{**layout, "condition": name, "arm": arm, "session": 0, "carry_pass_history": False,
                  "assignment_seed": rng.getrandbits(63)} for name, arm in arms.items()]
        rng.shuffle(group)
        schedule.extend(group)
    return schedule


def summarize_live(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["block"]][row["condition"]] = row
    result = {"layouts": len(groups), "rollouts": len(rows), "arms": {}, "paired_vs_native": {}}
    rng = np.random.default_rng(20261129)
    bootstrap = rng.integers(len(groups), size=(5000, len(groups)))
    outcomes = ("launch", "completion", "shot", "team_control_last_500ms", "turnover")
    for arm in ("native", *MODES):
        entries = [g[arm] for g in groups.values()]
        feedback = [row["assignment"] for row in entries if row["assigned"]]
        statuses = Counter(a["score_status"] for a in feedback)
        attempted = [a["policy_latency_ms"] for a in feedback if a["observed_until_ns"] > 0]
        accepted = [a for a in feedback if a["score_status"] in ("policy_native", "policy_override")]
        assert all(a["policy_latency_ms"] <= DEADLINE_MS for a in accepted)
        result["arms"][arm] = {"scheduled": len(entries), "eligible": len(feedback),
                               "accepted": len(accepted), "attempted": len(attempted),
                               "statuses": statuses, "p50_p95_p99_max_ms": (
                                   np.quantile(attempted, [.5, .95, .99, 1]).tolist() if attempted else []),
                               "missed_ai_ticks": sum(e["missed_ai_ticks"] for e in entries),
                               **{key: sum(e[key] for e in entries) for key in outcomes}}
        if arm == "native":
            continue
        effects = result["paired_vs_native"][arm] = {}
        for key in outcomes:
            deltas = np.array([int(g[arm][key]) - int(g["native"][key]) for g in groups.values()])
            effects[key] = {"delta_per_start": float(deltas.mean()),
                            "95ci": np.quantile(deltas[bootstrap].mean(1), [.025, .975]).tolist()}
    return result


def live(output, checkpoint, models, catalog, lombok, first, count):
    checkpoint_sha = checksum(checkpoint)
    provenance = json.loads((models / "provenance.json").read_text())
    if provenance["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("The scorer and checkpoint were not fitted together")
    output.mkdir(parents=True, exist_ok=False)
    plan = live_plan(first, count)
    sealed = {r["block"] for r in json.loads(catalog.read_text())["layouts"]}
    if any(item["block"] in sealed for item in plan):
        raise ValueError("Commissioning layouts must exclude the locked benchmark")
    write_json(output / "protocol.json", {
        "stage": "commissioning", "primary": "shot at or after a completed assigned pass per scheduled start",
        "context_hz": 20, "frames": CONTEXT, "guard_ms": 10, "deadline_ms": DEADLINE_MS,
        "override_shot_margin": SHOT_MARGIN, "override_launch_tolerance": LAUNCH_TOLERANCE,
        "checkpoint_sha256": checkpoint_sha, "sealed_catalog_sha256": checksum(catalog),
        "weights_sha256": {p.name: checksum(p) for p in sorted(models.glob("*.npz"))},
    })
    simulate_schedule(output, plan, lombok, TICKS, policy_factory=lambda: LiveScorer(checkpoint, models))
    result = []
    for (frames, trace), item in zip(episodes_from_trace(output / "rollouts.jsonl.gz"), plan, strict=True):
        row = rollout(frames, trace, item)
        row.update(event_labels(row, row))
        result.append(row)
    fingerprints = defaultdict(set)
    for row in result:
        fingerprints[row["block"]].add(row["initial_hash"])
    assert all(len(key) == 1 for key in fingerprints.values())
    write_json(output / "outcomes.json", result)
    return summarize_live(result)


def main():
    parser = ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="action", required=True)
    train = command.add_parser("fit")
    test = command.add_parser("live")
    for stage in (train, test):
        stage.add_argument("--output", type=Path, required=True)
        stage.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--dataset", type=Path, required=True)
    test.add_argument("--models", type=Path, required=True)
    test.add_argument("--catalog", type=Path, required=True)
    test.add_argument("--lombok", type=Path, required=True)
    test.add_argument("--first", type=int, default=60000)
    test.add_argument("--layouts", type=int, default=60)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.action == "fit":
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "provenance.json", {"checkpoint_sha256": checksum(args.checkpoint),
                   "dataset_index_sha256": checksum(args.dataset / "dataset_index.json"), "regularization": .02})
        metrics = fit(args.dataset, args.checkpoint, args.output)
    else:
        if args.first < 60000 or args.layouts < 1:
            parser.error("Commissioning layouts require first >= 60000 and a positive layout count")
        metrics = live(args.output.resolve(), args.checkpoint, args.models, args.catalog, args.lombok, args.first, args.layouts)
        write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
