"""Validation-only fixed selection and session-bootstrap live policy comparison."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .play_campaign import EVALUATION_FIELDS, summarize_smoke
from .play_learning import PLAYS
from .play_rollout import capture, capture_with_retry
from .train_entity import SEEDS
from .train_play import ARMS


DIVISIONS = (("DIV_B", 6), ("DIV_A", 11))
LIVE_ARMS = ("native", "native_repeat", "fixed", *(f"{arm}_{seed}" for arm in ARMS for seed in SEEDS))
LIVE_JVM_PROCESSORS = 4


def fixed_schedule():
    for index, (division, count) in enumerate(DIVISIONS):
        for play in range(len(PLAYS)):
            yield {"name": f"fixed_{division}_{play}", "division": division, "roster": [count, count],
                   "first": 80000 + index * 500 + play * 8, "episodes": 5, "seconds": 15, "play": play}


def live_schedule(fixed):
    rng = np.random.default_rng(150020)
    for index, (division, count) in enumerate(DIVISIONS):
        for block in range(5):
            order = rng.permutation(LIVE_ARMS)
            for slot, policy in enumerate(order):
                yield {"name": f"live_{division}_{block}_{policy}", "policy": str(policy), "block": block,
                       "division": division, "roster": [count, count], "first": 90000 + index * 1000 + block * 60 + slot * 3,
                       "episodes": 3, "seconds": 20, "play": fixed if policy == "fixed" else 0}


def capture_stage(root, tasks, classes, java, controller, workers, port, exports=None, *, policy_margins=None,
                  reward_weights=None, learned_arms=LIVE_ARMS[3:]):
    root.mkdir(parents=True, exist_ok=True)
    graph_names = sorted({task["policy"] for task in tasks if task.get("policy") in learned_arms})
    graphs = {name: exports / name / "play_selector.onnx" for name in graph_names}
    registered = {"schedule": tasks, "build_sha256": checksum(classes.parent / "build.json"),
                  "controller_sha256": checksum(controller), "model_sha256": {name: checksum(path) for name, path in graphs.items()}}
    paired = all("layout_first" in task for task in tasks)
    cpu_threads = 2 if paired else LIVE_JVM_PROCESSORS if graph_names else None
    if cpu_threads is not None:
        registered["jvm_active_processor_count"] = cpu_threads
    if policy_margins is not None:
        if set(policy_margins) != set(graph_names):
            raise ValueError("Each learned arm needs its registered deployment margin")
        registered["deployment"] = {"margin_by_arm": policy_margins, "hold_ticks": [3, 4]}
    if reward_weights is not None:
        registered["reward_weights"] = reward_weights
    manifest = root / "schedule.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != registered:
            raise ValueError("Existing evaluation schedule or checkpoints differ")
    else:
        write_json(manifest, registered)

    def work(job):
        index, task = job
        destination = root / task["name"]
        graph = graphs.get(task.get("policy"))
        hold = 4 if graph is not None and policy_margins is not None else 1
        margin = policy_margins[task["policy"]] if hold == 4 else 0.
        if paired or not destination.exists():
            options = {key: value for key, value in task.items() if key not in ("name", "policy", "block")}
            record = capture_with_retry if paired else capture
            record(destination, classes, java, controller, port=port + index * 10,
                   onnx=graph, learned=graph is not None, cpu_threads=cpu_threads, hold_ticks=hold, margin=margin, **options)
        evidence = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
        if (evidence["onnx_sha256"] != registered["model_sha256"].get(task.get("policy"))
                or evidence["autoref_mode"] != "ACTIVE" or evidence["build_sha256"] != registered["build_sha256"]
                or evidence.get("jvm_active_processor_count") != cpu_threads
                or evidence.get("advantage_margin", 0.) != margin or evidence.get("hold_ticks", 1) != hold):
            raise ValueError("Simulation used a different policy checkpoint")
        result = summarize_smoke([destination], reward_weights=reward_weights, verify_sticky=hold == 4)
        if [row["episode_id"] for row in result["per_episode"]] != list(range(task["first"], task["first"] + task["episodes"])):
            raise ValueError("Evaluation episode schedule differed")
        if "layout_first" in task and [row["layout_seed"] for row in result["per_episode"]] != list(
                range(task["layout_first"], task["layout_first"] + task["episodes"])):
            raise ValueError("Evaluation layout seeds differ from the paired schedule")
        print(f"Verified {task['name']}", flush=True)
        return {**task, "metrics": result}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, enumerate(tasks)))


def select_fixed(rows):
    by_play = defaultdict(list)
    for run in rows:
        by_play[run["play"]].append(float(np.mean([row["episode_reward"] for row in run["metrics"]["per_episode"]])))
    if set(by_play) != set(range(len(PLAYS))) or any(len(scores) != len(DIVISIONS) for scores in by_play.values()):
        raise ValueError("Each fixed play requires validation in both arenas")
    scores = {play: float(np.mean(values)) for play, values in by_play.items()}
    chosen = max(sorted(scores), key=scores.get)
    return {"chosen_play": chosen, "chosen_name": PLAYS[chosen], "reward_by_play": scores,
            "selection": "highest equal-arena mean validation return, lowest index breaks ties", "validation": rows}


def summarize_live(rows, *, live_arms=LIVE_ARMS, seed_arms=ARMS, goal_difference=False):
    fields = (*EVALUATION_FIELDS, "episode_reward")
    if goal_difference:
        fields += ("goal_difference",)
    groups, inference_by_arm, choices_by_arm = defaultdict(dict), defaultdict(list), defaultdict(list)
    paired, switch_pairs = defaultdict(dict), defaultdict(list)
    seen = set()
    for row in rows:
        results = row["metrics"]["per_episode"]
        ids = {episode["episode_id"] for episode in results}
        key = row["division"], row["block"]
        if (row["seconds"] != 20 or len(ids) != row["episodes"] or seen.intersection(ids)
                or row["policy"] in groups[key]):
            raise ValueError("Incomplete full-length live policy cohort")
        seen.update(ids)
        if goal_difference:
            results = [{**episode, "goal_difference": episode["goals"] - episode["opponent_goals"]}
                       for episode in results]
        groups[key][row["policy"]] = [float(np.mean([episode[field] for episode in results])) for field in fields]
        inference_by_arm[row["policy"]].extend(episode for episode in results if "inference_ms" in episode)
        choices_by_arm[row["policy"]].extend(episode["plays_on_eligible_ticks"] for episode in results)
        switch_pairs[row["policy"]].extend((episode["non_native_switches"], episode["eligible_switch_pairs"]) for episode in results)
        for episode in results:
            if "layout_first" in row:
                paired[row["division"], row["block"], episode["layout_seed"]][row["policy"]] = episode["initial_kinematics_sha256"]
    block_counts = [sum(key[0] == division for key in groups) for division, _ in DIVISIONS]
    if len(set(block_counts)) != 1 or not block_counts[0] or any(set(group) != set(live_arms) for group in groups.values()):
        raise ValueError("Every live session block must contain every registered arm")
    if paired and any(set(group) != set(live_arms) for group in paired.values()):
        raise ValueError("Every paired layout seed needs an observed start in every arm")
    per_arena = block_counts[0]
    blocks = np.asarray([[group[arm] for arm in live_arms] for division, _ in DIVISIONS
                         for key, group in sorted(groups.items()) if key[0] == division]).reshape(2, per_arena, len(live_arms), -1)
    rng = np.random.default_rng(151200)
    sampled = np.stack([arena[rng.integers(per_arena, size=(8000, per_arena))].mean(1) for arena in blocks]).mean(0)
    point = blocks.mean(axis=(0, 1))
    native_indices = [live_arms.index(name) for name in ("native", "native_repeat")]
    native = point[native_indices].mean(0)
    reference = sampled[:, native_indices].mean(1)
    comparisons, inference = {}, {}
    for index, arm in enumerate(live_arms):
        intervals = np.quantile(sampled[:, index] - reference, [.025, .975], axis=0).T.tolist()
        means = np.quantile(sampled[:, index], [.025, .975], axis=0).T.tolist()
        comparisons[arm] = {field: {"mean": float(point[index, k]), "delta_vs_native": float(point[index, k] - native[k]),
                                    "mean_ci95": means[k], "session_ci95": intervals[k],
                                    "mean_by_division": {division: float(blocks[arena, :, index, k].mean())
                                                         for arena, (division, _) in enumerate(DIVISIONS)}}
                            for k, field in enumerate(fields)}
        samples = inference_by_arm[arm]
        latencies = [ms for episode in samples for ms in episode["inference_ms"]]
        if latencies:
            fallback = sum(episode["fallbacks"] for episode in samples)
            inference[arm] = {"eligible": len(latencies), "fallbacks": fallback, "fallback_rate": fallback / len(latencies),
                              "ms_p50_p95_p99": np.quantile(latencies, [.5, .95, .99]).tolist()}
    seed_means, arm_indexes = {}, {}
    for arm in seed_arms:
        indexes = [live_arms.index(f"{arm}_{seed}") for seed in SEEDS]
        arm_indexes[arm] = indexes
        aggregate = sampled[:, indexes].mean(1)
        intervals = np.quantile(aggregate - reference, [.025, .975], axis=0).T.tolist()
        seed_means[arm] = {field: {"mean": float(point[indexes, k].mean()),
                                  "delta_vs_native": float(point[indexes, k].mean() - native[k]),
                                  "session_ci95": intervals[k]} for k, field in enumerate(fields)}
    contrasts = {}
    for control in seed_arms[1:]:
        matching_seeds = np.asarray(arm_indexes[seed_arms[0]]), np.asarray(arm_indexes[control])
        left, right = matching_seeds
        delta = (point[left] - point[right]).mean(0)
        intervals = np.quantile((sampled[:, left] - sampled[:, right]).mean(1), [.025, .975], axis=0).T.tolist()
        contrasts[control] = {field: {"delta": float(delta[k]), "session_ci95": intervals[k]}
                              for k, field in enumerate(fields)}
    return {"episodes": sum(row["episodes"] for row in rows), "session_blocks": len(groups),
            "session_bootstrap_draws": len(sampled), "policy_metrics": comparisons, "seed_mean_metrics": seed_means,
            "pretrained_minus_matched_control": contrasts,
            "inference_by_arm": inference,
            "paired_layout_starts": len(paired), "paired_exact_initial_kinematics": sum(len(set(group.values())) == 1 for group in paired.values()),
            "switch_counts_by_arm": {arm: dict(zip(("non_native_switches", "eligible_adjacent_pairs"), np.asarray(pairs).sum(0).tolist(), strict=True))
                                     for arm, pairs in switch_pairs.items()},
            "plays_on_eligible_ticks_by_arm": {arm: np.asarray(choices).sum(0).tolist() for arm, choices in choices_by_arm.items()},
            "sessions": rows}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fixed", "live"), required=True)
    parser.add_argument("--fixed-result", type=Path)
    parser.add_argument("--exports", type=Path)
    for name in ("classes", "java", "controller", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--port", type=int, default=14700)
    args = parser.parse_args()
    if args.stage == "live" and (args.fixed_result is None or args.exports is None):
        parser.error("Live evaluation requires fixed validation results and all nine ONNX exports")
    chosen = json.loads(args.fixed_result.read_text(encoding="utf-8"))["chosen_play"] if args.fixed_result else None
    tasks = list(fixed_schedule() if args.stage == "fixed" else live_schedule(chosen))
    rows = capture_stage(args.output, tasks, args.classes, args.java, args.controller, args.workers, args.port, args.exports)
    result = select_fixed(rows) if args.stage == "fixed" else summarize_live(rows)
    write_json(args.output / "results.json", result)


if __name__ == "__main__":
    main()
