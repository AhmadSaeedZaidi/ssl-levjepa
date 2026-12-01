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
from .play_rollout import capture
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


def capture_stage(root, tasks, classes, java, controller, workers, port, exports=None):
    root.mkdir(parents=True, exist_ok=True)
    graph_names = sorted({task["policy"] for task in tasks if task.get("policy") in LIVE_ARMS[3:]})
    graphs = {name: exports / name / "play_selector.onnx" for name in graph_names}
    registered = {"schedule": tasks, "build_sha256": checksum(classes.parent / "build.json"),
                  "controller_sha256": checksum(controller), "model_sha256": {name: checksum(path) for name, path in graphs.items()}}
    cpu_threads = LIVE_JVM_PROCESSORS if graph_names else None
    if cpu_threads is not None:
        registered["jvm_active_processor_count"] = cpu_threads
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
        if not destination.exists():
            options = {key: value for key, value in task.items() if key not in ("name", "policy", "block")}
            capture(destination, classes, java, controller, port=port + index * 10,
                    onnx=graph, learned=graph is not None, cpu_threads=cpu_threads, **options)
        evidence = json.loads((destination / "protocol.json").read_text(encoding="utf-8"))
        if (evidence["onnx_sha256"] != registered["model_sha256"].get(task.get("policy"))
                or evidence["autoref_mode"] != "ACTIVE" or evidence["build_sha256"] != registered["build_sha256"]
                or evidence.get("jvm_active_processor_count") != cpu_threads):
            raise ValueError("Simulation used a different policy checkpoint")
        result = summarize_smoke([destination])
        if [row["episode_id"] for row in result["per_episode"]] != list(range(task["first"], task["first"] + task["episodes"])):
            raise ValueError("Evaluation episode schedule differed")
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


def summarize_live(rows):
    fields = (*EVALUATION_FIELDS, "episode_reward")
    groups, inference_by_arm, choices_by_arm = defaultdict(dict), defaultdict(list), defaultdict(list)
    seen = set()
    for row in rows:
        results = row["metrics"]["per_episode"]
        ids = {episode["episode_id"] for episode in results}
        key = row["division"], row["block"]
        if (row["seconds"] != 20 or len(ids) != row["episodes"] or seen.intersection(ids)
                or row["policy"] in groups[key]):
            raise ValueError("Incomplete full-length live policy cohort")
        seen.update(ids)
        groups[key][row["policy"]] = [float(np.mean([episode[field] for episode in results])) for field in fields]
        inference_by_arm[row["policy"]].extend(episode for episode in results if "inference_ms" in episode)
        choices_by_arm[row["policy"]].extend(episode["plays_on_eligible_ticks"] for episode in results)
    if len(groups) != 10 or any(set(group) != set(LIVE_ARMS) for group in groups.values()):
        raise ValueError("Every live session block must contain every registered arm")
    blocks = np.asarray([[group[arm] for arm in LIVE_ARMS] for division, _ in DIVISIONS
                         for key, group in sorted(groups.items()) if key[0] == division]).reshape(2, 5, len(LIVE_ARMS), -1)
    rng = np.random.default_rng(151200)
    sampled = np.stack([arena[rng.integers(5, size=(8000, 5))].mean(1) for arena in blocks]).mean(0)
    point = blocks.mean(axis=(0, 1))
    native = point[:2].mean(0)
    reference = sampled[:, :2].mean(1)
    comparisons, inference = {}, {}
    for index, arm in enumerate(LIVE_ARMS):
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
    seed_means = {}
    for arm in ARMS:
        indexes = [LIVE_ARMS.index(f"{arm}_{seed}") for seed in SEEDS]
        aggregate = sampled[:, indexes].mean(1)
        intervals = np.quantile(aggregate - reference, [.025, .975], axis=0).T.tolist()
        seed_means[arm] = {field: {"mean": float(point[indexes, k].mean()),
                                  "delta_vs_native": float(point[indexes, k].mean() - native[k]),
                                  "session_ci95": intervals[k]} for k, field in enumerate(fields)}
    return {"episodes": sum(row["episodes"] for row in rows), "session_blocks": len(groups),
            "session_bootstrap_draws": len(sampled), "policy_metrics": comparisons, "seed_mean_metrics": seed_means,
            "inference_by_arm": inference,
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
