"""Schedule independent mixed-roster rollout sessions and summarize fixed-play smoke evidence."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .layout import ROOT
from .play_data import source_episodes, transitions, verify_hold
from .play_rollout import capture


ROSTERS = (("DIV_B", (6, 6)), ("DIV_B", (6, 5)), ("DIV_B", (5, 6)), ("DIV_A", (8, 8)),
           ("DIV_A", (11, 11)), ("DIV_A", (10, 11)), ("DIV_A", (11, 10)))
EVALUATION_FIELDS = ("shots", "opponent_shots", "same_possession_xg", "turnovers", "possession_share", "open_play_share", "goals",
                     "opponent_goals", "team_path_m", "team_width_m", "team_lateral_centroid_m", "ball_path_m",
                     "open_play_switches", "non_native_switches", "non_native_switch_fraction")


def summarize_smoke(sources, *, reward_weights=None, verify_sticky=False):
    runs, strata, timed = [], defaultdict(list), []
    for directory in sources:
        for episode in source_episodes(directory):
            if verify_sticky:
                verify_hold(episode, uniform=False)
            data, metrics = transitions(episode, reward_weights=reward_weights)
            division = "DIV_A" if episode["field_size_m"] == [12., 9.] else "DIV_B"
            play = episode["fixed_play"]
            inference = [decision for decision in episode["decisions"] if "latency_ms" in decision]
            row = {"episode_id": episode["episode_id"], "division": division, "team": episode["team"], "play": play,
                   "duration_s": episode["duration_s"], "episode_reward": float(data["reward"].sum()),
                   "plays_on_eligible_ticks": np.bincount(data["action"][data["legal"][:-1, 1]], minlength=6).tolist(),
                   **metrics}
            if inference:
                row["inference_ms"] = [decision["latency_ms"] for decision in inference]
                row["fallbacks"] = sum(bool(decision["fallback"]) for decision in inference)
            if "initial_state" in episode:
                initial = episode["initial_state"]
                robots = sorted(initial["robots"], key=lambda robot: (robot["team"], robot["id"]))
                row["layout_seed"] = episode["layout_seed"]
                row["initial_kinematics_sha256"] = sha256(json.dumps(
                    [initial["ball"], robots], sort_keys=True).encode()).hexdigest()
            runs.append(row)
            strata[division, play].append(row)
            timed.extend(inference)
    if len({row["episode_id"] for row in runs}) != len(runs):
        raise ValueError("Smoke sources contain duplicate episodes")
    means = [{"division": division, "play": play, "episodes": len(rows),
              "episodes_with_shot_fraction": float(np.mean([row["shots"] > 0 for row in rows])),
              **{key: float(np.mean([row[key] for row in rows])) for key in EVALUATION_FIELDS}}
             for (division, play), rows in sorted(strata.items())]
    latency = None
    if timed:
        fallbacks = Counter(row["fallback"] for row in timed if row["fallback"])
        p50, p95, p99 = np.quantile([row["latency_ms"] for row in timed], [.5, .95, .99]).tolist()
        latency = {"eligible_calls": len(timed), "fallbacks": dict(fallbacks),
                   "fallback_rate": sum(fallbacks.values()) / len(timed), "latency_ms_p50_p95_p99": [p50, p95, p99],
                   "gate_pass": p99 < 2.5 and sum(fallbacks.values()) / len(timed) < .005}
        preparation = [row["prepare_ms"] for row in timed if "prepare_ms" in row]
        if preparation:
            latency["causal_preparation_ms_p50_p95_p99"] = np.quantile(preparation, [.5, .95, .99]).tolist()
            latency["active_compute_ms_p50_p95_p99"] = np.quantile(
                [row["prepare_ms"] + row["latency_ms"] for row in timed if "prepare_ms" in row], [.5, .95, .99]).tolist()
    return {"episodes": len(runs), "means_by_division_and_play": means, "per_episode": runs, "embedded_latency": latency}


def fixed_play_contrasts(rows):
    """Describe the fixed-play smoke across balanced arenas with episode-level bootstrap intervals."""
    fields = ("shots", "possession_share", "team_path_m", "team_width_m", "team_lateral_centroid_m")
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row["division"], row["play"]].append([row[key] for key in fields])
    divisions = ("DIV_A", "DIV_B")
    if len(rows) != 50 or any(len(cohorts[division, play]) < 2 for division in divisions for play in range(6)):
        raise ValueError("Fixed-play contrasts require the 50-episode, two-arena smoke")
    rng = np.random.default_rng(150050)
    means, draws = {}, {}
    for key, values in cohorts.items():
        values = np.asarray(values)
        means[key] = values.mean(axis=0)
        draws[key] = values[rng.integers(len(values), size=(4000, len(values)))].mean(axis=1)
    contrasts = {}
    for play in range(1, 6):
        effect = np.mean([means[division, play] - means[division, 0] for division in divisions], axis=0)
        sampled = np.mean([draws[division, play] - draws[division, 0] for division in divisions], axis=0)
        intervals = np.quantile(sampled, [.025, .975], axis=0).T.tolist()
        contrasts[str(play)] = {field: {"delta_vs_native": float(effect[index]), "episode_ci95": intervals[index]}
                                for index, field in enumerate(fields)}
    return {"scope": "Equal arena weights. Episodes resampled within arena and play. Intervals are descriptive within the smoke.",
            "draws": 4000, "contrasts": contrasts}


def exploration_plan():
    """Separate entire simulator sessions, with every requested configuration in each split."""
    for split, base, sessions, episodes in (("train", 70000, 2, 10), ("validation", 75000, 1, 8)):
        for index, (division, roster) in enumerate(ROSTERS):
            for session in range(sessions):
                yield {"name": f"{split}_{index}_{session}", "split": split, "division": division, "roster": list(roster),
                       "first": base + 200 * index + 50 * session, "episodes": episodes, "seconds": 15, "play": -1}


def collect(root, classes, java, controller, workers, port):
    build_manifest = classes.parent / "build.json"
    rollout_source = ROOT / "simulation/sumatra/java/PlaySelectorRollout.java"
    if json.loads(build_manifest.read_text(encoding="utf-8"))["compiler_sources"][rollout_source.name] != checksum(rollout_source):
        raise ValueError("Compile the current play rollout recorder before collection to include 100 Hz referee state")
    root.mkdir(parents=True, exist_ok=True)
    plan = {"schedule": list(exploration_plan()), "build_sha256": checksum(build_manifest),
            "controller_sha256": checksum(controller)}
    manifest = root / "schedule.json"
    if manifest.is_file():
        if json.loads(manifest.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing play exploration schedule differs")
    else:
        write_json(manifest, plan)

    def run(job):
        index, task = job
        destination = root / task["name"]
        if not destination.exists():
            options = {key: value for key, value in task.items() if key not in ("name", "split")}
            capture(destination, classes, java, controller, port=port + index * 10, **options)
        episodes = list(source_episodes(destination))
        if [episode["episode_id"] for episode in episodes] != list(range(task["first"], task["first"] + task["episodes"])):
            raise ValueError(f"Unexpected exploration episode IDs at {destination}")
        if any(episode["roster"] != task["roster"] or episode["fixed_play"] != -1 for episode in episodes):
            raise ValueError("Rollout exploration policy or roster differs from its schedule")
        print(f"Verified {task['name']}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, enumerate(plan["schedule"])))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--sources", nargs="+", type=Path, required=True)
    collection = commands.add_parser("collect")
    for name in ("classes", "java", "controller"):
        collection.add_argument(f"--{name}", type=Path, required=True)
    collection.add_argument("--workers", type=int, default=4)
    collection.add_argument("--port", type=int, default=14310)
    for command in (smoke, collection):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "smoke":
        result = summarize_smoke(args.sources)
        if result["episodes"] == 50:
            result["fixed_play_contrasts"] = fixed_play_contrasts(result["per_episode"])
        write_json(args.output, result)
        print({key: value for key, value in result.items() if key != "per_episode"})
    else:
        collect(args.output, args.classes, args.java, args.controller, args.workers, args.port)


if __name__ == "__main__":
    main()
