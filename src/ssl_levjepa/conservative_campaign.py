"""Register and record whole-session-disjoint sticky rollout rounds."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .experiment import checksum, write_json
from .play_campaign import ROSTERS
from .play_data import source_episodes, verify_hold
from .play_rollout import capture_with_retry
from .train_entity import SEEDS


def schedule_round(round_number):
    if round_number == 4:
        for roster_index, (division, roster) in enumerate(ROSTERS):
            for split, jobs, count, offset in (("train", 6, 12, 0), ("validation", 3, 6, 100)):
                for job in range(jobs):
                    yield {"name": f"r4_{split}_{roster_index}_{job}", "split": split,
                           "division": division, "roster": list(roster), "episodes": count, "seconds": 15,
                           "first": 1_030_000 + 200 * roster_index + offset + job * count,
                           "play": 0, "behavior_seed": SEEDS[job % len(SEEDS)]}
        return
    if round_number not in (1, 2, 3):
        raise ValueError("Unknown rollout round")
    base = 200_000 + round_number * 10_000
    for roster_index, (division, roster) in enumerate(ROSTERS):
        for split, jobs, count, offset in (("train", 5, 20, 0), ("validation", 2, 6, 100)):
            for job in range(jobs):
                yield {"name": f"r{round_number}_{split}_{roster_index}_{job}", "split": split,
                       "division": division, "roster": list(roster), "episodes": count, "seconds": 15,
                       "first": base + 200 * roster_index + offset + job * count,
                       "play": -3 if round_number == 1 else 0}


def collect_round(output, classes, java, controller, workers, port, round_number, graph, margin):
    if (round_number == 1) != (graph is None):
        raise ValueError("Only rounds 2 and 3 require the prior round's qualified learned policy")
    temperature = {1: 0., 2: .15, 3: .08}[round_number]
    output.mkdir(parents=True, exist_ok=True)
    tasks = list(schedule_round(round_number))
    manifest = output / "schedule.json"
    registered = {"round": round_number, "schedule": tasks, "build_sha256": checksum(classes.parent / "build.json"),
                  "controller_sha256": checksum(controller), "graph_sha256": checksum(graph) if graph else None,
                  "temperature": temperature, "advantage_margin": margin}
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != registered:
            raise ValueError("The rollout schedule or behavior policy already registered differs")
    else:
        write_json(manifest, registered)

    def collect(job):
        index, task = job
        folder = output / task["name"]
        args = {key: value for key, value in task.items() if key not in ("name", "split")}
        capture_with_retry(folder, classes, java, controller, port=port + 10 * index, onnx=graph, learned=graph is not None,
                           cpu_threads=2, hold_ticks=4 if graph else 1, margin=margin, temperature=temperature, **args)
        protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        if protocol["onnx_sha256"] != registered["graph_sha256"] or protocol["build_sha256"] != registered["build_sha256"]:
            raise ValueError("Capture model or compiled overlay differs from the registered round")
        ids = []
        for episode in source_episodes(folder):
            if episode["roster"] != task["roster"]:
                raise ValueError("Capture roster differs from the registered round")
            ids.append(episode["episode_id"])
            verify_hold(episode, uniform=round_number == 1)
        if ids != list(range(task["first"], task["first"] + task["episodes"])):
            raise ValueError("Capture episodes differ from the registered split")
        print(f"Verified {task['name']}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(collect, enumerate(tasks)))


def collect_dagger(output, classes, java, controller, workers, port, deployed, evidence_sha256, *,
                   behavior_source="reward", temperature=.04):
    """Record one complete new round with equal training and validation quotas per behavior seed."""
    if set(deployed) != set(SEEDS):
        raise ValueError("DAgger needs all three qualified behavior seeds")
    output.mkdir(parents=True, exist_ok=True)
    tasks = list(schedule_round(4))
    registered = {"round": 4, "schedule": tasks, "build_sha256": checksum(classes.parent / "build.json"),
                  "controller_sha256": checksum(controller), "temperature": temperature, "behavior_evidence_sha256": evidence_sha256,
                  "behavior_source": behavior_source,
                  "policies": {str(seed): {"graph_sha256": checksum(info["graph"]), "margin": info["margin"]}
                               for seed, info in deployed.items()}}
    manifest = output / "schedule.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != registered:
            raise ValueError("The registered Issue #21 DAgger rollout changed")
    else:
        write_json(manifest, registered)

    def collect(job):
        index, task = job
        folder = output / task["name"]
        info = deployed[task["behavior_seed"]]
        args = {key: value for key, value in task.items() if key not in ("name", "split", "behavior_seed")}
        capture_with_retry(folder, classes, java, controller, port=port + 10 * index,
                           onnx=info["graph"], learned=True, cpu_threads=2, hold_ticks=4,
                           margin=info["margin"], temperature=registered["temperature"], **args)
        protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        verify_dagger_protocol(protocol, task, registered)
        records = list(source_episodes(folder))
        if ([row["episode_id"] for row in records] != list(range(task["first"], task["first"] + task["episodes"]))
                or any(row["roster"] != task["roster"] for row in records)):
            raise ValueError(f"DAgger held-out split or roster changed for {task['name']}")
        for row in records:
            verify_hold(row, uniform=False)
        print(f"Verified {task['name']}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(collect, enumerate(tasks)))


def verify_dagger_protocol(protocol, task, registered):
    behavior = registered["policies"][str(task["behavior_seed"])]
    expected = {"onnx_sha256": behavior["graph_sha256"], "advantage_margin": behavior["margin"],
                "temperature": registered["temperature"], "build_sha256": registered["build_sha256"],
                "controller_sha256": registered["controller_sha256"], "autoref_mode": "ACTIVE",
                "hold_ticks": 4, "division": task["division"], "roster": task["roster"],
                "duration_s": task["seconds"], "first_episode": task["first"], "episodes": task["episodes"]}
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError(f"DAgger capture differs from the registered behavior policy for {task['name']}")


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("output", "classes", "java", "controller"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--round-number", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--port", type=int, default=17000)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--margin", type=float, default=0.)
    collect_round(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
