"""Register and record whole-session-disjoint sticky rollout rounds."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .experiment import checksum, write_json
from .play_campaign import ROSTERS
from .play_data import source_episodes
from .play_rollout import capture


def schedule_round(round_number):
    if round_number not in (1, 2, 3):
        raise ValueError("Register one of the three rollout rounds")
    base = 200_000 + round_number * 10_000
    for roster_index, (division, roster) in enumerate(ROSTERS):
        for split, jobs, count, offset in (("train", 5, 20, 0), ("validation", 2, 6, 100)):
            for job in range(jobs):
                yield {"name": f"r{round_number}_{split}_{roster_index}_{job}", "split": split,
                       "division": division, "roster": list(roster), "episodes": count, "seconds": 15,
                       "first": base + 200 * roster_index + offset + job * count,
                       "play": -3 if round_number == 1 else 0}


def verify_hold(episode, *, uniform):
    decisions = episode["decisions"]
    for index, decision in enumerate(decisions):
        legal, play = decision["legal_alternatives"], decision["play"]
        before, after = decision["hold_before"], decision["hold_after"]
        if not legal or decision.get("fallback"):
            if play != 0 or after:
                raise ValueError("Referee restriction or fallback retained a non-native hold")
        elif before:
            if (play != decision["previous_play"] or after != before - 1 or not index
                    or before != decisions[index - 1]["hold_after"] or play != decisions[index - 1]["play"]
                    or decision["propensity"] != 1):
                raise ValueError("A held action changed on a non-decision boundary")
        elif after not in (2, 3) or not 0 < decision["propensity"] <= 1:
            raise ValueError("Sticky exploration requires a new three- or four-tick action and valid propensity")
        elif uniform and decision["propensity"] != 1 / 6:
            raise ValueError("Round 1 must sample all six legal plays uniformly")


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
        if not folder.exists():
            args = {key: value for key, value in task.items() if key not in ("name", "split")}
            capture(folder, classes, java, controller, port=port + 10 * index, onnx=graph, learned=graph is not None,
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
