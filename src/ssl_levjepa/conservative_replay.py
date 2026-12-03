"""Qualify paired native and fixed-play decisions after a recorded Sumatra warm-up."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .experiment import checksum, write_json
from .play_data import CONSERVATIVE_REWARD_WEIGHTS, source_episodes, transitions
from .play_learning import PLAYS
from .play_rollout import capture_with_retry


ARENAS = (("DIV_B", 6, 694_000), ("DIV_A", 11, 695_000))
CHECKS = ("roles", "tracked_bots", "tracked_ball", "game_state", "native_actions")
PAIRS_PER_SESSION = 5
SESSION_SECONDS = 2


def schedule():
    for division, size, base in ARENAS:
        for play in range(len(PLAYS)):
            for group in range(2):
                yield division, size, base + play * 10 + group * PAIRS_PER_SESSION, play


def kinematics(frame):
    return frame["ball"], sorted(frame["robots"], key=lambda bot: (bot["team"], bot["id"]))


def compare_pairs(folder, *, division, layout, branch_play):
    episodes = list(source_episodes(folder))
    if len(episodes) != PAIRS_PER_SESSION * 2:
        raise ValueError(f"Incomplete replay cohort at {folder}")
    results = []
    for index, (native, branch) in enumerate(zip(episodes[::2], episodes[1::2], strict=True)):
        seed = layout + index
        first, second = native["decisions"][0], branch["decisions"][0]
        if (native["warmup_replayed"] or not branch["warmup_replayed"]
                or native["layout_seed"] != seed or branch["layout_seed"] != seed
                or native["fixed_play"] != 0 or branch["fixed_play"] != branch_play):
            raise ValueError(f"The captured branch differs from the registered layout or play at {folder}")
        before = list(zip(native["frames"][:16], branch["frames"][:16], strict=True))
        results.append({
            "layout_seed": seed, "division": division, "branch_play": PLAYS[branch_play],
            "exact_reset": kinematics(native["initial_state"]) == kinematics(branch["initial_state"]),
            "exact_history": len(before) == 16 and all(kinematics(a) == kinematics(b) for a, b in before),
            "same_first_play_legality": first["legal_alternatives"] == second["legal_alternatives"],
            "first_play_legal_in_both": first["legal_alternatives"] and second["legal_alternatives"],
            "first_plays": [first["play"], second["play"]],
            **{f"same_{key}": all(native["pre_decision"][team][key] == branch["pre_decision"][team][key]
                                for team in ("blue", "yellow")) for key in CHECKS},
        })
    return results


def outcome_counts(folder):
    fields = ("shots", "goals", "turnovers", "same_possession_xg")
    counts = {condition: dict.fromkeys(fields, 0) for condition in ("native", "branch")}
    for episode in source_episodes(folder):
        _, metrics = transitions(episode, reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
        condition = "branch" if episode["warmup_replayed"] else "native"
        for field in fields:
            counts[condition][field] += metrics[field]
    return counts


def qualify(output, classes, java, controller, port, workers):
    output.mkdir(parents=True, exist_ok=True)
    build_hash = checksum(classes.parent / "build.json")
    controller_hash = checksum(controller)

    def run(job):
        index, (division, size, layout, play) = job
        folder = output / f"{division}_{layout}_{PLAYS[play]}"
        capture_with_retry(folder, classes, java, controller, port=port + index * 10,
                           division=division, roster=[size, size], first=697_000 + index * 10,
                           layout_first=layout, episodes=PAIRS_PER_SESSION * 2, seconds=SESSION_SECONDS,
                           play=play, cpu_threads=1, replay_warmup=True)
        protocol_path = folder / "protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        expected = {"division": division, "first_episode": 697_000 + index * 10,
                    "first_layout_seed": layout, "duration_s": SESSION_SECONDS, "roster": [size, size],
                    "play": play, "episodes": PAIRS_PER_SESSION * 2, "jvm_active_processor_count": 1,
                    "replay_warmup": True, "build_sha256": build_hash, "controller_sha256": controller_hash}
        if any(protocol[key] != value for key, value in expected.items()):
            raise ValueError(f"Replay capture provenance differs from the registered protocol at {folder}")
        comparisons = compare_pairs(folder, division=division, layout=layout, branch_play=play)
        print(f"Verified {folder.name}", flush=True)
        return {"capture": folder.name, "protocol_sha256": checksum(protocol_path),
                "trace_sha256": checksum(folder / "episodes.jsonl"), "comparisons": comparisons,
                "outcomes": outcome_counts(folder)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, enumerate(schedule())))
    write_json(output / "results.json", {
        "build_sha256": build_hash,
        "controller_sha256": controller_hash,
        "sessions": results,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("output", "classes", "java", "controller"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--port", type=int, default=24_000)
    parser.add_argument("--workers", type=int, default=3)
    qualify(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
