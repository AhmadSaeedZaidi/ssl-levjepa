"""Collect receiver outcomes on development layouts and freeze a separate live benchmark."""
from argparse import ArgumentParser
import json
from pathlib import Path
import random

from .experiment import checksum, write_json
from .state_collection import collect_shards, verify
from .tactical_study import FEATURES, TICKS


STRATA = (("legacy", 3), ("legacy", 3), ("legacy", 3), ("legacy", 4),
          ("moving_support", 4), ("moving_support", 4), ("wide_progression", 4),
          ("wide_progression", 4), ("pressed_center", 6), ("crowded_flank", 6))
VERSION = "ssl-tactical-v1"


def layouts(first, count, seed):
    """Rotate color and lane assignments within small, deterministically shuffled blocks."""
    rng = random.Random(seed)
    strata = [STRATA[i % len(STRATA)] for i in range(count)]
    for start in range(0, count, 2 * len(STRATA)):
        group = strata[start:start + 2 * len(STRATA)]
        rng.shuffle(group)
        for pos, (family, defenders) in enumerate(group, first + start):
            yield {"block": pos, "scenario_family": family, "defenders": defenders,
                   "tactical_telemetry": True, "exact_pair": True, "encoder_seed": 42}


def plan_shard(blocks, session, seed):
    rng = random.Random(seed + 1000 + session)
    plan = [{**layout, "episode_id": f"{VERSION}:{layout['block']}:{repeat}",
             "repeat": repeat, "session": session, "split": "validation" if session % 10 == 9 else "train",
             "arm": "UNIFORM", "assignment_seed": rng.getrandbits(63)}
            for layout in blocks for repeat in range(3)]
    rng.shuffle(plan)
    return plan


def run(root, first, benchmark_first, shards, shard_size, benchmark_size, seed, lombok, hours, reserve_gib):
    import fcntl

    development_count = shards * shard_size
    if first + development_count > benchmark_first:
        raise ValueError("Live benchmark layout IDs must be above the development range")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        catalog = root / "live_benchmark_catalog.json"
        frozen = {
            "schema": VERSION, "layout_seed": seed + 500, "starting_layout_count": benchmark_size,
            "role": "Locked live evaluation. Replay under contemporaneous native and learned policies after model selection.",
            "sources_allowed_for_training": False,
            "layouts": list(layouts(benchmark_first, benchmark_size, seed + 500)),
        }
        if catalog.exists():
            if json.loads(catalog.read_text()) != frozen:
                raise ValueError("The live benchmark catalog is fixed")
        else:
            write_json(catalog, frozen)
        development = root / "development"
        development.mkdir(exist_ok=True)
        protocol = {
            "schema": VERSION, "shards": shards, "layouts_per_shard": shard_size, "ticks": TICKS,
            "development_layouts": [first, first + development_count - 1], "seed": seed,
            "live_benchmark_catalog_sha256": checksum(catalog), "repeats": 3, "strata": STRATA,
            "split": "Ten percent of JVM shards are held out for development validation.",
            "labels": "Uniform random choice among exactly two feasible receivers. Record assigned launch and completion, "
                      "team control, turnovers and actual shots. Candidate features end before the choice.",
            "analysis": "Unassigned starts stay in the denominator. Repeats start from matching kinematics. "
                        "Live evaluation pairs policies by layout independently of development data.",
            "test_only_family": None, "candidate_features": FEATURES,
            "ball_order": ["x", "y", "z", "vx", "vy", "vz"],
            "robot_order": ["x", "y", "heading", "vx", "vy", "angular_rate", "contact"],
        }
        scheduled = list(layouts(first, development_count, seed))
        result = collect_shards(development, protocol,
            lambda session: plan_shard(scheduled[session * shard_size:(session + 1) * shard_size], session, seed),
            lombok.resolve(), hours, reserve_gib)
        verify(development)
        return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lombok", required=True, type=Path)
    parser.add_argument("--first", type=int, default=40000)
    parser.add_argument("--benchmark-first", type=int, default=50000)
    parser.add_argument("--shards", type=int, default=120)
    parser.add_argument("--layouts", type=int, default=40)
    parser.add_argument("--benchmark-layouts", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=202611211949)
    parser.add_argument("--hours", type=float, default=20)
    parser.add_argument("--reserve-gib", type=float, default=8)
    args = parser.parse_args()
    if min(args.shards, args.layouts, args.benchmark_layouts, args.hours, args.reserve_gib) <= 0 or args.first < 0:
        parser.error("Use a nonnegative first layout and positive collection budgets")
    run(args.output.resolve(), args.first, args.benchmark_first, args.shards, args.layouts, args.benchmark_layouts,
        args.seed, args.lombok, args.hours, args.reserve_gib)


if __name__ == "__main__":
    main()
