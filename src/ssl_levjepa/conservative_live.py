"""Qualify and evaluate the conservative selector on fresh paired Sumatra starts."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .play_campaign import summarize_smoke
from .play_data import CONSERVATIVE_REWARD_WEIGHTS
from .play_evaluation import DIVISIONS, LIVE_ARMS, capture_stage, select_fixed, summarize_live
from .play_rollout import capture_with_retry


BLOCKS_PER_ARENA = 12
SEGMENTS_PER_BLOCK = 10


def live_schedule(fixed):
    random = np.random.default_rng(170240)
    for index, (division, count) in enumerate(DIVISIONS):
        for block in range(BLOCKS_PER_ARENA):
            for slot, name in enumerate(random.permutation(LIVE_ARMS)):
                policy = str(name)
                yield {"name": f"live_{division}_{block:02}_{policy}", "policy": policy, "block": block, "division": division,
                       "roster": [count, count], "first": 410_000 + index * 2000 + block * 150 + slot * SEGMENTS_PER_BLOCK,
                       "layout_first": 510_000 + index * 1000 + block * SEGMENTS_PER_BLOCK,
                       "episodes": SEGMENTS_PER_BLOCK, "seconds": 20, "play": fixed if policy == "fixed" else 0}


def fixed_schedule():
    for index, (division, count) in enumerate(DIVISIONS):
        for play in range(6):
            yield {"name": f"fixed_{division}_{play}", "division": division, "roster": [count, count],
                   "first": 310_000 + index * 200 + play * 20, "layout_first": 320_000 + index * 200,
                   "episodes": 20, "seconds": 15, "play": play}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def deployment(sweep):
    result = read(sweep / "results.json")
    registered = {}
    if result["phase"] != "final" or set(result["members"]) != set(LIVE_ARMS[3:]):
        raise ValueError("The nine final models must be trained and swept before live evaluation")
    for key, row in result["members"].items():
        graph = sweep / "exports" / key / "play_selector.onnx"
        if not row["export"]["parity_pass"] or checksum(graph) != row["export"]["model_sha256"]:
            raise ValueError("The live model is not the qualified ONNX export")
        registered[key] = row["selected"]["margin"]
    return registered


def qualify(output, sweep, classes, java, controller, port):
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    for index, (arm, margin) in enumerate(deployment(sweep).items()):
        graph = sweep / "exports" / arm / "play_selector.onnx"
        folder = output / arm
        capture_with_retry(folder, classes, java, controller, port=port + 10 * index, division="DIV_A", roster=[11, 11],
                           first=300_000 + 30 * index, layout_first=305_000, episodes=24, seconds=20, play=0,
                           onnx=graph, learned=True, hold_ticks=4, margin=margin)
        protocol = read(folder / "protocol.json")
        if (protocol["onnx_sha256"] != checksum(graph) or protocol["advantage_margin"] != margin
                or protocol["hold_ticks"] != 4 or protocol["episodes"] != 24 or protocol["duration_s"] != 20
                or protocol["division"] != "DIV_A" or protocol["roster"] != [11, 11]
                or protocol["first_layout_seed"] != 305_000 or protocol["first_episode"] != 300_000 + 30 * index
                or protocol["build_sha256"] != checksum(classes.parent / "build.json")
                or protocol["controller_sha256"] != checksum(controller)):
            raise ValueError("Isolated latency job differs from the selected deployment")
        stats = summarize_smoke([folder], reward_weights=CONSERVATIVE_REWARD_WEIGHTS, verify_sticky=True)
        latency = stats["embedded_latency"] or {"eligible_calls": 0, "gate_pass": False}
        result[arm] = {"onnx_sha256": checksum(graph), **latency}
        write_json(output / "partial_results.json", result)
        print(f"Verified isolated timing for {arm}", flush=True)
    write_json(output / "results.json", {"arms": result, "pass": all(row["gate_pass"] for row in result.values())})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fixed", "qualification", "live"), required=True)
    parser.add_argument("--sweep", type=Path)
    parser.add_argument("--fixed-result", type=Path)
    parser.add_argument("--timing-result", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--port", type=int, default=19000)
    for name in ("output", "java", "classes", "controller"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    common = args.classes, args.java, args.controller
    if args.stage == "fixed":
        rows = capture_stage(args.output, list(fixed_schedule()), *common, args.workers, args.port,
                             reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
        write_json(args.output / "results.json", select_fixed(rows))
    elif args.stage == "qualification":
        if args.sweep is None:
            parser.error("Isolated qualification requires the completed model sweep")
        qualify(args.output, args.sweep, *common, args.port)
    else:
        if args.sweep is None or args.fixed_result is None or args.timing_result is None:
            parser.error("Live comparison requires a complete sweep, isolated timings, and validation-selected fixed play")
        margins = deployment(args.sweep)
        timing = read(args.timing_result)
        if set(timing["arms"]) != set(margins) or any(timing["arms"][key]["onnx_sha256"] != checksum(
                args.sweep / "exports" / key / "play_selector.onnx") for key in margins):
            raise ValueError("The timing report does not cover the deployed ONNX files")
        fixed = read(args.fixed_result)["chosen_play"]
        rows = capture_stage(args.output, list(live_schedule(fixed)), *common, args.workers, args.port,
                             args.sweep / "exports", policy_margins=margins, reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
        result = summarize_live(rows)
        result["isolated_latency_gate"] = timing["pass"]
        result["matched_segments_per_arm"] = 2 * BLOCKS_PER_ARENA * SEGMENTS_PER_BLOCK
        write_json(args.output / "results.json", result)


if __name__ == "__main__":
    main()
