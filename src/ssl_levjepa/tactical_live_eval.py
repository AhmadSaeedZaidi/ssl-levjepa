"""Isolated 11v11 qualification and 240-segment/arm paired live evaluation for Stage 19C."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil

import numpy as np

from .experiment import checksum, write_json
from .play_campaign import summarize_smoke
from .play_data import CONSERVATIVE_REWARD_WEIGHTS
from .play_evaluation import DIVISIONS, LIVE_ARMS, capture_stage, summarize_live
from .play_rollout import capture_with_retry
from .train_entity import SEEDS


BLOCKS_PER_ARENA = 12
SEGMENTS_PER_BLOCK = 10
FIXED_PLAY = 2  # left_overload: best fixed play on coverage_slates train


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arm_mapping():
    """Map standard live arm names to Stage-19C sweep member names."""
    mapping = {f"pretrained_{seed}": f"ac_tactical_{seed}" for seed in SEEDS}
    for prefix in ("random_encoder", "raw_state"):
        for seed in SEEDS:
            name = f"{prefix}_{seed}"
            mapping[name] = name
    return mapping


def deployment_from_stage19c(sweep):
    """Verify Stage-19C exports and return deployment margins keyed by LIVE_ARMS name."""
    summary = read(sweep / "summary.json")
    registered = {}
    for live_name, sweep_name in arm_mapping().items():
        row = summary["members"][sweep_name]
        graph = sweep / "exports" / sweep_name / "play_selector.onnx"
        export = row["export"]
        if (not export["parity_pass"] or export["standalone_q_ms_p50_p95_p99"][2] >= 2.5
                or checksum(graph) != export["model_sha256"]):
            raise ValueError(f"Stage-19C export {sweep_name} does not pass parity or latency qualification")
        registered[live_name] = {
            "sweep_name": sweep_name,
            "margin": row["selected_margin"],
            "graph": graph,
            "onnx_sha256": export["model_sha256"],
        }
    return registered


def stage_exports(deployed, target_dir):
    """Materialize qualified Stage-19C graphs under LIVE_ARMS naming for capture_stage."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for live_name, info in deployed.items():
        dest_dir = target_dir / live_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_graph = dest_dir / "play_selector.onnx"
        if not dest_graph.exists() or checksum(dest_graph) != info["onnx_sha256"]:
            shutil.copy2(info["graph"], dest_graph)
        if checksum(dest_graph) != info["onnx_sha256"]:
            raise ValueError(f"Staged ONNX checksum mismatch for {live_name}")
    return target_dir


def live_schedule(fixed=FIXED_PLAY):
    """Disjoint 240-segment/arm paired evaluation schedule across Div B and Div A."""
    random = np.random.default_rng(190240)
    for index, (division, count) in enumerate(DIVISIONS):
        for block in range(BLOCKS_PER_ARENA):
            for slot, name in enumerate(random.permutation(LIVE_ARMS)):
                policy = str(name)
                yield {
                    "name": f"live_{division}_{block:02}_{policy}",
                    "policy": policy,
                    "block": block,
                    "division": division,
                    "roster": [count, count],
                    "first": 810_000 + index * 2000 + block * 150 + slot * SEGMENTS_PER_BLOCK,
                    "layout_first": 910_000 + index * 1000 + block * SEGMENTS_PER_BLOCK,
                    "episodes": SEGMENTS_PER_BLOCK,
                    "seconds": 20,
                    "play": fixed if policy == "fixed" else 0,
                }


def qualify(output, sweep, classes, java, controller, port):
    output.mkdir(parents=True, exist_ok=True)
    deployed = deployment_from_stage19c(sweep)
    result = {}
    for index, (arm, info) in enumerate(deployed.items()):
        graph = info["graph"]
        margin = info["margin"]
        folder = output / arm
        capture_with_retry(
            folder, classes, java, controller, port=port + 10 * index, division="DIV_A", roster=[11, 11],
            first=800_000 + 30 * index, layout_first=805_000, episodes=24, seconds=20, play=0,
            onnx=graph, learned=True, hold_ticks=4, margin=margin,
        )
        protocol = read(folder / "protocol.json")
        if (protocol["onnx_sha256"] != info["onnx_sha256"] or protocol["advantage_margin"] != margin
                or protocol["hold_ticks"] != 4 or protocol["episodes"] != 24 or protocol["duration_s"] != 20
                or protocol["division"] != "DIV_A" or protocol["roster"] != [11, 11]
                or protocol["first_layout_seed"] != 805_000 or protocol["first_episode"] != 800_000 + 30 * index
                or protocol["build_sha256"] != checksum(classes.parent / "build.json")
                or protocol["controller_sha256"] != checksum(controller)):
            raise ValueError(f"Isolated latency job differs from Stage-19C deployment for {arm}")
        stats = summarize_smoke([folder], reward_weights=CONSERVATIVE_REWARD_WEIGHTS, verify_sticky=True)
        latency = stats["embedded_latency"] or {"eligible_calls": 0, "gate_pass": False}
        result[arm] = {"sweep_name": info["sweep_name"], "onnx_sha256": info["onnx_sha256"],
                       "margin": margin, **latency}
        write_json(output / "partial_results.json", result)
        print(f"Verified isolated timing for {arm}: p99={latency.get('latency_ms_p50_p95_p99', [0, 0, 0])[2]:.3f}ms "
              f"fallbacks={latency.get('fallbacks')}/{latency.get('eligible_calls')} pass={latency.get('gate_pass')}",
              flush=True)
    passed = all(row["gate_pass"] for row in result.values())
    write_json(output / "results.json", {"arms": result, "pass": passed})
    print(f"Wrote {output / 'results.json'} (pass={passed})", flush=True)


def run_live(output, sweep, timing_result, classes, java, controller, workers, port):
    deployed = deployment_from_stage19c(sweep)
    timing = read(timing_result)
    if set(timing["arms"]) != set(deployed):
        raise ValueError("Isolated 11v11 qualification must cover all 9 learned arms before live evaluation")
    if any(timing["arms"][name]["onnx_sha256"] != info["onnx_sha256"] for name, info in deployed.items()):
        raise ValueError("Timing qualification refers to different ONNX checkpoints than Stage 19C")
    if any(timing["arms"][name]["fallback_rate"] >= .005 for name in deployed):
        raise ValueError("Isolated 11v11 qualification fallback rate exceeded 0.5%")
    staged = stage_exports(deployed, output.parent / "staged_exports")
    margins = {name: info["margin"] for name, info in deployed.items()}
    rows = capture_stage(
        output, list(live_schedule(FIXED_PLAY)), classes, java, controller, workers, port, staged,
        policy_margins=margins, reward_weights=CONSERVATIVE_REWARD_WEIGHTS,
    )
    result = summarize_live(rows)
    result["isolated_latency_gate"] = timing["pass"]
    result["fixed_play"] = FIXED_PLAY
    result["matched_segments_per_arm"] = 2 * BLOCKS_PER_ARENA * SEGMENTS_PER_BLOCK
    result["arm_mapping"] = {name: info["sweep_name"] for name, info in deployed.items()}
    write_json(output / "results.json", result)
    print(f"Wrote {output / 'results.json'} (episodes={result['episodes']})", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("qualification", "live"), required=True)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--timing-result", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--port", type=int, default=20700)
    for name in ("output", "java", "classes", "controller"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "qualification":
        qualify(args.output, args.sweep, args.classes, args.java, args.controller, args.port)
    else:
        if args.timing_result is None:
            parser.error("Live evaluation requires --timing-result")
        run_live(args.output, args.sweep, args.timing_result, args.classes, args.java, args.controller,
                 args.workers, args.port)


if __name__ == "__main__":
    main()
