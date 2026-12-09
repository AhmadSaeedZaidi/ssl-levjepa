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
from .windows_cpu_load import MEDIAN_LIMIT_PERCENT, P95_LIMIT_PERCENT, load_summary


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


def live_schedule(fixed=FIXED_PLAY, *, fresh=False):
    """Disjoint 240-segment/arm paired evaluation schedule across Div B and Div A."""
    random = np.random.default_rng(210240 if fresh else 190240)
    first_episode = 1_060_000 if fresh else 810_000
    first_layout = 1_070_000 if fresh else 910_000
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
                    "first": first_episode + index * 2000 + block * 150 + slot * SEGMENTS_PER_BLOCK,
                    "layout_first": first_layout + index * 1000 + block * SEGMENTS_PER_BLOCK,
                    "episodes": SEGMENTS_PER_BLOCK,
                    "seconds": 20,
                    "play": fixed if policy == "fixed" else 0,
                }


def qualify(output, sweep, classes, java, controller, port, *, fresh=False, idle_wait_seconds=0):
    output.mkdir(parents=True, exist_ok=True)
    deployed = deployment_from_stage19c(sweep)
    result = {}
    first_episode = 1_050_000 if fresh else 800_000
    layout_first = 1_055_000 if fresh else 805_000
    for index, (arm, info) in enumerate(deployed.items()):
        graph = info["graph"]
        margin = info["margin"]
        folder = output / arm
        capture_with_retry(
            folder, classes, java, controller, port=port + 10 * index, division="DIV_A", roster=[11, 11],
            first=first_episode + 30 * index, layout_first=layout_first, episodes=24, seconds=20, play=0,
            onnx=graph, learned=True, hold_ticks=4, margin=margin, record_idle_cpu=fresh, idle_wait_seconds=idle_wait_seconds,
        )
        protocol = read(folder / "protocol.json")
        if (protocol["onnx_sha256"] != info["onnx_sha256"] or protocol["advantage_margin"] != margin
                or protocol["hold_ticks"] != 4 or protocol["episodes"] != 24 or protocol["duration_s"] != 20
                or protocol["division"] != "DIV_A" or protocol["roster"] != [11, 11]
                or protocol["first_layout_seed"] != layout_first or protocol["first_episode"] != first_episode + 30 * index
                or protocol["build_sha256"] != checksum(classes.parent / "build.json")
                or protocol["controller_sha256"] != checksum(controller)):
            raise ValueError(f"Isolated latency job differs from Stage-19C deployment for {arm}")
        stats = summarize_smoke([folder], reward_weights=CONSERVATIVE_REWARD_WEIGHTS, verify_sticky=True)
        latency = stats["embedded_latency"] or {"eligible_calls": 0, "gate_pass": False}
        result[arm] = {"sweep_name": info["sweep_name"], "onnx_sha256": info["onnx_sha256"],
                       "margin": margin, **latency}
        if fresh:
            path = folder / "cpu_load.json"
            measurements = read(path)
            result[arm]["background_cpu"] = {**{phase: load_summary(measurements[phase]) for phase in ("before", "during")},
                                             "limits_percent_p50_p95": [MEDIAN_LIMIT_PERCENT, P95_LIMIT_PERCENT],
                                             "prior_preflight_windows": measurements.get("prior_preflight_windows", []),
                                             "samples_sha256": checksum(path)}
            result[arm]["gate_pass"] = latency["gate_pass"] and all(
                result[arm]["background_cpu"][phase]["pass"] for phase in ("before", "during"))
        write_json(output / "partial_results.json", result)
        print(f"Verified isolated timing for {arm}: p99={latency.get('latency_ms_p50_p95_p99', [0, 0, 0])[2]:.3f}ms "
                f"fallbacks={latency.get('fallbacks')}/{latency.get('eligible_calls')} pass={result[arm]['gate_pass']}",
              flush=True)
    passed = all(row["gate_pass"] for row in result.values())
    write_json(output / "results.json", {"arms": result, "pass": passed, "fresh_cohort": fresh})
    print(f"Wrote {output / 'results.json'} (pass={passed})", flush=True)


def run_live(output, sweep, timing_result, classes, java, controller, workers, port, *, fresh=False):
    deployed = deployment_from_stage19c(sweep)
    timing = read(timing_result) if timing_result is not None else None
    if timing is not None and (set(timing["arms"]) != set(deployed) or any(
            timing["arms"][name]["onnx_sha256"] != info["onnx_sha256"] for name, info in deployed.items())):
        raise ValueError("Timing qualification must refer to all nine deployed ONNX checkpoints")
    if not fresh and (timing is None or any(row["fallback_rate"] >= .005 for row in timing["arms"].values())):
        raise ValueError("Stage 19 live evaluation requires all nine isolated fallback rates below 0.5%")
    timing_passed = bool(timing and timing["pass"])
    if fresh and timing_passed:
        timing_passed = timing.get("fresh_cohort", False) and all(
            arm.get("background_cpu", {}).get(phase, {}).get("pass")
            for arm in timing["arms"].values() for phase in ("before", "during"))
    staged = stage_exports(deployed, output.parent / "staged_exports")
    margins = {name: info["margin"] for name, info in deployed.items()}
    rows = capture_stage(
        output, list(live_schedule(FIXED_PLAY, fresh=fresh)), classes, java, controller, workers, port, staged,
        policy_margins=margins, reward_weights=CONSERVATIVE_REWARD_WEIGHTS,
    )
    result = summarize_live(rows, goal_difference=fresh)
    result["isolated_latency_gate"] = timing_passed
    result["fixed_play"] = FIXED_PLAY
    result["matched_segments_per_arm"] = 2 * BLOCKS_PER_ARENA * SEGMENTS_PER_BLOCK
    result["arm_mapping"] = {name: info["sweep_name"] for name, info in deployed.items()}
    if fresh:
        result["sweep_sha256"] = checksum(sweep / "summary.json")
        result["timing_result_sha256"] = checksum(timing_result) if timing_result is not None else None
        primary = result["seed_mean_metrics"]["pretrained"]["goal_difference"]
        result["live_win_gate"] = (result["paired_exact_initial_kinematics"] == 240
                                   and primary["session_ci95"][0] > 0
                                   and all(result["policy_metrics"][f"pretrained_{seed}"]["goal_difference"]["session_ci95"][0] > 0
                                           for seed in SEEDS))
    write_json(output / "results.json", result)
    print(f"Wrote {output / 'results.json'} (episodes={result['episodes']})", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("qualification", "live"), required=True)
    parser.add_argument("--fresh", action="store_true", help="Use the independent Issue #21 cohorts")
    parser.add_argument("--idle-wait-seconds", type=int, default=0, help="Wait for low background CPU during fresh qualification")
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--timing-result", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--port", type=int, default=20700)
    for name in ("output", "java", "classes", "controller"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "qualification":
        qualify(args.output, args.sweep, args.classes, args.java, args.controller, args.port,
                fresh=args.fresh, idle_wait_seconds=args.idle_wait_seconds)
    else:
        if args.timing_result is None and not args.fresh:
            parser.error("Live evaluation requires --timing-result")
        run_live(args.output, args.sweep, args.timing_result, args.classes, args.java, args.controller,
                 args.workers, args.port, fresh=args.fresh)


if __name__ == "__main__":
    main()
