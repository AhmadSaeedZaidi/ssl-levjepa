"""Fit a CPU contextual bandit and evaluate it against native Sumatra in live play."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
import ctypes
import json
from pathlib import Path
import random
import shutil
import sys
from time import monotonic

import numpy as np
import torch

from .coordination_sim import episodes_from_trace
from .experiment import checksum, write_json
from .pass_history_study import rollout
from .passing_experiment import simulate_schedule
from .tactical_benchmark import layouts
from .tactical_policy import DEADLINE_MS, LAUNCH_TOLERANCE, MODES, LiveScorer, event_labels, fit
from .tactical_study import TICKS


CONTEXT = 8
SHOT_MARGIN = .01
ARMS = {"native": "NATIVE", "native_repeat": "NATIVE", "uniform": "UNIFORM", **MODES}
ENDPOINTS = ("shot", "launch", "completion", "team_shot", "team_control_last_500ms", "turnover", "opponent_shot")
SEED = 2026112905


def schedule(first, count, session, arms):
    rng = random.Random(SEED + first)
    plan = []
    for layout in layouts(first, count, SEED + first):
        entries = [{**layout, "condition": arm, "arm": mode, "session": session,
                    "carry_pass_history": False, "history_frames": CONTEXT,
                    "assignment_seed": rng.getrandbits(63)} for arm, mode in arms.items()]
        rng.shuffle(entries)
        plan.extend(entries)
    return plan


def evaluate(folder, plan, lombok, policy_factory):
    folder.mkdir()
    simulate_schedule(folder, plan, lombok, TICKS, policy_factory=policy_factory)
    rows = []
    start_hashes = {}
    for (frames, trace), item in zip(episodes_from_trace(folder / "rollouts.jsonl.gz"), plan, strict=True):
        row = rollout(frames, trace, item)
        row.update(event_labels(row, row), scenario_family=item["scenario_family"])
        if start_hashes.setdefault(row["block"], row["initial_hash"]) != row["initial_hash"]:
            raise ValueError(f"Initial kinematics differ for layout {row['block']}")
        assignment = row.get("assignment")
        if assignment and row["condition"] in MODES:
            if assignment["score_status"] in ("policy_native", "policy_override") and assignment["policy_latency_ms"] > DEADLINE_MS:
                raise ValueError("An over-deadline scorer response was accepted")
        rows.append(row)
    write_json(folder / "outcomes.json", rows)
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["block"], {})
        if row["condition"] in group:
            raise ValueError("Duplicate evaluation policy for one layout")
        group[row["condition"]] = row
    arms = tuple(next(iter(groups.values())))
    if any(set(group) != set(arms) for group in groups.values()):
        raise ValueError("Incomplete paired evaluation")
    draws = np.random.default_rng(SEED).integers(len(groups), size=(3000, len(groups)))
    summary = {"layouts": len(groups), "rollouts": len(rows), "arms": {}, "paired_vs_native": {}}
    for arm in arms:
        entries = [group[arm] for group in groups.values()]
        assignments = [row["assignment"] for row in entries if row["assigned"]]
        timings = [a["policy_latency_ms"] for a in assignments if a["observed_until_ns"] > 0]
        launches = sum(row["launch"] for row in entries)
        summary["arms"][arm] = {
            "scheduled": len(entries), "eligible": len(assignments),
            "committed_alternate": sum(row.get("changed_receiver", False) for row in entries),
            "alternate_launched": sum(row["launch"] and row.get("changed_receiver", False) for row in entries),
            "completion_per_launch": sum(row["completion"] for row in entries) / launches if launches else None,
            "statuses": dict(Counter(a["score_status"] for a in assignments)),
            "latency_ms_p50_p95_p99": np.quantile(timings, [.5, .95, .99]).tolist() if timings else [],
            "missed_ai_ticks": sum(row["missed_ai_ticks"] for row in entries),
            "by_session": {session: {key: sum(row[key] for row in entries if row["session"] == session)
                                      for key in ENDPOINTS}
                           for session in sorted({row["session"] for row in entries})},
            **{key: sum(row[key] for row in entries) for key in ENDPOINTS},
        }
        if arm != "native":
            for key in ENDPOINTS:
                delta = np.asarray([int(group[arm][key]) - int(group["native"][key]) for group in groups.values()])
                summary["paired_vs_native"].setdefault(arm, {})[key] = {
                    "delta_per_start": float(delta.mean()),
                    "layout_ci95": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
                }
    return summary


def report(output, status, metrics=None, detail=""):
    lines = ["# Overnight Sumatra receiver evaluation", "", f"**Status** — {status}",
             f"Updated {datetime.now(timezone.utc).isoformat(timespec='seconds')} UTC.", ""]
    if detail:
        lines.extend([detail, ""])
    lines.extend([
        "Both teams run Sumatra AI in the same headless simulator. The scorer can rerank exactly two native feasible "
        "receivers on one side, once per controlled start. The other team plays natively throughout. A late scorer "
        "response falls back to the native choice at 5 ms.", "",
        "The CPU heads learn from the previously randomized receiver logs. They use eight actual 20 Hz frames "
        "covering 350 ms. Each observation is repeated to fit the frozen encoder's 16-frame input. The learned "
        "policy requires at least a one-point predicted shot gain and at most a five-point launch-probability drop.", "",
        "Read `heads/offline.json` for validation, `commissioning/metrics.json` for the interface check, and "
        "`metrics.json` for completed evaluation batches. Each batch keeps schedules, scorer responses, physics, "
        "and individual outcomes. Training and commissioning are outside the fresh evaluation layouts. The original "
        "locked benchmark stays sealed.", "",
        "The primary endpoint is a native goal-directed kick after an attributed completed pass, per scheduled "
        "start. It is a proxy for chance creation. The native repeat estimates simulator variability. Layout-"
        "clustered intervals are descriptive, and session totals are saved separately. This stage uses one "
        "action per rollout and trains a contextual bandit. Sequential RL and full refereed matches require "
        "a hook that can re-arm across possessions.", "",
    ])
    offline_path = output / "heads" / "offline.json"
    if offline_path.exists():
        offline = json.loads(offline_path.read_text())
        lines.extend(["## Logged validation", "",
                      "| Input | Model overrides | Shot log loss | DR shot delta vs native (95% interval) |",
                      "|---|---:|---:|---:|"])
        for arm, scores in offline["models"].items():
            value = scores["paired_dr_vs_native"]["shot"]
            low, high = value["cluster_ci95"]
            lines.append(f"| {arm} | {scores['override_count']}/{scores['shot']['n']} | {scores['shot']['log_loss']:.3f} "
                         f"| {value['difference']:+.1%} [{low:+.1%}, {high:+.1%}] |")
        lines.append("")
    if metrics:
        lines.extend([f"## Live evaluation across {metrics['layouts']} layouts", "",
                      "| Arm | Starts | Eligible | Alternate launched | Completions | Shots after pass | Late control | Turnovers |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm, values in metrics["arms"].items():
            fields = ("scheduled", "eligible", "alternate_launched", "completion", "shot", "team_control_last_500ms", "turnover")
            lines.append(f"| {arm} | " + " | ".join(str(values[key]) for key in fields) + " |")
        lines.append("")
        if not any(metrics["arms"][arm]["alternate_launched"] for arm in MODES):
            lines.extend(["No learned alternate has reached a kick in the completed evaluation batches. "
                          "The shot comparison therefore has no verified learned pass intervention to assess.", ""])
    temporary = output / "MORNING.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output / "MORNING.md")


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("output", "dataset", "checkpoint", "catalog", "lombok"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--hours", type=float, default=7)
    parser.add_argument("--batches", type=int, default=60)
    parser.add_argument("--batch-layouts", type=int, default=40)
    parser.add_argument("--commission-layouts", type=int, default=32)
    args = parser.parse_args()
    if min(args.hours, args.batches, args.batch_layouts, args.commission_layouts) <= 0 or args.commission_layouts > 100:
        parser.error("Use positive budgets and at most 100 commissioning layouts")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    metrics = None
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        catalog = json.loads(args.catalog.read_text())
        locked = {row["block"] for row in catalog["layouts"]}
        development = set()
        index = json.loads((args.dataset / "dataset_index.json").read_text())
        for shard in index["shards"]:
            development.update(row["block"] for row in json.loads((args.dataset / shard["directory"] / "schedule.json").read_text()))
        plan = schedule(61100, args.commission_layouts, -1, {**ARMS, "forced_alternate": "ALTERNATE"})
        batches = [schedule(62000 + i * args.batch_layouts, args.batch_layouts, i, ARMS) for i in range(args.batches)]
        planned = {row["block"] for row in plan + [row for batch in batches for row in batch]}
        if planned & (development | locked) or len(planned) != args.commission_layouts + args.batches * args.batch_layouts:
            raise ValueError("Commissioning and evaluation layouts must be disjoint from the existing catalogs")
        write_json(output / "evaluation_schedule.json", batches)
        protocol = {"seed": SEED, "checkpoint_sha256": checksum(args.checkpoint),
                    "development_index_sha256": checksum(args.dataset / "dataset_index.json"),
                    "sealed_catalog_sha256": checksum(args.catalog), "history_frames": CONTEXT,
                    "holdout": [62000, 62000 + args.batches * args.batch_layouts - 1],
                    "hours": args.hours, "shot_margin": SHOT_MARGIN, "launch_tolerance": LAUNCH_TOLERANCE,
                    "deadline_ms": DEADLINE_MS, "ticks_per_start": TICKS}
        write_json(output / "protocol.json", protocol)
        heads = output / "heads"
        heads.mkdir()
        report(output, "Fitting CPU receiver heads")
        fit(args.dataset, args.checkpoint, heads, context=CONTEXT, shot_margin=SHOT_MARGIN)
        write_json(heads / "provenance.json", {**protocol, "weights_sha256": {
            path.name: checksum(path) for path in sorted(heads.glob("*_launch.npz")) + sorted(heads.glob("*_shot.npz"))}})

        def scorer():
            return LiveScorer(args.checkpoint, heads, context=CONTEXT, shot_margin=SHOT_MARGIN)

        report(output, "Commissioning the live simulator")
        path = output / "commissioning"
        smoke = summarize(evaluate(path, plan, args.lombok, scorer))
        write_json(path / "metrics.json", smoke)
        if not smoke["arms"]["forced_alternate"]["alternate_launched"]:
            raise RuntimeError("Commissioning failed to verify a forced alternate at the kick")
        if not any(smoke["arms"][arm]["statuses"].get("policy_native", 0)
                   or smoke["arms"][arm]["statuses"].get("policy_override", 0) for arm in MODES):
            raise RuntimeError("Commissioning failed to verify any accepted learned scorer response")
        rows = []
        stop = "Schedule completed"
        for number, batch in enumerate(batches):
            if monotonic() - started >= args.hours * 3600:
                stop = "Wall-clock budget elapsed after the last completed batch"
                break
            if shutil.disk_usage(output).free < 8 * 1024**3:
                stop = "Stopped at the 8 GiB disk reserve"
                break
            report(output, f"Running live batch {number + 1}/{args.batches}", metrics)
            rows.extend(evaluate(output / f"batch_{number:03d}", batch, args.lombok, scorer))
            metrics = summarize(rows)
            write_json(output / "metrics.json", metrics)
            print(f"Completed {metrics['layouts']} paired layouts in {monotonic()-started:.1f} s", flush=True)
        report(output, stop, metrics)
    except Exception as error:
        report(output, "Stopped with an error", metrics, f"`{type(error).__name__}` — {error}")
        raise
    finally:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
