"""Capture independent repeats of matched Sumatra support interventions."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .support_campaign import causal_window, run_probe, state_hash
from .support_corpus import pack_layout, physics_signature
from .support_repeat_audit import candidate_events, groups, physical_distances


LAYOUTS = tuple(range(30000, 30050))
REPEATS = 5
CONDITIONS = {"static": {"release_ticks": 10, "override_duration_ms": 600, "dynamic_pretrigger": False},
              "dynamic": {"release_ticks": 80, "override_duration_ms": 1300, "dynamic_pretrigger": True}}
MARGINS = {"defender_disp_m": 1e-6, "lane_open_delta_m": 1e-6, "same_pos_shot": 1e-6, "composite_value": .01}
DENSE = ("defender_disp_m", "lane_open_delta_m")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_repeat(directory, condition, plan):
    protocol = read(directory / "protocol.json")
    runtime = read(directory / "runtime.json")
    options = CONDITIONS[condition]
    actuators = "idle_until_referee_release" if options["dynamic_pretrigger"] else "all_robots_idle"
    expected = {"layout_ids": list(LAYOUTS), "replicates": 5, "min_legal": 2, "action_order_seed": 11,
                "start_generator": "balanced_starts_v5", "seed_native_math": True, "synchronous_skills": True,
                "paused_release": True, "lockstep_warmup": True, "normalize_held_command_feedback": True,
                "pretrigger_actuator_policy": actuators, "override_duration_ms": options["override_duration_ms"],
                "release_physics_ticks_before_t0": options["release_ticks"]}
    if (runtime["status"] != "completed" or any(protocol[key] != value for key, value in expected.items())
            or read(directory / "private_controller.json")["binary_sha256"] != plan["controller_sha256"]
            or read(directory / "build.json")["lombok_sha256"] != plan["lombok_sha256"]):
        raise ValueError(f"Incomplete or incompatible audit repeat at {directory}")
    return runtime


def capture(root, java, lombok, controller, workers, port):
    root.mkdir(parents=True, exist_ok=True)
    plan = {"layouts": list(LAYOUTS), "repeats": REPEATS, "conditions": CONDITIONS, "action_order_seed": 11,
            "controller_sha256": checksum(controller), "lombok_sha256": checksum(lombok)}
    plan_path = root / "schedule.json"
    if plan_path.exists():
        if read(plan_path) != plan:
            raise ValueError("Existing audit schedule differs")
    else:
        write_json(plan_path, plan)
    assignments = [(condition, repeat) for repeat in range(REPEATS) for condition in CONDITIONS]

    def worker(index):
        for condition, repeat in assignments[index::workers]:
            destination = root / f"{condition}_{repeat}"
            options = CONDITIONS[condition]
            if not destination.exists():
                run_probe(destination, len(LAYOUTS), java, True, support=True, lombok=lombok,
                          synchronous_skills=True, hold_before_trigger=True, layout_ids=list(LAYOUTS),
                          seed_native_math=True, normalize_held_feedback=True, paused_release=True,
                          starts_version=5, lockstep_warmup=True, private_controller_binary=controller,
                          private_port_base=port + index * 10, physics_trace_ticks=0,
                          action_order_seed=11, min_legal=2, **options)
            validate_repeat(destination, condition, plan)
            print(f"Captured {condition} repeat {repeat + 1}/{REPEATS}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(worker, range(workers)):
            pass


def agreement(left, right, legal, margin):
    """Compare signed legal action pairs symmetrically, giving single ties half credit."""
    actions = np.flatnonzero(legal)
    first, second = np.triu_indices(len(actions), 1)
    left = left[actions[first]] - left[actions[second]]
    right = right[actions[first]] - right[actions[second]]
    left = np.where(np.abs(left) > margin, np.sign(left), 0)
    right = np.where(np.abs(right) > margin, np.sign(right), 0)
    informative = (left != 0) | (right != 0)
    return float(((1 + left[informative] * right[informative]) / 2).sum()), int(informative.sum())


def summary(layout_totals):
    samples = np.asarray(layout_totals, dtype=np.float64)
    rng = np.random.default_rng(130050)
    draws = rng.integers(len(samples), size=(4000, len(samples)))
    totals = samples[draws].sum(axis=1)
    result = {}
    for index, name in enumerate(MARGINS):
        scores, count = samples[:, index].sum(axis=0)
        valid = totals[:, index, 1] > 0
        ratios = totals[valid, index, 0] / totals[valid, index, 1]
        result[name] = {"concordance": float(scores / count) if count else None,
                        "informative_action_pairs": int(count),
                        "contributing_layouts": int((samples[:, index, 1] > 0).sum()),
                        "layout_ci95": np.quantile(ratios, [.025, .975]).tolist() if len(ratios) else None}
    return result


def qualifies(static, dynamic):
    return (dynamic["within_repeat_state_hash_match"] >= .98
            and dynamic["between_repeat_state_hash_match"] >= .98
            and all(static["concordance"][name]["concordance"] is not None
                    and dynamic["concordance"][name]["concordance"] is not None
                    and dynamic["concordance"][name]["concordance"] >= .65
                    and dynamic["concordance"][name]["concordance"] > static["concordance"][name]["concordance"]
                    for name in DENSE))


def moving(row):
    """Require genuine ball or robot positional change above the state-hash scale."""
    def positions(frame):
        robots = sorted(frame["robots"], key=lambda robot: (robot["team"], robot["id"]))
        return [*frame["ball"]["position_m"], *(xy for robot in robots for xy in robot["pose_m_rad"][:2])]

    history = causal_window(row["history"], row["intervention_state"]["timestamp_ns"])
    return bool((np.ptp(np.asarray([positions(frame) for frame in history]), axis=0) >= 1e-4).any())


def input_signature(row):
    trigger = row["intervention_state"]["timestamp_ns"]
    return (state_hash(row["intervention_observation"]), row["decision_context"], row["controlled_robot"],
            candidate_events(row), tuple(map(physics_signature, causal_window(row["history"], trigger))),
            tuple(map(physics_signature, row["target_prefix_physics"])))


def rollout_values(packed):
    import torch
    from .support_learning import HEAD_FIELDS, LABEL_INDEX, tactical_value

    outputs = packed["outcomes"][:, LABEL_INDEX].astype(np.float64)
    composite = tactical_value(torch.from_numpy(outputs)).numpy()
    return [outputs[:, HEAD_FIELDS.index(name)] if name != "composite_value" else composite for name in MARGINS]


def analyze(root, condition):
    plan = read(root / "schedule.json")
    paths, sources = [], []
    for index in range(REPEATS):
        directory = root / f"{condition}_{index}"
        runtime = validate_repeat(directory, condition, plan)
        path = directory / "states.jsonl"
        digest = checksum(path)
        if digest != read(directory / "support_interface.json")["source_sha256"]:
            raise ValueError(f"Audit trace changed after capture at {directory}")
        paths.append(path)
        sources.append({"repeat": index, "source_sha256": digest, "runtime": runtime,
                        "protocol_sha256": checksum(directory / "protocol.json")})
    counts, family_counts, exposure = Counter(), Counter(), []
    within_fields, first_history_divergence = Counter(), Counter()
    trigger_distances = []
    layout_counts, layout_totals = [], []
    with ExitStack() as stack:
        streams = [groups(stack.enter_context(path.open(encoding="utf-8"))) for path in paths]
        for records in zip(*streams, strict=True):
            layout, first = records[0]
            family = first[0]["source_family"]
            if any(identity != layout or rows[0]["source_family"] != family for identity, rows in records):
                raise ValueError("Repeat schedules differ in layout ID or source family")
            family_counts[family] += 1
            hashes, eligible_slates, values, signatures = [], [], [], []
            for _, rows in records:
                quality, packed = pack_layout(rows, min_legal=2)
                within_fields.update(field for field, matches in quality["matches"].items() if matches)
                counts["motion_contexts"] += sum(map(moving, rows))
                counts["legal_matched_repeat_slates"] += quality["included"]
                counts["reset_state_matches"] += len({state_hash(row["initial"]) for row in rows}) == 1
                counts["native_math_state_matches_at_t0"] += len({row["native_math_state_at_t0"] for row in rows}) == 1
                hashes.append(tuple(state_hash(row["intervention_state"]) for row in rows))
                if len(set(hashes[-1])) != 1:
                    histories = [causal_window(row["history"], row["intervention_state"]["timestamp_ns"]) for row in rows]
                    first_tick = next((index for index, frames in enumerate(zip(*histories, strict=True))
                                       if len({state_hash(frame) for frame in frames}) != 1), None)
                    trigger = rows[0]["intervention_state"]["timestamp_ns"]
                    offset = "trigger_only" if first_tick is None else str((histories[0][first_tick]["timestamp_ns"] - trigger) // 1_000_000)
                    first_history_divergence[offset] += 1
                    trigger_distances.append(np.max([physical_distances(rows[0]["intervention_state"], row["intervention_state"])
                                                     for row in rows[1:]], axis=0))
                eligible = quality["legal_by_action"] if quality["included"] else [False] * len(rows)
                eligible_slates.append(eligible)
                signatures.append(input_signature(rows[0]) if quality["included"] else None)
                values.append(rollout_values(packed) if packed is not None else None)
                for index, row in enumerate(rows):
                    if index and quality["eligible_by_action"][index]:
                        exposure.append(sum(event["event"] == "waypoint_applied" for event in row["support_events"]))

            within = sum(len(set(repeat)) == 1 for repeat in hashes)
            between, comparable = 0, 0
            totals = np.zeros((len(MARGINS), 2))
            for a, b in combinations(range(REPEATS), 2):
                parity = hashes[a] == hashes[b]
                between += parity
                if not parity or signatures[a] is None or signatures[a] != signatures[b]:
                    continue
                legal = np.asarray(eligible_slates[a]) & np.asarray(eligible_slates[b])
                if legal.sum() < 2:
                    continue
                comparable += 1
                for index, margin in enumerate(MARGINS.values()):
                    totals[index] += agreement(values[a][index], values[b][index], legal, margin)
            counts["within_repeat_state_matches"] += within
            counts["between_repeat_state_matches"] += between
            counts["comparable_repeat_pairs"] += comparable
            layout_counts.append({"layout_id": layout, "family": family, "within": within,
                                  "between": between, "comparable": comparable})
            layout_totals.append(totals)

    if [row["layout_id"] for row in layout_counts] != list(LAYOUTS):
        raise ValueError("The audit needs the full fixed 50-layout schedule")
    scheduled = len(LAYOUTS) * REPEATS
    between = scheduled * (REPEATS - 1) // 2
    return {"sources": sources, "families": dict(family_counts), "scheduled_repeat_layouts": scheduled,
            "scheduled_between_repeat_pairs": between, "counts": dict(counts),
            "within_repeat_state_hash_match": counts["within_repeat_state_matches"] / scheduled,
            "between_repeat_state_hash_match": counts["between_repeat_state_matches"] / between,
            "within_repeat_field_matches": dict(within_fields),
            "first_history_divergence_ms_before_trigger": dict(first_history_divergence),
            "trigger_difference_columns": ["ball_position_m", "largest_robot_position_m"],
            "mismatched_trigger_distance_p50_p95_max": np.quantile(trigger_distances, [.5, .95, 1], axis=0).tolist()
                if trigger_distances else None,
            "motion_context_fraction": counts["motion_contexts"] / (scheduled * 5),
            "assigned_non_native_trials": len(exposure),
            "applied_waypoint_ticks_p0_p50_p95_p100": np.quantile(exposure, [0, .5, .95, 1]).tolist() if exposure else None,
            "concordance": summary(layout_totals), "layouts": layout_counts}


def audit(root, output):
    conditions = {condition: analyze(root, condition) for condition in CONDITIONS}
    result = {"schema": "support-snr-v1", "schedule": read(root / "schedule.json"),
              "schedule_sha256": checksum(root / "schedule.json"), "tie_margins": MARGINS,
              "conditions": conditions, "gate_13a_pass": qualifies(conditions["static"], conditions["dynamic"])}
    write_json(output, result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture_args = commands.add_parser("capture")
    for name in ("output", "java", "lombok", "controller"):
        capture_args.add_argument(f"--{name}", required=True, type=Path)
    capture_args.add_argument("--workers", type=int, choices=(1, 2, 4), default=2)
    capture_args.add_argument("--port", type=int, default=13710)
    audit_args = commands.add_parser("audit")
    audit_args.add_argument("--captures", required=True, type=Path)
    audit_args.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.output, args.java, args.lombok, args.controller, args.workers, args.port)
    else:
        print({"gate_13a_pass": audit(args.captures, args.output)["gate_13a_pass"]})


if __name__ == "__main__":
    main()
