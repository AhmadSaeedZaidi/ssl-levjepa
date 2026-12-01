"""Causal observations, split isolation, and reproducibility gates for support experiments."""
from argparse import ArgumentParser
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import os
import subprocess
import time

import numpy as np

from .experiment import checksum, write_json
from .layout import ROOT


PERIOD_NS = 50_000_000
GUARD_NS = 10_000_000
HISTORY = 16
FAMILIES = ("open_midfield_transition", "wing_overload", "central_press", "set_piece_direct")
ACTIONS = ("native", "stretch_wide", "cut_behind_defender", "check_to_ball", "weak_side_pocket")
SPLITS = {"train": [100000, 109999], "val": [110000, 111999],
          "locked_test": [112000, 114399], "live_eval": [120000, 122399]}


def validate_ranges(ranges):
    if set(ranges) != set(SPLITS):
        raise ValueError("All four split ranges are required")
    ordered = sorted(ranges.values())
    if any(len(bounds) != 2 or bounds[0] > bounds[1] for bounds in ordered):
        raise ValueError("Invalid inclusive layout range")
    if any(left[1] >= right[0] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Split layout ranges overlap")


def causal_window(frames, trigger_ns):
    window = [frame for frame in frames if frame["timestamp_ns"] <= trigger_ns - GUARD_NS][-HISTORY:]
    stamps = [frame["timestamp_ns"] for frame in window]
    if len(stamps) != HISTORY or any(b - a != PERIOD_NS for a, b in zip(stamps, stamps[1:])):
        raise ValueError("Need sixteen distinct real observations at 20 Hz")
    return window


def state_hash(frame):
    """Hash kinematics at 1e-4 resolution; encode periodic headings as sine/cosine."""
    robots = sorted(frame["robots"], key=lambda row: (row["team"], row["id"]))
    vectors = [frame["ball"]["position_m"], frame["ball"]["velocity_mps"]]
    for row in robots:
        x, y, heading = row["pose_m_rad"]
        vectors.append([x, y, np.sin(heading), np.cos(heading), *row["velocity_mps_radps"]])
    values = np.concatenate(vectors)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite state")
    payload = {"time": frame["timestamp_ns"], "ids": [(r["team"], r["id"]) for r in robots],
               "kinematics": np.rint(values * 10000).astype(np.int64).tolist()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def audit_probe(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    groups = {}
    for row in records:
        causal_window(row["history"], row["trigger"]["timestamp_ns"])
        groups.setdefault(row["layout_id"], []).append(row)
    if not groups:
        raise ValueError("No completed probe rows")
    if any(len(rows) != 5 or {r["replicate"] for r in rows} != set(range(5)) for rows in groups.values()):
        raise ValueError("Need five complete native repeats per layout")
    matches = sum(len({state_hash(r["trigger"]) for r in rows}) == 1 for rows in groups.values())
    initial = sum(len({state_hash(r["initial"]) for r in rows}) == 1 for rows in groups.values())
    history = sum(all(len({state_hash(r["history"][tick]) for r in rows}) == 1
                      for tick in range(HISTORY)) for rows in groups.values())
    result = {"layouts": len(groups), "native_repeats": len(records), "initial_state_match": initial / len(groups),
              "trigger_state_match": matches / len(groups), "missed_ai_ticks": sum(r["missed_ai_ticks"] for r in records),
              "history_state_match": history / len(groups),
              "history_frames": HISTORY, "history_span_ms": 750, "guard_ms": 10,
              "gate_trigger_parity_pass": matches / len(groups) >= .98,
              "source_sha256": checksum(path), "scope": "Native pre-intervention repeats, no action intervention yet"}
    write_json(path.with_name("reproducibility.json"), result)
    return result


def audit_support(path, *, min_legal=5):
    if type(min_legal) is not int or not 2 <= min_legal <= 5:
        raise ValueError("Minimum legal action count must be between two and five")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    groups = {}
    for row in rows:
        groups.setdefault(row["layout_id"], []).append(row)
    if not groups or any(len(group) != 5 or {r["replicate"] for r in group} != set(range(5))
                         for group in groups.values()):
        raise ValueError("Need all five action trials for each support layout")
    unsupported = [row for row in rows if row.get("status") == "unsupported_scenario"]
    completed = [row for row in rows if row.get("status") == "completed"]
    if len(unsupported) + len(completed) != len(rows):
        raise ValueError("Every trial needs an explicit completion or unsupported status")
    for row in completed:
        trigger = row["intervention_state"]["timestamp_ns"]
        if row["intervention_observation"]["timestamp_ns"] != trigger:
            raise ValueError("The encoder observation must match the actual intervention tick")
        state_hash(row["intervention_observation"])
        causal_window(row["history"], trigger)
        expected = [trigger + PERIOD_NS * i for i in range(1, 51)]
        if [frame["timestamp_ns"] for frame in row["future"]] != expected:
            raise ValueError("Need fifty real post-intervention observations through 2.5 seconds")
        if any(e["timestamp_ns"] != trigger for e in row["support_events"]
               if e["event"] in ("support_assignment", "support_candidates")):
            raise ValueError("Candidate generation and assignment must occur at the exact intervention tick")
        for frame in row["future"]:
            state_hash(frame)
    complete_groups = [group for group in groups.values() if all(r.get("status") == "completed" for r in group)]
    matches = sum(len({state_hash(r["intervention_state"]) for r in group}) == 1 for group in complete_groups)
    robot_matches = sum(len({r["controlled_robot"] for r in group}) == 1 for group in complete_groups)
    history_matches = sum(all(len({state_hash(r["history"][tick]) for r in group}) == 1
                              for tick in range(HISTORY)) for group in complete_groups)
    observation_matches = sum(len({state_hash(r["intervention_observation"]) for r in group}) == 1
                              for group in complete_groups)
    context_matches = sum(all(r.get("decision_context") for r in group)
                          and len({json.dumps(r["decision_context"], sort_keys=True) for r in group}) == 1
                          for group in complete_groups)
    def candidate_signature(row):
        candidates = [e for e in row["support_events"] if e["event"] == "support_candidates"]
        return json.dumps(candidates, sort_keys=True) if len(candidates) == 1 else None
    candidate_matches = sum(None not in (signatures := [candidate_signature(r) for r in group])
                            and len(set(signatures)) == 1 for group in complete_groups)
    eligible = [sum(any(e["event"] == "support_assignment" for e in row["support_events"])
                    for row in completed if row["replicate"] == action) for action in range(5)]
    relative_gap = (max(eligible) - min(eligible)) / max(eligible) if max(eligible) else None
    legal_assignment_mismatches = 0
    if min_legal < 5:
        for row in completed:
            legal = next((event["legal"] for event in row["support_events"]
                          if event["event"] == "support_candidates"), [False] * 5)
            assigned = any(event["event"] == "support_assignment" for event in row["support_events"])
            expected = legal[0] and sum(legal) >= min_legal and legal[row["replicate"]]
            legal_assignment_mismatches += int(assigned != expected)
    eligibility_pass = relative_gap is not None and relative_gap < .01
    if min_legal < 5:
        eligibility_pass = bool(sum(eligible)) and legal_assignment_mismatches == 0
    halted_ball_drifts = [max(float(np.linalg.norm(np.asarray(frame["ball"]["position_m"])
                                  - row["initial"]["ball"]["position_m"]))
                              for frame in [*row["history"], row["trigger"]]
                              if frame["timestamp_ns"] <= row["trigger"]["timestamp_ns"])
                          for row in completed if row.get("mode") == "halted_zero_velocity"]
    result = {"layouts": len(groups), "trials": len(rows), "completed_layouts": len(complete_groups),
              "unsupported_trials": len(unsupported), "unsupported_families": sorted({r["source_family"] for r in unsupported}),
              "intervention_state_hash_match": matches / len(groups),
              "intervention_observation_hash_match": observation_matches / len(groups),
              "decision_context_match": context_matches / len(groups),
              "history_state_hash_match": history_matches / len(groups),
              "controlled_robot_match": robot_matches / len(groups),
              "candidate_set_match": candidate_matches / len(groups),
              "eligibility_relative_gap": relative_gap,
              "min_legal": min_legal, "legal_assignment_mismatches": legal_assignment_mismatches,
              "halted_ball_displacement_max_m": max(halted_ball_drifts, default=0.),
              "gate_support_cohort_pass": not unsupported and matches / len(groups) >= .98
                  and observation_matches / len(groups) >= .98
                  and context_matches / len(groups) >= .98
                  and history_matches / len(groups) >= .98
                  and candidate_matches / len(groups) >= .98 and robot_matches / len(groups) >= .98
                  and eligibility_pass
                  and max(halted_ball_drifts, default=0.) <= .001
                  and not sum(r["missed_ai_ticks"] for r in completed),
              "eligible_by_action": eligible, "waypoint_application_frames": sum(
                  e["event"] == "waypoint_applied" for row in completed for e in row["support_events"]),
              "candidate_legal_masks": [e["legal"] for row in completed for e in row["support_events"]
                                        if e["event"] == "support_candidates"],
              "scope": "Release-frame support interface smoke, shot labels and inference gate still pending",
              "source_sha256": checksum(path)}
    if any("outcome_ticks_100hz" in row for row in completed):
        result["native_shot_balance"] = native_shot_balance(row for row in completed if row["replicate"] == 0)
    write_json(path.with_name("support_interface.json"), result)
    return result


def native_shot_balance(rows):
    from .pass_history_study import team_outcomes

    family = {name: {"starts": 0, "team_shot_starts": 0, "team_shots": 0,
                     "unclassified_kicks": 0} for name in FAMILIES}
    seen = set()
    for row in rows:
        if row["replicate"] != 0 or row["layout_id"] in seen or row.get("status") != "completed":
            raise ValueError("Native shot audit requires one completed native trial per layout")
        seen.add(row["layout_id"])
        trigger = row["intervention_state"]["timestamp_ns"]
        ticks = row["outcome_ticks_100hz"]
        if [tick["timestamp_ns"] for tick in ticks] != [trigger + GUARD_NS*i for i in range(1, 251)]:
            raise ValueError("Outcome telemetry requires all 250 post-trigger physics ticks")
        team = row["decision_context"]["team"]
        outcome = team_outcomes(ticks, {"observer": row["offense_observations"], "team": team})
        counts = family[row["source_family"]]
        counts["starts"] += 1
        counts["team_shot_starts"] += outcome["team_shot"]
        counts["team_shots"] += sum(shot["actor"][0] == team for shot in outcome["shots"])
        counts["unclassified_kicks"] += sum(kick["actor"][0] == team for kick in outcome["unclassified_kicks"])
    total = sum(counts["team_shots"] for counts in family.values())
    max_share = max(counts["team_shots"] for counts in family.values()) / total if total else None
    upper_share = worst_case_shot_share(family)
    return {"by_family": family, "team_shots": total, "max_family_share": max_share,
            "max_family_share_if_unclassified_are_shots": upper_share,
            "gate_shot_share_pass": max_share is not None and max_share <= .35
            and all(counts["starts"] and counts["team_shots"] for counts in family.values()),
            "scope": "All scheduled native starts. Shots require a physical kick and its acknowledged native goal move."}


def worst_case_shot_share(families):
    total = sum(family["team_shots"] for family in families.values())
    if not total:
        return None
    return max((family["team_shots"] + family["unclassified_kicks"]) / (total + family["unclassified_kicks"])
               for family in families.values())


def phase_zero_metrics(manifest, support, latency):
    criteria = manifest["gate0"]
    shot_audit = support["native_shot_balance"]
    families = shot_audit["by_family"]
    eligible = support["eligible_by_action"]
    max_share = shot_audit["max_family_share"]
    upper_share = worst_case_shot_share(families)
    gap = (max(eligible) - min(eligible)) / max(eligible) if max(eligible, default=0) else None
    p99 = latency["latency_ms_p50_p95_p99"][2]
    starts = latency["scheduled_starts"]
    on_time = latency["statuses"].get("within_deadline", 0)
    checks = {
        "cohort_complete": support["layouts"] == support["completed_layouts"] and support["layouts"] >= 100
        and support["trials"] == support["layouts"] * len(ACTIONS),
        "cohort_parity": support["gate_support_cohort_pass"]
        and support["intervention_state_hash_match"] >= criteria["trigger_hash_match"]
        and len(eligible) == len(ACTIONS) and gap is not None and gap < criteria["eligible_relative_difference_max"],
        "four_family_shot_balance": set(families) == set(manifest["families"]) and shot_audit["gate_shot_share_pass"]
        and max_share is not None and max_share <= criteria["shot_family_share_max"]
        and upper_share is not None and upper_share <= criteria["shot_family_share_max"],
        "dummy_latency": starts >= 200 and starts - on_time == criteria["dummy_fallbacks"]
        and p99 is not None and 0 <= p99 < criteria["dummy_p99_ms_exclusive"]
        and latency["shadow_latency_thresholds_met"],
    }
    return {"simulator_checks_pass": all(checks.values()), "checks": checks, "eligible_by_action": eligible,
            "checked_layouts": support["layouts"], "minimum_layouts": 100,
            "eligibility_relative_gap": gap, "native_shot_max_share": max_share,
            "native_shot_worst_case_max_share": upper_share, "dummy_p99_ms": p99,
            "dummy_starts": starts, "dummy_fallbacks": starts - on_time}


def run_probe(output, layouts, java, fixed_possession=False, *, support=False, lombok=None,
              synchronous_skills=False, fresh_process_per_action=False, first_release=False,
              hold_before_trigger=False, layout_ids=None, release_ticks=10, seed_native_math=False,
              reset_skills=False, normalize_held_feedback=False, dummy_onnx=None, paused_release=False,
              revised_starts=False, native_shot_only=False, starts_version=None, fresh_process_per_layout=False,
              lockstep_warmup=False, full_onnx=None, onnx_entities=13, onnx_threads=1, deadline_shadow=False,
              prepare_history=False, warm_deadline_worker=False, private_controller_binary=None, private_port_base=None,
              stable_bot_id_hash=False, seeded_pathfinder=False, physics_trace_ticks=10, ordered_pass_sampling=False,
              warm_decision_path=False, action_order_seed=None, live_policy_export=None, tooling_policy=False,
              fixed_policy_action=None, min_legal=5, dynamic_pretrigger=False, override_duration_ms=800):
    """Compile and measure the pinned native reset interface in a bounded smoke run."""
    from .simulator import SUMATRA_RUNTIME, SUMATRA_COMMIT
    if dynamic_pretrigger and (not (support and hold_before_trigger and paused_release and lockstep_warmup)
                               or first_release or release_ticks != 80):
        raise ValueError("Dynamic history needs synchronized support mode and 80 native release ticks")
    if not 10 <= override_duration_ms <= 1500 or override_duration_ms % 10 or (not support and override_duration_ms != 800):
        raise ValueError("Support override duration must be on the 10 ms physics grid up to 1500 ms")
    if type(min_legal) is not int or not 2 <= min_legal <= 5 or (min_legal != 5 and not support):
        raise ValueError("Variable legal candidates require support mode and a minimum between two and five")
    if fixed_policy_action is not None and (type(fixed_policy_action) is not int or not 0 <= fixed_policy_action < 5
            or not (support and fixed_possession and synchronous_skills and hold_before_trigger)
            or full_onnx is not None or dummy_onnx is not None or native_shot_only or live_policy_export is not None
            or fresh_process_per_action):
        raise ValueError("Fixed policy controls require a single legal action index, controlled starts and no learned model")
    live_policy = None
    if tooling_policy and live_policy_export is None:
        raise ValueError("An interface-check policy requires an explicit export bundle")
    if live_policy_export is not None:
        if not (support and fixed_possession and synchronous_skills and hold_before_trigger) or full_onnx is not None or dummy_onnx is not None or native_shot_only or deadline_shadow:
            raise ValueError("Live policies need a controlled support start and their own export, without shadow/native-only modes")
        from .support_deployment import load_policy_export
        live_policy = load_policy_export(live_policy_export, list(range(layouts)) if layout_ids is None else layout_ids,
                                         tooling=tooling_policy)
        full_onnx, onnx_entities = Path(live_policy["model"]), live_policy["entity_slots"]
        deadline_shadow = True

    if fresh_process_per_action and (layouts != 1 or not support):
        raise ValueError("Fresh-process diagnosis requires exactly one support layout")
    if fresh_process_per_layout and (not support or fresh_process_per_action):
        raise ValueError("Fresh process per layout requires support mode and is exclusive with per-action isolation")
    if first_release and not support:
        raise ValueError("First-release diagnosis requires support intervention")
    if hold_before_trigger and not support:
        raise ValueError("Pre-trigger hold requires support intervention")
    if paused_release and not (support and hold_before_trigger):
        raise ValueError("Paused release requires support idle hold")
    if (revised_starts or starts_version is not None) and not support:
        raise ValueError("Revised starts are a support scenario diagnostic")
    if revised_starts and starts_version is not None:
        raise ValueError("Choose one start generator")
    start_version = starts_version or (2 if revised_starts else 1)
    if start_version not in (1, 2, 3, 4, 5):
        raise ValueError("Unknown start generator")
    generator = "support_starts_v1" if start_version == 1 else f"balanced_starts_v{start_version}"
    if native_shot_only and (not support or fresh_process_per_action or dummy_onnx):
        raise ValueError("Native shot diagnostics require support mode without fresh per-action processes or ONNX")
    if (seed_native_math or reset_skills) and not support:
        raise ValueError("Native RNG and skill-reset diagnostics require support intervention")
    if normalize_held_feedback and not (hold_before_trigger and synchronous_skills and support):
        raise ValueError("Held feedback normalization requires a support idle hold and synchronous skills")
    if lockstep_warmup and not (fixed_possession and support and synchronous_skills and hold_before_trigger):
        raise ValueError("Lockstep warm-up requires a fixed-possession support start with synchronized idle hold")
    if dummy_onnx is not None and (not support or not Path(dummy_onnx).is_file()):
        raise ValueError("Dummy ONNX requires support mode and an existing model file")
    if full_onnx is not None and (not support or dummy_onnx is not None or not Path(full_onnx).is_file()
                                 or not 3 <= onnx_entities <= 23 or onnx_threads < 1):
        raise ValueError("Full-graph shadow scoring requires support mode, a single export and valid ORT dimensions")
    if deadline_shadow and full_onnx is None:
        raise ValueError("Deadline shadow scoring requires the full ONNX graph")
    if prepare_history and full_onnx is None:
        raise ValueError("Pre-decision history preparation requires a full ONNX deployment")
    if warm_deadline_worker and not deadline_shadow:
        raise ValueError("Worker warm-up requires deadline shadow scoring")
    if warm_decision_path and not (fixed_possession and (deadline_shadow or fixed_policy_action is not None)):
        raise ValueError("Decision-path warm-up requires fixed HALT starts and either a fixed control or deadline scoring")
    if action_order_seed is not None and (not support or not -(2**63) <= action_order_seed < 2**63):
        raise ValueError("Action ordering needs support mode and a signed 64-bit seed")
    if not 0 <= physics_trace_ticks <= 250:
        raise ValueError("Physics trace must stay within the 2.5 second rollout")
    if ((private_controller_binary is None) != (private_port_base is None)
            or (private_controller_binary is not None and not support)):
        raise ValueError("A private controller requires support mode, its pinned executable and an explicit port block")
    if (stable_bot_id_hash or seeded_pathfinder or ordered_pass_sampling) and (not support or (layout_ids and any(layout >= min(r[0] for r in SPLITS.values()) for layout in layout_ids))):
        raise ValueError("The stable robot ID hash is a development-only Sumatra diagnostic")
    if release_ticks < 0 or release_ticks % 5:
        raise ValueError("Release ticks must be a nonnegative multiple of five")
    if layout_ids is not None and (len(layout_ids) != layouts or len(set(layout_ids)) != layouts
                                   or any(value < 0 for value in layout_ids)):
        raise ValueError("Layout IDs must be nonnegative, unique, and match the declared count")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runtime, controller_command = SUMATRA_RUNTIME, None
    if private_controller_binary is not None:
        from .private_controller import configure
        runtime, controller_command = configure(output, SUMATRA_RUNTIME, Path(private_controller_binary), private_port_base)
    started = time.monotonic()
    timeout_seconds = max(110, layouts * (40 if fresh_process_per_layout else 24 if dynamic_pretrigger else 12 if support else 5))
    jars = sorted((SUMATRA_RUNTIME / "lib").glob("*.jar"))
    classpath = os.pathsep.join(map(str, jars))
    sources = [ROOT / "simulation/sumatra/java" / name for name in
               ("SupportResetProbe.java", "TacticalStarts.java", "SumatraRecorder.java", "SupportTrial.java", "SupportPolicy.java",
                "NativeOnnxScorer.java", "SupportFeatures.java", "DeadlineSupportPolicy.java")]
    vm_options = ["-Xmx2g", "--enable-preview"]
    if dummy_onnx is not None or full_onnx is not None:
        vm_options.append("--enable-native-access=ALL-UNNAMED")
    if seed_native_math:
        vm_options.extend(["--add-opens=java.base/java.lang=ALL-UNNAMED",
                           "--add-opens=java.base/java.util=ALL-UNNAMED"])
    command = [str(java), *vm_options, "-cp", os.pathsep.join([str(output), classpath]),
               "SupportResetProbe", str(output / "states.jsonl"), str(layouts)]
    classpath_index = command.index("-cp") + 1
    output_index = command.index("SupportResetProbe") + 1
    if fixed_possession:
        command.append("fixed_possession")
    if support:
        if not fixed_possession:
            raise ValueError("Support smoke currently requires the controlled fixed-possession start")
        command[classpath_index] = os.pathsep.join([str(output / "classes"), classpath])
        command.append("support")
    if synchronous_skills and not support:
        raise ValueError("Synchronous skill scheduling is currently a support-only diagnostic")
    single_action = 0 if native_shot_only or live_policy else fixed_policy_action
    if support:
        command.extend(["sync_skills" if synchronous_skills else "async_skills", "-1" if single_action is None else str(single_action),
                        "first_release" if first_release else "after_ten_release_frames",
                        "hold_before_trigger" if hold_before_trigger else "native_actuators",
                        ",".join(map(str, layout_ids)) if layout_ids is not None else "-", str(release_ticks),
                        "seed_math" if seed_native_math else "native_math",
                        "reset_skills" if reset_skills else "native_skill_reset",
                        "normalize_held_feedback" if normalize_held_feedback else "native_command_feedback",
                        str(Path(dummy_onnx).resolve()) if dummy_onnx is not None else "-",
                        "paused_release" if paused_release else "release_on_physics_tick",
                        generator, "lockstep_warmup" if lockstep_warmup else "legacy_warmup",
                        str(Path(full_onnx).resolve()) if full_onnx is not None else "-",
                        str(onnx_entities), str(onnx_threads), "learned_policy" if live_policy else "deadline_shadow" if deadline_shadow else "direct_shadow",
                        "prepare_history_before_trigger" if prepare_history else "pack_history_at_trigger",
                        "warm_deadline_worker" if warm_deadline_worker else "warm_main_thread", str(physics_trace_ticks),
                        "warm_decision_path_during_halt" if warm_decision_path else "no_decision_path_warmup",
                        "-" if action_order_seed is None else str(action_order_seed),
                        str(live_policy["gate"]["minimum_gain"]) if live_policy else ".02",
                        str(live_policy["gate"]["maximum_extra_risk"]) if live_policy else ".025",
                        "native_only" if live_policy and live_policy["gate"]["native_only"] else "score_candidates",
                        "-1" if fixed_policy_action is None else str(fixed_policy_action), str(min_legal),
                        "dynamic_pretrigger" if dynamic_pretrigger else "static_pretrigger", str(override_duration_ms)])
    schedule = list(range(layouts)) if layout_ids is None else list(layout_ids)
    commands = [command]
    if fresh_process_per_action:
        commands = []
        for action in range(5):
            trial_command = list(command)
            trial_command[output_index] = str(output / f"action_{action}.jsonl")
            trial_command[output_index + 5] = str(action)
            commands.append(trial_command)
    if fresh_process_per_layout:
        commands = []
        for layout in schedule:
            trial_command = list(command)
            trial_command[output_index] = str(output / f"layout_{layout:06}.jsonl")
            trial_command[output_index + 1] = "1"
            trial_command[output_index + 8] = str(layout)
            commands.append(trial_command)
    write_json(output / "protocol.json", {"sumatra_pin": SUMATRA_COMMIT, "layouts": layouts,
               "replicates": 1 if native_shot_only or live_policy or fixed_policy_action is not None else 5,
               "scheduled_actions": [single_action] if single_action is not None else list(range(5)),
               "source_sha256": {p.name: checksum(p) for p in sources},
               "live_policy": live_policy,
               "fixed_policy_action": fixed_policy_action,
               "min_legal": min_legal,
               "execution_contract": "support-execution-v1" if live_policy or fixed_policy_action is not None else None,
               "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "command": command, "trigger_tick": 81, "timeout_seconds": timeout_seconds,
               "source_families": FAMILIES, "support": support,
               "synchronous_skills": synchronous_skills,
               "lockstep_warmup": lockstep_warmup,
               "seed_native_math": seed_native_math,
               "paused_release": paused_release,
               "start_generator": generator,
               "family_mixture_per_100": dict(zip(FAMILIES, (38, 20, 25, 17) if start_version == 5 else (25,) * 4)),
               "reset_skill_module": reset_skills,
               "normalize_held_command_feedback": normalize_held_feedback,
               "dummy_onnx": None if dummy_onnx is None else {"path": str(Path(dummy_onnx).resolve()), "sha256": checksum(Path(dummy_onnx))},
               "full_onnx": None if full_onnx is None else {"path": str(Path(full_onnx).resolve()),
                    "sha256": checksum(full_onnx), "entity_slots": onnx_entities, "threads": onnx_threads},
               "deadline_shadow": deadline_shadow,
               "prepare_history_before_trigger": prepare_history,
               "warm_deadline_worker": warm_deadline_worker,
               "warm_decision_path_during_halt": warm_decision_path,
               "action_order_policy": "native_fixed" if action_order_seed is None else "seeded_fisher_yates",
               "action_order_seed": action_order_seed,
               "private_controller": controller_command is not None,
               "stable_bot_id_hash": stable_bot_id_hash,
               "seeded_pathfinder": seeded_pathfinder,
               "physics_trace_ticks": physics_trace_ticks,
               "ordered_pass_sampling": ordered_pass_sampling,
               "fresh_process_per_action": fresh_process_per_action, "commands": commands,
               "fresh_process_per_layout": fresh_process_per_layout, "layout_ids": schedule,
               "release_physics_ticks_before_t0": 0 if first_release or not support else release_ticks,
               "robot_selection": "native_support_roles_at_t0",
               "decision_schedule": "first_release_frame" if first_release else f"after_{release_ticks}_release_frames",
               "pretrigger_actuator_policy": "idle_until_referee_release" if dynamic_pretrigger else "all_robots_idle" if hold_before_trigger else "native",
               "override_duration_ms": override_duration_ms,
               "hash_schema": "kinematics-sincos-1e-4-v2",
               "python_source_sha256": {p.name: checksum(p) for p in
                   [Path(__file__), ROOT / "src/ssl_levjepa/coordination_sim.py"]}})
    status = "failed"
    try:
        if support:
            from .coordination_sim import compile_overlay
            compile_overlay(output, lombok, support=True, java=java, prepare_runtime=controller_command is None,
                            stable_bot_id_hash=stable_bot_id_hash, seeded_pathfinder=seeded_pathfinder,
                            ordered_pass_sampling=ordered_pass_sampling)
        else:
            with (output / "compiler.log").open("x") as log:
                subprocess.run([str(java), "-m", "jdk.compiler/com.sun.tools.javac.Main", "-proc:none",
                                "--enable-preview", "--release", "21",
                                "-cp", classpath, "-d", str(output), *map(str, sources)],
                               stdout=log, stderr=subprocess.STDOUT, timeout=20, check=True)
        with (output / "simulator.log").open("x") as log:
            for index, trial_command in enumerate(commands):
                controller = nullcontext()
                if controller_command is not None:
                    from .private_controller import running
                    controller = running(runtime, controller_command, output / f"controller_{index:05d}.log")
                with controller:
                    subprocess.run(trial_command, cwd=runtime, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=max(1, timeout_seconds - (time.monotonic() - started)), check=True)
        if fresh_process_per_action or fresh_process_per_layout:
            with (output / "states.jsonl").open("x") as merged:
                for trial_command in commands:
                    with Path(trial_command[output_index]).open() as chunk:
                        for line in chunk:
                            merged.write(line)
        if live_policy:
            # The live policy selects its action; these rows are not a K=5 counterfactual corpus.
            from .native_onnx import audit_full_shadow
            result = audit_full_shadow(output, capture_runtime={"wall_seconds": time.monotonic() - started,
                                                               "status": "completed"})
        elif fixed_policy_action is not None:
            from .support_eval import audit_run
            result = audit_run(output, capture_runtime={"wall_seconds": time.monotonic() - started, "status": "completed"})
        elif native_shot_only:
            with (output / "states.jsonl").open() as stream:
                result = native_shot_balance(json.loads(line) for line in stream)
            if sum(family["starts"] for family in result["by_family"].values()) != layouts:
                raise ValueError("Native shot probe completed the wrong number of layouts")
            write_json(output / "native_shot_balance.json", result)
        else:
            result = (audit_support(output / "states.jsonl", min_legal=min_legal)
                      if support else audit_probe(output / "states.jsonl"))
        status = "completed"
        return result
    finally:
        write_json(output / "runtime.json", {"wall_seconds": time.monotonic() - started, "status": status})


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("audit-probe")
    audit.add_argument("path", type=Path)
    support_audit = commands.add_parser("audit-support")
    support_audit.add_argument("path", type=Path)
    support_audit.add_argument("--min-legal", type=int, choices=range(2, 6), default=5)
    gate = commands.add_parser("phase-zero-metrics")
    gate.add_argument("--manifest", type=Path, required=True)
    gate.add_argument("--support", type=Path, required=True)
    gate.add_argument("--latency", type=Path, required=True)
    gate.add_argument("--output", type=Path, required=True)
    probe = commands.add_parser("probe")
    probe.add_argument("--output", type=Path, required=True)
    probe.add_argument("--java", type=Path, default=Path("java"))
    probe.add_argument("--layouts", type=int, default=4)
    probe.add_argument("--fixed-possession", action="store_true")
    probe.add_argument("--support", action="store_true", help="Exercise the support-role overlay after a fixed release interval")
    probe.add_argument("--lombok", type=Path)
    probe.add_argument("--synchronous-skills", action="store_true", help="Diagnose AI/skill scheduling with the native synchronous API")
    probe.add_argument("--fresh-process-per-action", action="store_true", help="One-layout diagnostic using an independent JVM for each action")
    probe.add_argument("--first-release", action="store_true", help="Schedule t0 on the first released frame and select its native support role")
    probe.add_argument("--hold-before-trigger", action="store_true", help="Apply explicit idle actions to all robots through the controlled start, then release to native execution")
    probe.add_argument("--layout-ids", type=int, nargs="+", help="Explicit development layout schedule")
    probe.add_argument("--release-ticks", type=int, default=10, help="Fixed number of 10 ms release frames before t0; multiple of five")
    probe.add_argument("--dynamic-pretrigger", action="store_true", help="Enable native actuators for the 80 release ticks before t0")
    probe.add_argument("--override-duration-ms", type=int, default=800, help="Maximum time for the legal waypoint override")
    probe.add_argument("--seed-native-math", action="store_true", help="Diagnose native Math.random with an explicit per-layout seed and RNG-state logging")
    probe.add_argument("--reset-skills", action="store_true", help="Recreate native skill executors through their module lifecycle before each episode")
    probe.add_argument("--normalize-held-feedback", action="store_true", help="Align native command/trajectory feedback with the explicitly idle pre-trigger actuators")
    probe.add_argument("--dummy-onnx", type=Path, help="Shadow-score all five actions in the live Java AI hook using this dummy model")
    probe.add_argument("--full-onnx", type=Path, help="Shadow-score the full graph on eligible live causal histories")
    probe.add_argument("--live-policy-export", type=Path, help="Execute one gated decision per layout using a trained export and its validation-selected thresholds")
    probe.add_argument("--tooling-policy", action="store_true", help="Allow an explicitly labeled untrained interface check on development layouts only")
    probe.add_argument("--fixed-policy-action", type=int, choices=range(5), help="One deadline-bounded native (0) or fixed-decoy action per layout; no neural scorer")
    probe.add_argument("--min-legal", type=int, choices=range(2, 6), default=5)
    probe.add_argument("--onnx-entities", type=int, default=13, help="Entity capacity from the full ONNX export")
    probe.add_argument("--onnx-threads", type=int, default=1, help="ORT intra-op threads for the full graph")
    probe.add_argument("--deadline-shadow", action="store_true", help="Measure native fallback with a 5 ms decision budget")
    probe.add_argument("--prepare-history", action="store_true", help="Pack only the causal history before the scoring tick")
    probe.add_argument("--warm-deadline-worker", action="store_true", help="Warm ORT on the match inference worker before timing")
    probe.add_argument("--warm-decision-path", action="store_true", help="Warm candidate generation, real-history packing and bounded scoring during initial HALT; outputs are discarded")
    probe.add_argument("--action-order-seed", type=int, help="Reproducibly shuffle execution order within each layout, preserving candidate IDs")
    probe.add_argument("--private-controller", type=Path, help="Pinned SSL Game Controller executable for private loopback ports")
    probe.add_argument("--private-port-base", type=int, help="Start of a six-port block reserved for this worker")
    probe.add_argument("--stable-bot-id-hash", action="store_true", help="Development diagnostic for cross-JVM robot collection order")
    probe.add_argument("--seeded-pathfinder", action="store_true", help="Development diagnostic for random pathfinder initialization")
    probe.add_argument("--physics-trace-ticks", type=int, default=10, help="Number of post-trigger physics ticks with complete command capture")
    probe.add_argument("--ordered-pass-sampling", action="store_true", help="Development diagnostic for RNG consumption across pass candidates")
    probe.add_argument("--paused-release", action="store_true", help="Acknowledge the native CI release before advancing physics")
    probe.add_argument("--revised-starts", action="store_true", help="Test revised central/direct distances and alternate team color within each family")
    probe.add_argument("--native-shot-only", action="store_true", help="Run only native arms to diagnose shot yield on development layouts")
    probe.add_argument("--starts-version", type=int, choices=(1, 2, 3, 4, 5))
    probe.add_argument("--fresh-process-per-layout", action="store_true", help="Use a fresh JVM for all five arms of each layout")
    probe.add_argument("--lockstep-warmup", action="store_true", help="Bootstrap both native agents on the paused snapshot and wait at every warm-up tick")
    args = parser.parse_args()
    if args.command == "audit-probe":
        print(json.dumps(audit_probe(args.path), indent=2))
        return
    if args.command == "audit-support":
        print(json.dumps(audit_support(args.path, min_legal=args.min_legal), indent=2))
        return
    if args.command == "phase-zero-metrics":
        paths = (args.manifest, args.support, args.latency)
        result = phase_zero_metrics(*(json.loads(path.read_text()) for path in paths))
        result["source_sha256"] = {path.name: checksum(path) for path in paths}
        write_json(args.output, result)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["simulator_checks_pass"] else 1)
    if args.command == "probe":
        if args.layouts < 1:
            parser.error("A positive layout count is required")
        if args.support and not args.fixed_possession:
            parser.error("--support requires --fixed-possession")
        if args.synchronous_skills and not args.support:
            parser.error("--synchronous-skills requires --support")
        if args.fresh_process_per_action and (not args.support or args.layouts != 1):
            parser.error("--fresh-process-per-action requires --support --layouts 1")
        if args.first_release and not args.support:
            parser.error("--first-release requires --support")
        if args.hold_before_trigger and not args.support:
            parser.error("--hold-before-trigger requires --support")
        print(json.dumps(run_probe(args.output, args.layouts, args.java, args.fixed_possession,
                                   support=args.support, lombok=args.lombok,
                                   synchronous_skills=args.synchronous_skills,
                                   fresh_process_per_action=args.fresh_process_per_action,
                                   first_release=args.first_release,
                                   hold_before_trigger=args.hold_before_trigger,
                                   layout_ids=args.layout_ids, release_ticks=args.release_ticks,
                                   dynamic_pretrigger=args.dynamic_pretrigger, override_duration_ms=args.override_duration_ms,
                                   seed_native_math=args.seed_native_math, reset_skills=args.reset_skills,
                                   normalize_held_feedback=args.normalize_held_feedback, dummy_onnx=args.dummy_onnx,
                                   paused_release=args.paused_release, revised_starts=args.revised_starts,
                                   native_shot_only=args.native_shot_only, starts_version=args.starts_version,
                                   fresh_process_per_layout=args.fresh_process_per_layout,
                                   lockstep_warmup=args.lockstep_warmup, full_onnx=args.full_onnx,
                                   onnx_entities=args.onnx_entities, onnx_threads=args.onnx_threads,
                                   deadline_shadow=args.deadline_shadow, prepare_history=args.prepare_history,
                                   warm_deadline_worker=args.warm_deadline_worker,
                                   private_controller_binary=args.private_controller, private_port_base=args.private_port_base,
                                   stable_bot_id_hash=args.stable_bot_id_hash, seeded_pathfinder=args.seeded_pathfinder,
                                   physics_trace_ticks=args.physics_trace_ticks, ordered_pass_sampling=args.ordered_pass_sampling,
                                   warm_decision_path=args.warm_decision_path,
                                   action_order_seed=args.action_order_seed, live_policy_export=args.live_policy_export,
                                   tooling_policy=args.tooling_policy, fixed_policy_action=args.fixed_policy_action,
                                   min_legal=args.min_legal), indent=2))
        return
    validate_ranges(SPLITS)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": "support-campaign-v2", "splits": SPLITS, "families": FAMILIES,
                "scenario_amendment": {"replaced": "set_piece_indirect", "replacement": "set_piece_direct",
                    "reason": "INDIRECT removed from pinned game-controller API", "user_approved": True},
                "actions": ACTIONS, "encoder_seeds": [11, 29, 47], "history_frames": HISTORY,
                "period_ns": PERIOD_NS, "guard_ns": GUARD_NS, "phase": 0,
                "gate0": {"trigger_hash_match": .98, "eligible_relative_difference_max": .01,
                          "shot_family_share_max": .35, "dummy_p99_ms_exclusive": 2., "dummy_fallbacks": 0}}
    target = args.output / "manifest.json"
    if target.exists() and json.loads(target.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Existing campaign manifest differs")
    write_json(target, manifest)


if __name__ == "__main__":
    main()
