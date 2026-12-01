"""Audit complete single-policy support runs, including all scheduled starts."""
from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .pass_history_study import team_outcomes
from .passing_experiment import kick_actor
from .support_campaign import ACTIONS, causal_window, state_hash
from .support_outcomes import OUTCOME_FIELDS, label_rollout


def pass_attempt_counts(row, native):
    """Keep observed completions distinct from attempts with full 2 s follow-up."""
    team = row["decision_context"]["team"]
    observations = defaultdict(list)
    for item in row["offense_observations"]:
        observations[item["team"], item["shooter"]].append(item)
    stop = row["outcome_ticks_100hz"][-1]["timestamp_ns"]
    attempts = completed = followed = followed_completed = 0
    for tick in row["outcome_ticks_100hz"]:
        actor = kick_actor(tick)
        if actor is None or actor[0] != team:
            continue
        stamp = tick["timestamp_ns"]
        action = next((a for a in reversed(observations[actor]) if stamp - 30_000_000 <= a["timestamp_ns"] < stamp), None)
        if not action or not (action.get("sender_has_action") and action.get("receiver_has_pass")):
            continue
        attempts += 1
        next_control = next((bout for bout in native["stable_control_bouts"]
                             if stamp < bout["timestamp_ns"] <= stamp + 2_000_000_000), None)
        success = next_control is not None and tuple(next_control["actor"]) == (team, action["intended_receiver"])
        completed += int(success)
        if stamp + 2_000_000_000 <= stop:
            followed += 1
            followed_completed += int(success)
    return {"pass_attempts": attempts, "pass_completions_observed": completed,
            "fully_followed_pass_attempts": followed, "fully_followed_pass_completions": followed_completed,
            "right_censored_pass_attempts": attempts - followed}


def fingerprint(row):
    history = causal_window(row["history"], row["intervention_state"]["timestamp_ns"])
    signatures = {"physics": state_hash(row["intervention_state"]),
                  "physics_contacts": sorted((b["team"], b["id"], b.get("ball_contact")) for b in row["intervention_state"]["robots"]),
                  "observation": state_hash(row["intervention_observation"]),
                  "history": [state_hash(frame) for frame in history],
                  "history_contacts": [sorted((b["team"], b["id"], b.get("ball_contact")) for b in frame["robots"]) for frame in history],
                  "context": row["decision_context"], "controlled_robot": row["controlled_robot"],
                  "officiating": row.get("autoref_mode", "unrecorded"),
                  "candidates": [event for event in row["support_events"] if event["event"] == "support_candidates"]}
    return {name: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
            for name, value in signatures.items()}


def audit_run(run, *, capture_runtime=None):
    protocol = json.loads((run / "protocol.json").read_text())
    runtime = capture_runtime if capture_runtime is not None else json.loads((run / "runtime.json").read_text())
    fixed, learned = protocol.get("fixed_policy_action"), protocol.get("live_policy")
    if runtime["status"] != "completed" or (fixed is None) == (learned is None) or protocol["replicates"] != 1:
        raise ValueError("A completed single fixed or learned policy capture is required")
    actions = protocol.get("scheduled_actions", [0])
    if len(actions) != 1 or actions[0] != (0 if learned else fixed):
        raise ValueError("Single-policy candidate identity changed")
    if protocol.get("execution_contract") != "support-execution-v1":
        raise ValueError("Live evaluation requires final execution timing and choice evidence")
    source = run / "states.jsonl"
    live = {}
    if learned:
        from .native_onnx import audit_full_shadow
        audit_full_shadow(run, capture_runtime=runtime)
        live = {row["layout_id"]: row for row in json.loads((run / "full_onnx_latency.json").read_text())["starts"]}
    records, seen = [], set()
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            layout = row["layout_id"]
            if layout in seen or row["replicate"] != actions[0] or row["status"] != "completed":
                raise ValueError("Duplicate, incomplete or wrongly identified policy trial")
            seen.add(layout)
            expected_controller = "learned_policy" if learned else "fixed_policy"
            if row.get("support_controller") != expected_controller:
                raise ValueError("Fixed/live policy identity differs from the run protocol")
            labels = label_rollout(row)
            native = team_outcomes(row["outcome_ticks_100hz"], {"observer": row["offense_observations"],
                                                             "team": row["decision_context"]["team"]})
            events = row["support_events"]
            assignments = [event for event in events if event["event"] == "support_assignment"]
            eligible = bool(assignments)
            executions = [event for event in events if event["event"] == "support_execution"]
            if len(assignments) != int(eligible) or len(executions) != int(eligible):
                raise ValueError("Eligible starts require one assignment and one final execution decision")
            latency, choice, reason = None, 0, "ineligible"
            if eligible:
                execution = executions[0]
                latency, choice, reason = float(execution["latency_ms"]), execution["choice"], execution["reason"]
                applied = any(event["event"] == "waypoint_applied" for event in events)
                if (not np.isfinite(latency) or latency < 0 or type(choice) is not int or not 0 <= choice < 5
                        or execution["timestamp_ns"] != row["intervention_state"]["timestamp_ns"]
                        or execution["controls_action"] is not True or reason not in {"native", "override", "deadline", "safety"}
                        or (reason != "deadline" and latency >= 5.) or (reason == "override" and choice == 0)
                        or (choice != 0 and reason != "override")
                        or (choice != 0 and (latency >= 5. or not applied)) or (choice == 0 and applied)
                        or (reason == "deadline" and (choice != 0 or latency < 5.))):
                    raise ValueError("Invalid actual policy execution or late applied waypoint")
                if fixed is not None:
                    candidates = next(event for event in events if event["event"] == "support_candidates")
                    requested = fixed if candidates["legal"][fixed] else 0
                    if assignments[0]["action"] != ACTIONS[requested] or choice not in {0, requested}:
                        raise ValueError("Fixed control did not execute its preregistered rule or native fallback")
            record = {"layout_id": layout, "family": row["source_family"], "eligible": eligible,
                      "autoref_mode": row.get("autoref_mode", "unrecorded"),
                      "input_fingerprints": fingerprint(row), "outcomes": labels,
                      "executed_choice": choice, "execution_reason": reason, "latency_ms": latency,
                      "attacking_control_final_500ms": native["team_control_last_500ms"],
                      "unclassified_team_kicks": sum(item["actor"][0] == row["decision_context"]["team"] for item in native["unclassified_kicks"]),
                      **pass_attempt_counts(row, native)}
            if learned:
                record["inference_status"] = live[layout].get("inference_status", live[layout]["status"])
                record["selected_choice"] = live[layout].get("selected_choice", 0)
                decisions = [event for event in events if event["event"] == "learned_support_decision"]
                record["candidate_predictions"] = decisions[0].get("predictions") if decisions else None
            records.append(record)
    if seen != set(protocol["layout_ids"]) or len(seen) != protocol["layouts"]:
        raise ValueError("Policy capture does not cover the complete registered schedule")
    totals = {key: sum(record[key] for record in records) for key in
              ("pass_attempts", "pass_completions_observed", "fully_followed_pass_attempts", "fully_followed_pass_completions", "right_censored_pass_attempts")}
    decision_times = [record["latency_ms"] for record in records if record["eligible"]]
    result = {"scheduled_starts": len(records), "eligible_starts": sum(record["eligible"] for record in records),
              "non_native_waypoint_starts": sum(record["executed_choice"] != 0 for record in records),
              "deadline_fallback_starts": sum(record["execution_reason"] == "deadline" for record in records),
              "execution_latency_ms_p50_p95_p99": np.quantile(decision_times, [.5, .95, .99]).tolist() if decision_times else None,
              "deadline_fallback_fraction_per_eligible_start": sum(record["execution_reason"] == "deadline" for record in records) / len(decision_times) if decision_times else None,
              "pass_counts": totals,
              "pass_completion_per_fully_followed_attempt": totals["fully_followed_pass_completions"] / totals["fully_followed_pass_attempts"] if totals["fully_followed_pass_attempts"] else None,
              "outcome_means_per_scheduled_start": {field: float(np.mean([record["outcomes"][field] for record in records])) for field in OUTCOME_FIELDS},
              "attacking_control_final_500ms_per_start": float(np.mean([record["attacking_control_final_500ms"] for record in records])),
              "unclassified_team_kicks": sum(record["unclassified_team_kicks"] for record in records),
              "autoref_mode_counts": {mode: sum(record["autoref_mode"] == mode for record in records)
                                      for mode in sorted({record["autoref_mode"] for record in records})},
              "goal_endpoint_scope": "Scoreboard acknowledgements within 2.5 s only. Physical-goal detection and acknowledgement require a separate controlled validation; OFF/unrecorded AutoRef must not be interpreted as measured scoring ability.",
              "fixed_policy_action": fixed, "live_policy": learned, "source_sha256": checksum(source),
              "protocol_sha256": checksum(run / "protocol.json"),
              "scope": "Complete scheduled-start audit. Conditional pass completion excludes right-censored attempts; no superiority claim.",
              "session_unit": "one fresh simulator JVM per layout" if protocol.get("fresh_process_per_layout") else "shared JVM: do not treat layouts as independent sessions"}
    with (run / "policy_rows.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, allow_nan=False) + "\n")
    result["policy_rows_sha256"] = checksum(run / "policy_rows.jsonl")
    write_json(run / "policy_audit.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_run(args.run), indent=2))
