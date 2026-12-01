"""Combine complete, compatible scenario cohorts without choosing successful shards."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .support_campaign import ACTIONS, FAMILIES, SPLITS, phase_zero_metrics, worst_case_shot_share


PARITY = ("intervention_state_hash_match", "intervention_observation_hash_match", "decision_context_match",
          "history_state_hash_match", "controlled_robot_match", "candidate_set_match")
PROTOCOL = ("sumatra_pin", "start_generator", "action_order_policy", "action_order_seed", "seed_native_math",
            "synchronous_skills", "lockstep_warmup", "pretrigger_actuator_policy", "paused_release",
            "reset_skill_module", "normalize_held_command_feedback", "decision_schedule",
            "release_physics_ticks_before_t0", "warm_decision_path_during_halt", "warm_deadline_worker",
            "prepare_history_before_trigger", "physics_trace_ticks",
            "stable_bot_id_hash", "seeded_pathfinder", "ordered_pass_sampling", "full_onnx", "dummy_onnx")


def combine(audits):
    if not audits or any(row["layouts"] != row["completed_layouts"] or row["trials"] != 5 * row["layouts"]
                         or row["unsupported_trials"] for row in audits):
        raise ValueError("Every scheduled cohort must be complete")
    total = sum(row["layouts"] for row in audits)
    eligible = np.asarray([row["eligible_by_action"] for row in audits], dtype=np.int64).sum(0)
    families = {family: Counter() for family in FAMILIES}
    for audit in audits:
        for family, values in audit["native_shot_balance"]["by_family"].items():
            families[family].update(values)
    if sum(row["starts"] for row in families.values()) != total:
        raise ValueError("Family counts do not cover the complete schedule")
    shots = sum(row["team_shots"] for row in families.values())
    share = max(row["team_shots"] for row in families.values()) / shots if shots else None
    gap = int(np.ptp(eligible)) / int(eligible.max()) if eligible.max() else None
    return {"layouts": total, "completed_layouts": total, "trials": total * len(ACTIONS),
            "unsupported_trials": 0, "unsupported_families": [],
            **{key: sum(row[key] * row["layouts"] for row in audits) / total for key in PARITY},
            "eligible_by_action": eligible.tolist(), "eligibility_relative_gap": gap,
            "halted_ball_displacement_max_m": max(row["halted_ball_displacement_max_m"] for row in audits),
            "gate_support_cohort_pass": all(row["gate_support_cohort_pass"] for row in audits)
                and gap is not None and gap < .01,
            "native_shot_balance": {"by_family": {name: dict(row) for name, row in families.items()},
                "team_shots": shots, "max_family_share": share,
                "max_family_share_if_unclassified_are_shots": worst_case_shot_share(families),
                "gate_shot_share_pass": share is not None and share <= .35,
                "scope": "All registered native starts across complete cohorts; no successful-shard selection."}}


def qualify(runs, manifest, latency, output, expected_layouts):
    if len({path.resolve() for path in runs}) != len(runs):
        raise ValueError("Duplicate cohort paths")
    seen, audits, provenance = set(), [], []
    signature = None
    for run in runs:
        protocol = json.loads((run / "protocol.json").read_text())
        runtime = json.loads((run / "runtime.json").read_text())
        audit = json.loads((run / "support_interface.json").read_text())
        build = json.loads((run / "build.json").read_text())
        evidence = ({key: protocol.get(key) for key in PROTOCOL}, build["compiler_sources"])
        if signature is not None and evidence != signature:
            raise ValueError("Cohort simulator implementations or protocols differ")
        signature = evidence
        ids = protocol["layout_ids"]
        if any(layout < 0 or layout >= min(bounds[0] for bounds in SPLITS.values()) for layout in ids):
            raise ValueError("Scenario qualification may use development layouts only")
        if (runtime["status"] != "completed" or audit["layouts"] != len(ids) or len(set(ids)) != len(ids)
                or seen.intersection(ids) or checksum(run / "states.jsonl") != audit["source_sha256"]):
            raise ValueError("Incomplete, duplicate or changed cohort evidence")
        seen.update(ids)
        audits.append(audit)
        provenance.append({"path": str(run.resolve()), "states_sha256": audit["source_sha256"],
                           "audit_sha256": checksum(run / "support_interface.json"), "layouts": ids,
                           "runtime_sha256": checksum(run / "runtime.json"),
                           "timeout_recovery": runtime.get("timeout_recovery")})
    if len(seen) != expected_layouts:
        raise ValueError("Complete preregistered cohort size is required")
    combined = combine(audits)
    gate = phase_zero_metrics(json.loads(manifest.read_text()), combined, json.loads(latency.read_text()))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "support_interface.json", combined)
    write_json(output / "cohorts.json", {"sources": provenance, "protocol": signature[0],
               "compiler_sources": signature[1], "expected_layouts": expected_layouts,
               "manifest_sha256": checksum(manifest), "dummy_latency_sha256": checksum(latency)})
    gate["cohort_provenance_sha256"] = checksum(output / "cohorts.json")
    write_json(output / "phase_zero_metrics.json", gate)
    return gate


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-layouts", type=int, required=True)
    args = parser.parse_args()
    report = qualify(args.runs, args.manifest, args.latency, args.output, args.expected_layouts)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["simulator_checks_pass"] else 1)
