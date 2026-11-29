"""Audit completed live Sumatra batches without interfering with the simulator."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from math import dist
from pathlib import Path

import numpy as np

from .experiment import write_json


CONDITIONS = ("native", "native_repeat", "uniform", "raw", "random", "pretrained")
ENDPOINTS = ("shot", "same_possession_shot", "turnover", "opponent_shot", "team_control_last_500ms")


def shot_before_loss(row):
    """A goal-directed team kick after reception, before any observed stable opponent control."""
    if not row["completion"]:
        return False
    receiver_time = row["outcome_ns"]
    first_loss = min((event["timestamp_ns"] for event in row["stable_control_bouts"]
                      if event["actor"][0] != row["team"] and event["timestamp_ns"] >= receiver_time), default=float("inf"))
    return any(event["actor"][0] == row["team"] and receiver_time <= event["timestamp_ns"] < first_loss
               for event in row["shots"])


def read_completed(root):
    pairs = defaultdict(dict)
    schedule = json.loads((root / "evaluation_schedule.json").read_text())
    for path in sorted(root.glob("batch_*/outcomes.json")):
        batch = int(path.parent.name.removeprefix("batch_"))
        for row, planned in zip(json.loads(path.read_text()), schedule[batch], strict=True):
            keys = ("block", "session", "condition", "arm", "assignment_seed", "scenario_family")
            if any(row[key] != planned[key] for key in keys):
                raise ValueError(f"Rollout differs from scheduled start {planned['block']}")
            group = pairs[row["block"]]
            if row["condition"] in group:
                raise ValueError(f"Repeated policy for layout {row['block']}")
            row["same_possession_shot"] = shot_before_loss(row)
            group[row["condition"]] = row
    for block, group in pairs.items():
        if set(group) != set(CONDITIONS) or len({(r["session"], r["initial_hash"], r["scenario_family"], r["team"])
                                                 for r in group.values()}) != 1:
            raise ValueError(f"Incompatible arms for layout {block}")
    return list(pairs.values())


def paired_delta(pairs, left, right, endpoint, draws, sessions, session_sizes):
    # Average both native repeats for the sensitivity check, giving every layout the same weight.
    delta = np.array([float(group[left][endpoint]) - np.mean([group[arm][endpoint] for arm in right]) for group in pairs])
    per_session = np.bincount(sessions, weights=delta)
    bootstrap = per_session[draws].sum(1) / session_sizes[draws].sum(1)
    return {"delta_per_start": float(delta.mean()), "session_ci95": np.quantile(bootstrap, [.025, .975]).tolist(),
            "positive_sessions": int(np.count_nonzero(per_session > 0)),
            "negative_sessions": int(np.count_nonzero(per_session < 0))}


def conditional_eligible_delta(pairs, left, right, endpoint):
    """Compare endpoints strictly on layouts where both left and all right arms were eligible.

    Isolates post-decision policy skill from pre-decision simulator eligibility drift.
    """
    elig_left = np.array([bool(group[left].get("assigned")) for group in pairs], dtype=bool)
    elig_right = np.array([all(bool(group[arm].get("assigned")) for arm in right) for group in pairs], dtype=bool)
    both = elig_left & elig_right
    left_rate = float(elig_left.mean()) if len(pairs) else 0.0
    right_rate = float(np.mean([np.mean([bool(group[arm].get("assigned")) for arm in right]) for group in pairs])) if pairs else 0.0
    if not bool(both.any()):
        return {"paired_eligible_layouts": 0, "eligibility_delta": left_rate - right_rate,
                "conditional_delta": None}
    deltas = [
        float(group[left][endpoint]) - float(np.mean([group[arm][endpoint] for arm in right]))
        for group, keep in zip(pairs, both, strict=True) if keep
    ]
    return {
        "paired_eligible_layouts": int(both.sum()),
        "eligibility_delta": float(left_rate - right_rate),
        "conditional_delta": float(np.mean(deltas)),
    }


def common_candidates(left, right):
    a, b = left.get("assignment"), right.get("assignment")
    return bool(a and b and a["sender"] == b["sender"] and set(a["candidates"]) == set(b["candidates"]))


def decision_case(row, native):
    assigned = row["assignment"]
    record = {"layout": row["block"], "session": row["session"], "scenario": row["scenario_family"],
              "team": row["team"], "native_receiver_on_learned_tick": assigned["native_receiver"],
              "selected_receiver": assigned["assigned_receiver"], "latency_ms": assigned["policy_latency_ms"],
              "launched": row["launch"], "completed": row["completion"], "shot": row["shot"],
              "outcome": row["outcome"], "cancellations": row["filters"],
              "same_candidates_in_native_replay": common_candidates(row, native),
              "native_replay_shot": native["shot"], "native_replay_completion": native["completion"]}
    if record["same_candidates_in_native_replay"]:
        other = native["assignment"]
        record["trigger_time_difference_ms"] = abs(assigned["timestamp_ns"] - other["timestamp_ns"]) / 1e6
        record["ball_difference_m"] = dist(assigned["tracked_world"]["ball_xy_m"], other["tracked_world"]["ball_xy_m"])
    return record


def analyze(pairs):
    _, sessions, counts = np.unique([g["native"]["session"] for g in pairs], return_inverse=True, return_counts=True)
    draws = np.random.default_rng(2026112906).integers(len(counts), size=(5000, len(counts)))
    contrasts = [(f"{arm}_vs_native", arm, ("native",)) for arm in CONDITIONS if arm != "native"]
    contrasts.extend([("pretrained_vs_both_native", "pretrained", ("native", "native_repeat")),
                      ("pretrained_vs_random_encoder", "pretrained", ("random",))])
    effects = {name: {endpoint: {
        **paired_delta(pairs, arm, base, endpoint, draws, sessions, counts),
        **conditional_eligible_delta(pairs, arm, base, endpoint),
    } for endpoint in ENDPOINTS} for name, arm, base in contrasts}
    arms = {}
    cases = {}
    for arm in CONDITIONS:
        rows = [g[arm] for g in pairs]
        decisions = [row["assignment"] for row in rows if row["assigned"]]
        changed = [decision_case(g[arm], g["native"]) for g in pairs if g[arm].get("changed_receiver")]
        accepted = [a["policy_latency_ms"] for a in decisions if a["score_status"] in ("policy_native", "policy_override")]
        arms[arm] = {"eligible": len(decisions), "launches": sum(row["launch"] for row in rows),
                     "completions": sum(row["completion"] for row in rows), "changed": len(changed),
                     "changed_launched": sum(case["launched"] for case in changed),
                     "changed_completed": sum(case["completed"] for case in changed),
                     "same_candidates_on_changed_starts": sum(case["same_candidates_in_native_replay"] for case in changed),
                     "changed_outcomes": dict(Counter(case["outcome"] for case in changed)),
                     "response_status": dict(Counter(a["score_status"] for a in decisions)),
                     "accepted_latency_ms_p50_p95": np.quantile(accepted, [.5, .95]).tolist() if accepted else None,
                     "missed_ai_ticks": sum(row["missed_ai_ticks"] for row in rows),
                     **{endpoint: sum(row[endpoint] for row in rows) for endpoint in ENDPOINTS}}
        if changed:
            cases[arm] = changed
    families = {}
    for family in sorted({g["native"]["scenario_family"] for g in pairs}):
        group = [g for g in pairs if g["native"]["scenario_family"] == family]
        families[family] = {"starts_per_arm": len(group), **{arm: {
            "eligible": sum(g[arm]["assigned"] for g in group), "shots": sum(g[arm]["shot"] for g in group),
            "turnovers": sum(g[arm]["turnover"] for g in group),
        } for arm in CONDITIONS}}
    return {"layouts": len(pairs), "simulator_sessions": len(counts), "rollouts": len(pairs) * len(CONDITIONS),
            "arms": arms, "paired": effects, "by_family": families,
            "both_native_eligible": sum(g["native"]["assigned"] and g["native_repeat"]["assigned"] for g in pairs),
            "native_repeats_same_candidates": sum(common_candidates(g["native"], g["native_repeat"]) for g in pairs)}, cases


def format_effect(value):
    point = value["delta_per_start"] * 100
    low, high = (sample * 100 for sample in value["session_ci95"])
    return f"{point:+.2f} [{low:+.2f}, {high:+.2f}]"


def write_report(output, audit, run_status):
    lines = ["# Live Sumatra decision audit", "", run_status, "",
             f"This snapshot covers **{audit['layouts']:,} layouts** and **{audit['rollouts']:,} rollouts** "
             f"across {audit['simulator_sessions']} headless JVM sessions. Each arm uses the same scheduled starts. "
             "The paired intervals resample whole simulator sessions and describe this set of scenario families.", "",
             "| Comparison | Shots after completed pass | Shots in same possession | Turnovers | Opponent shots |",
             "|---|---:|---:|---:|---:|"]
    for name, left, right in (("Native repeat vs native", "native_repeat", "native"),
                              ("Uniform vs native", "uniform", "native"), ("Raw state vs native", "raw", "native"),
                              ("Random encoder vs native", "random", "native"),
                              ("Pretrained vs native", "pretrained", "native"),
                              ("Pretrained vs mean of both native runs", "pretrained", "both_native"),
                              ("Pretrained vs random encoder", "pretrained", "random_encoder")):
        values = audit["paired"][f"{left}_vs_{right}"]
        columns = ("shot", "same_possession_shot", "turnover", "opponent_shot")
        lines.append(f"| {name} | " + " | ".join(format_effect(values[key]) for key in columns) + " |")
    lines.extend(["", "Values are percentage-point changes per scheduled start with 95% session-bootstrap intervals. "
                  "Same-possession shots exclude chances created after stable opponent control following the reception.", "",
                  "| Arm | Eligible | Pass launches | Completed | Alternate chosen | Alternate launched | Shot after pass | Turnover |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for arm, values in audit["arms"].items():
        columns = ("eligible", "launches", "completions", "changed", "changed_launched", "shot", "turnover")
        lines.append(f"| {arm} | " + " | ".join(str(values[key]) for key in columns) + " |")
    trained = audit["arms"]["pretrained"]
    anchor = audit["paired"]["pretrained_vs_both_native"]["shot"]
    if anchor["session_ci95"][0] <= 0 <= anchor["session_ci95"][1]:
        conclusion = "The shot interval spans zero against the average of the two native controls."
    else:
        direction = "positive" if anchor["delta_per_start"] > 0 else "negative"
        conclusion = f"The shot interval is {direction} against the average of the two native controls in these starts."
    lines.extend(["", conclusion, "",
                  f"The pretrained policy committed {trained['changed']} alternate receivers and launched "
                  f"{trained['changed_launched']} of them, with {trained['changed_completed']} completions. "
                  f"In {trained['same_candidates_on_changed_starts']} changed "
                  "starts, the separate native replay had the same passer and candidate IDs. "
                  f"Both native repeats were eligible on {audit['both_native_eligible']} layouts, and "
                  f"{audit['native_repeats_same_candidates']} shared the passer and candidate IDs. Changes on a given "
                  "layout can therefore reflect different decision states. The disagreement log is descriptive.", ""])
    if trained["accepted_latency_ms_p50_p95"]:
        latency = trained["accepted_latency_ms_p50_p95"][1]
        misses = trained["response_status"].get("native_fallback_deadline", 0)
        lines.extend([f"Accepted pretrained decisions had **{latency:.2f} ms p95** end-to-end latency. "
                      f"The deadline triggered native fallback on {misses} of {trained['eligible']} eligible starts.", ""])
    lines.extend(["## Scenario coverage", "",
                  "| Scenario | Starts per arm | Native eligible | Pretrained eligible | Native shots | Pretrained shots |",
                  "|---|---:|---:|---:|---:|---:|"])
    for family, values in audit["by_family"].items():
        native, pretrained = values["native"], values["pretrained"]
        lines.append(f"| {family} | {values['starts_per_arm']} | {native['eligible']} | {pretrained['eligible']} "
                     f"| {native['shots']} | {pretrained['shots']} |")
    lines.extend(["", "The scenario table shows where the shot proxy has support. Evaluate broader attacking starts "
                  "with observable progress and possession outcomes before expecting the scorer to generalize.", "",
                  "For the next training run, use fresh randomized rollouts to learn a turnover or possession-retention "
                  "head alongside shot creation, then compare both in fresh starts. The current evaluation should remain "
                  "read-only for policy selection. Test the multi-decision hook with native decisions and randomized "
                  "legal alternatives before training a sequential policy.", "",
                  "[Raw audit](decision_audit.json) · [Receiver disagreements](receiver_disagreements.json) · [Run report](MORNING.md)", ""])
    temporary = output / "DECISION_AUDIT.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output / "DECISION_AUDIT.md")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    pairs = read_completed(args.run)
    if not pairs:
        parser.error("No complete batches available to audit")
    audit, cases = analyze(pairs)
    last_status = next(line for line in (args.run / "MORNING.md").read_text(encoding="utf-8").splitlines()
                       if line.startswith("**Status**"))
    status = f"{last_status}. Audited at {datetime.now(timezone.utc).isoformat(timespec='seconds')}."
    write_json(args.run / "decision_audit.json", audit)
    write_json(args.run / "receiver_disagreements.json", cases)
    write_report(args.run, audit, status)
    print(f"Audited {audit['layouts']} layouts")


if __name__ == "__main__":
    main()
