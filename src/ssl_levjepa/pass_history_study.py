"""Compare pass execution with and without carrying the chosen pass into planner history."""
from collections import Counter, defaultdict
from itertools import groupby
import json
from math import dist
import random

import numpy as np

from .coordination_sim import episodes_from_trace
from .experiment import checksum, write_json
from .layout import resolve_path
from .passing_experiment import MS, SUCCESS, bot_contact, kick_actor, passing_outcome, simulate_schedule
from .tactical_study import TICKS, snapshot_hash


CONDITIONS = {
    "native": ("NATIVE", False),
    "current_preferred": ("PREFERRED", False),
    "current_alternate": ("ALTERNATE", False),
    "history_preferred": ("PREFERRED", True),
    "history_alternate": ("ALTERNATE", True),
}
SHOT_MOVES = {"GOAL_KICK", "LOW_CHANCE_GOAL_KICK", "FINISHER", "REDIRECT_GOAL_KICK"}
ENDPOINTS = ("assigned", "attributed", "completed", "team_shot", "team_control_last_500ms",
             "turnover", "opponent_shot")
CONTRASTS = {
    "alternate_history_effect": {"history_alternate": 1, "current_alternate": -1},
    "preferred_history_effect": {"history_preferred": 1, "current_preferred": -1},
    "history_receiver_interaction": {"history_alternate": 1, "current_alternate": -1,
                                     "history_preferred": -1, "current_preferred": 1},
    "history_alternate_vs_native": {"history_alternate": 1, "native": -1},
}


def schedule(first, blocks, seed, sessions):
    rng = random.Random(seed)
    plan = []
    for block in range(first, first + blocks):
        session = (block - first) // (blocks // sessions)
        layout = [{"condition": name, "arm": mode, "carry_pass_history": history, "block": block,
                   "session": session, "encoder_seed": 42, "defenders": 3, "exact_pair": True,
                   "tactical_telemetry": True, "assignment_seed": rng.getrandbits(63)}
                  for name, (mode, history) in CONDITIONS.items()]
        rng.shuffle(layout)
        plan.extend(layout)
    return plan


def run(output, first, blocks, seed, sessions, lombok=None):
    output = resolve_path(output)
    if first < 0 or not 1 <= sessions <= blocks or blocks % sessions:
        raise ValueError("Use a nonnegative first block and an equal positive number of layouts per JVM")
    output.mkdir(parents=True, exist_ok=False)
    plan = schedule(first, blocks, seed, sessions)
    write_json(output / "protocol.json", {
        "version": 1, "seed": seed, "first_block": first, "blocks": blocks, "sessions": sessions,
        "conditions": CONDITIONS, "physics_ticks_per_start": TICKS, "tick_period_ms": 10,
        "assignment": "Random order of the five arms within each layout. Identical trigger before intervention.",
        "primary": "Difference in assigned launches per scheduled start, history alternate minus current alternate.",
        "team_outcomes": "Use the common full-start window including unassigned starts. A shot joins a simulator kick "
                        "to the same actor's latest acknowledged native goal move within 30 ms. "
                        "Control requires three consecutive ticks of exclusive barrier contact by the same robot. "
                        "Turnover means the opponent takes stable control after observed attacking-team control. "
                        "Late control flags any such attacking-team control in the final 500 ms.",
        "analysis": "Block bootstrap by layout with 95% percentile intervals. Conditional on assignment results are "
                    "descriptive. Track JVM-level variation. History effect on execution cannot alone establish tactical value.",
    })
    write_json(output / "schedule.json", plan)
    for session, trials in groupby(plan, key=lambda row: row["session"]):
        folder = output / f"session_{session:02d}"
        folder.mkdir()
        simulate_schedule(folder, list(trials), lombok, TICKS)
    return audit(output)


def team_outcomes(rows, trace):
    observations = defaultdict(list)
    for action in trace["observer"]:
        observations[action["team"], action["shooter"]].append(action)
    team = trace["team"]
    shots = []
    unknown_kicks = []
    bouts = []
    team_kicks = []
    previous = None
    streak = 0
    late_control = False
    for row in rows:
        stamp = row["timestamp_ns"]
        actor = kick_actor(row)
        if actor:
            if actor[0] == team:
                team_kicks.append(stamp)
            latest = next((a for a in reversed(observations[actor]) if a["timestamp_ns"] < stamp), None)
            if latest is None or stamp - latest["timestamp_ns"] > 30 * MS or not latest.get("sender_has_action"):
                unknown_kicks.append({"timestamp_ns": stamp, "actor": actor})
            elif latest["move"] in SHOT_MOVES:
                shots.append({"timestamp_ns": stamp, "actor": actor, "move": latest["move"]})
        contacts = bot_contact(row)
        controller = contacts[0] if len(contacts) == 1 else None
        streak = streak + 1 if controller is not None and controller == previous else int(controller is not None)
        previous = controller
        if streak == 3:
            bouts.append({"timestamp_ns": stamp, "actor": controller})
        if streak >= 3 and controller[0] == team and stamp > rows[-1]["timestamp_ns"] - 500 * MS:
            late_control = True
    first_control = next((b["timestamp_ns"] for b in bouts if b["actor"][0] == team), None)
    return {
        "team_shot": any(shot["actor"][0] == team for shot in shots),
        "opponent_shot": any(shot["actor"][0] != team for shot in shots),
        "team_shot_after_first_team_kick": bool(team_kicks) and any(
            shot["actor"][0] == team and shot["timestamp_ns"] > team_kicks[0] for shot in shots),
        "team_control_last_500ms": late_control,
        "turnover": first_control is not None and any(b["actor"][0] != team and b["timestamp_ns"] > first_control for b in bouts),
        "shots": shots, "unclassified_kicks": unknown_kicks, "stable_control_bouts": bouts,
    }


def rollout(frames, trace, scheduled):
    assert len(frames) == TICKS and all(b["timestamp_ns"] - a["timestamp_ns"] == 10 * MS
                                      for a, b in zip(frames, frames[1:]))
    assert (trace["episode_id"], trace["mode"], trace["assignment_seed"], trace["carry_pass_history"]) == (
        scheduled["block"], scheduled["arm"], scheduled["assignment_seed"], scheduled["carry_pass_history"])
    result = passing_outcome(frames, trace)
    result.update(team_outcomes(frames, trace), condition=scheduled["condition"], session=scheduled["session"],
                  initial_hash=snapshot_hash(trace["initial_kinematics"]))
    a = result.get("assignment")
    attributed = result.get("last_pass", {})
    result.update(assigned=a is not None, completed=result["outcome"] in SUCCESS, attributed=False)
    result["team_shot_at_or_after_completed_pass"] = result["completed"] and any(
        shot["actor"][0] == trace["team"] and shot["timestamp_ns"] >= result["outcome_ns"]
        for shot in result["shots"])
    if a is None:
        return result
    result["team_shot_after_assignment"] = any(
        shot["actor"][0] == trace["team"] and shot["timestamp_ns"] > a["timestamp_ns"] for shot in result["shots"])
    result["attributed"] = attributed.get("intended_receiver") == a["assigned_receiver"] and attributed.get("sender_has_pass", False)
    result["filters"] = [event for event in trace["trial"] if event["event"] in ("cancelled", "missing_history_rating")]
    watched = [o for o in trace["observer"] if (o["team"], o["shooter"]) == (a["team"], a["sender"])
               and a["timestamp_ns"] <= o["timestamp_ns"] < result.get("sender_kick_ns", a["timestamp_ns"] + 2_000 * MS)]
    result["assignment_history_match"] = watched[0]["history_has_pass"]
    result["both_roles_and_history_frames"] = sum(o.get("history_has_pass", False) and o.get("sender_has_pass", False)
        and o.get("receiver_has_pass", False) and o.get("intended_receiver") == a["assigned_receiver"] for o in watched)
    physics = next(row for row in frames if row["timestamp_ns"] == a["timestamp_ns"])
    tracked = a["tracked_world"]
    physical_bots = {(b["team"], b["id"]): b for b in physics["robots"]}
    result["tracked_world_discrepancy"] = {
        "ball_position_m": dist(tracked["ball_xy_m"], physics["ball"]["position_m"][:2]),
        "ball_speed_vector_mps": dist(tracked["ball_vxy_mps"], physics["ball"]["velocity_mps"][:2]),
        "robot_position_m": [dist(b["xy_m"], physical_bots[b["team"], b["id"]]["pose_m_rad"][:2])
                             for b in tracked["robots"] if (b["team"], b["id"]) in physical_bots],
        "robot_speed_vector_mps": [dist(b["vxy_mps"], physical_bots[b["team"], b["id"]]["velocity_mps_radps"][:2])
                                    for b in tracked["robots"] if (b["team"], b["id"]) in physical_bots],
        "untracked_robot_count": len(set(physical_bots) - {(b["team"], b["id"]) for b in tracked["robots"]}),
    }
    return result


def by_arm(entries):
    assigned = [e for e in entries if e["assigned"]]
    counts = {metric: sum(e[metric] for e in entries) for metric in ENDPOINTS}
    return {"scheduled": len(entries), **counts,
            "sender_kicks_after_assignment": sum("sender_kick_ns" in e for e in assigned),
            "attributed_per_assignment": counts["attributed"] / len(assigned) if assigned else None,
            "completion_per_attributed": counts["completed"] / counts["attributed"] if counts["attributed"] else None,
            "assigned_actions_in_both_roles": sum(e["roles_agree"] for e in assigned),
            "assignment_history_match": sum(e["assignment_history_match"] for e in assigned),
            "eligible_start_team_outcomes": {metric: sum(e[metric] for e in assigned) for metric in ENDPOINTS[3:]},
            "eligible_start_shot_after_assignment": sum(e["team_shot_after_assignment"] for e in assigned),
            "assigned_outcomes": dict(Counter(e["outcome"] for e in assigned)),
            "filter_or_cancel": dict(Counter(f.get("filter", f.get("reason", f["event"]))
                                            for e in assigned for f in e["filters"])),
            "shot_events": sum(len(e["shots"]) for e in entries),
            "exploratory_team_shot_after_first_team_kick": sum(e["team_shot_after_first_team_kick"] for e in entries),
            "exploratory_team_shot_at_or_after_completed_pass": sum(e["team_shot_at_or_after_completed_pass"] for e in entries),
            "unclassified_kicks": sum(len(e["unclassified_kicks"]) for e in entries),
            "missed_ai_ticks": sum(e["missed_ai_ticks"] for e in entries)}


def paired(groups):
    draws = np.random.default_rng(2026112021).integers(len(groups), size=(5000, len(groups)))
    results = {}
    for name, weights in CONTRASTS.items():
        effects = {}
        for metric in ENDPOINTS:
            delta = np.array([sum(w * int(layout[tag][metric]) for tag, w in weights.items()) for layout in groups])
            effects[metric] = {"difference_per_start": float(delta.mean()),
                               "ci95": np.quantile(delta[draws].mean(1), [.025, .975]).tolist()}
        results[name] = effects
    return results


def audit(output):
    output = resolve_path(output)
    schedule_rows = json.loads((output / "schedule.json").read_text())
    entries = []
    for session, trials in groupby(schedule_rows, key=lambda row: row["session"]):
        folder = output / f"session_{session:02d}"
        archive = folder / "rollouts.jsonl.gz"
        assert checksum(archive) == json.loads((folder / "run_summary.json").read_text())["sha256"]
        entries.extend(rollout(frames, trace, item)
                       for (frames, trace), item in zip(episodes_from_trace(archive), trials, strict=True))
    groups = defaultdict(dict)
    for e in entries:
        assert e["condition"] not in groups[e["block"]]
        groups[e["block"]][e["condition"]] = e
    for layout in groups.values():
        assert set(layout) == CONDITIONS.keys()
        assert len({e["initial_hash"] for e in layout.values()}) == 1
    discrepancies = defaultdict(list)
    for e in entries:
        for metric, values in e.get("tracked_world_discrepancy", {}).items():
            discrepancies[metric].extend(values if isinstance(values, list) else [values])
    summary = {
        "blocks": len(groups), "rollouts": len(entries),
        "arms": {arm: by_arm([e for e in entries if e["condition"] == arm]) for arm in CONDITIONS},
        "effects": paired(list(groups.values())),
        "effects_by_session": {str(session): paired([g for g in groups.values() if g["native"]["session"] == session])
                               for session in sorted({e["session"] for e in entries})},
        "tracked_world_discrepancy": {key: {"n": len(values), "median_p95_max": np.quantile(values, [.5, .95, 1]).tolist()}
                                      for key, values in discrepancies.items() if values},
    }
    write_json(output / "outcomes.json", entries)
    write_json(output / "metrics.json", summary)
    return summary
