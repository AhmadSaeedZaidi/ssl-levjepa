"""Derive post-action endpoints from native Sumatra telemetry."""
from collections import defaultdict
from argparse import ArgumentParser
import json
import math
from pathlib import Path

import numpy as np

from .pass_history_study import team_outcomes
from .passing_experiment import kick_actor
from .experiment import checksum, write_json

OUTCOME_FIELDS = ("executed", "pass_completed", "shot_2.5s", "same_pos_shot", "goal",
                  "turnover", "defender_disp_m", "lane_open_delta_m", "xg_proxy")


def possession_timing(native, team):
    """Post-rollout diagnostic; preserve the registered any-loss turnover endpoint.

    Distinguish losing possession before creating a shot from opponent recovery
    after a shot. These timestamps are labels, never pre-decision inputs.
    """
    bouts = native["stable_control_bouts"]
    control = next((b["timestamp_ns"] for b in bouts if b["actor"][0] == team), None)
    loss = next((b["timestamp_ns"] for b in bouts
                 if control is not None and b["timestamp_ns"] > control and b["actor"][0] != team), None)
    shot = next((s["timestamp_ns"] for s in native["shots"]
                 if control is not None and s["actor"][0] == team and s["timestamp_ns"] >= control), None)
    return {"first_attacking_control_ns": control, "first_opponent_recovery_ns": loss,
            "first_attacking_shot_ns": shot,
            "loss_before_shot_or_without_shot": loss is not None and (shot is None or loss < shot),
            "recovery_after_shot": loss is not None and shot is not None and loss > shot,
            "simultaneous_shot_and_recovery": loss is not None and loss == shot}


def player_positions(frame, team):
    return {bot["id"]: np.asarray(bot["pose_m_rad"][:2], dtype=np.float64)
            for bot in frame["robots"] if bot["team"] == team}


def lane_clearance(frame, opponents, goal):
    ball = np.asarray(frame["ball"]["position_m"][:2], dtype=np.float64)
    axis = goal - ball
    relative = np.stack(list(opponents.values())) - ball
    progress = np.clip(relative @ axis / max(axis @ axis, 1e-9), 0., 1.)
    return float(np.linalg.norm(relative - progress[:, None] * axis, axis=1).min())


def geometric_shot_quality(kick, goal, goal_width, keeper_id=0):
    """Bounded descriptive shot proxy. The coefficients are fixed and uncalibrated."""
    ball = np.asarray(kick["kick_ball_xy_m"], dtype=np.float64)
    to_goal = goal - ball
    if to_goal[0] * goal[0] <= 0:
        return 0.
    upper = to_goal + [0., goal_width / 2]
    lower = to_goal - [0., goal_width / 2]
    angle = math.atan2(abs(upper[0] * lower[1] - upper[1] * lower[0]), float(upper @ lower))
    keepers = [np.asarray(bot["xy_m"]) for bot in kick["kick_opponents"] if bot["id"] == keeper_id]
    if len(keepers) != 1:
        raise ValueError("Shot proxy requires one configured opponent keeper")
    distance_to_goal = np.linalg.norm(to_goal)
    keeper_offset = np.linalg.norm(keepers[0] - goal)
    return float((angle / math.pi) * math.exp(-distance_to_goal / 4) * min(1., .5 + keeper_offset / 2))


def label_rollout(row):
    """Return binary and geometric outcomes from a completed 2.5 s rollout."""
    if row["status"] != "completed":
        raise ValueError("Outcomes require a completed rollout")
    initial = row["intervention_state"]
    trigger = initial["timestamp_ns"]
    ticks = row["outcome_ticks_100hz"]
    if [tick["timestamp_ns"] for tick in ticks] != [trigger + i * 10_000_000 for i in range(1, 251)]:
        raise ValueError("Outcomes require all 250 native physics ticks")
    mid = row["future"][19]
    if mid["timestamp_ns"] != trigger + 1_000_000_000:
        raise ValueError("Geometric outcomes require the one-second state")
    context = row["decision_context"]
    team = context["team"]
    enemy = {"BLUE": "YELLOW", "YELLOW": "BLUE"}[team]
    sign = -1 if context["team_frame_inverted"] else 1
    field = row["field_geometry_m"]
    goal = np.asarray([sign * field["length"] / 2, 0.])
    start_positions, end_positions = (player_positions(frame, enemy) for frame in (initial, mid))
    if not start_positions or start_positions.keys() != end_positions.keys():
        raise ValueError("Defender displacement requires an unchanged opponent roster")
    native = team_outcomes(ticks, {"observer": row["offense_observations"], "team": team})
    team_shots = [shot for shot in native["shots"] if shot["actor"][0] == team]
    bouts = native["stable_control_bouts"]
    first_ally = next((b["timestamp_ns"] for b in bouts if b["actor"][0] == team), None)
    first_enemy = next((b["timestamp_ns"] for b in bouts if b["actor"][0] == enemy), float("inf"))
    same_possession = first_ally is not None and any(
        first_ally <= shot["timestamp_ns"] < first_enemy for shot in team_shots)
    observations = defaultdict(list)
    for entry in row["offense_observations"]:
        observations[entry["team"], entry["shooter"]].append(entry)
    completed_pass = False
    for tick in ticks:
        actor = kick_actor(tick)
        if not actor or actor[0] != team:
            continue
        kick_time = tick["timestamp_ns"]
        action = next((entry for entry in reversed(observations[actor])
                       if kick_time - 30_000_000 <= entry["timestamp_ns"] < kick_time), None)
        if not action or not (action["sender_has_action"] and action.get("receiver_has_pass")):
            continue
        next_touch = next((b for b in bouts if kick_time < b["timestamp_ns"] <= kick_time + 2_000_000_000), None)
        if next_touch and tuple(next_touch["actor"]) == (team, action["intended_receiver"]):
            completed_pass = True
            break
    by_stamp = {tick["timestamp_ns"]: tick for tick in ticks}
    score_index = 0 if team == "BLUE" else 1
    start_score = row["score_blue_yellow_at_t0"][score_index]
    executed = any(event["event"] == ("support_assignment" if row["replicate"] == 0 else "waypoint_applied")
                   for event in row["support_events"])
    return {
        "executed": executed, "pass_completed": completed_pass, "shot_2.5s": bool(team_shots),
        "same_pos_shot": same_possession,
        "goal": any(tick["score_blue_yellow"][score_index] > start_score for tick in ticks),
        "turnover": native["turnover"],
        "defender_disp_m": float(np.mean([np.linalg.norm(end_positions[key] - point)
                                         for key, point in start_positions.items()])),
        "lane_open_delta_m": lane_clearance(mid, end_positions, goal) - lane_clearance(initial, start_positions, goal),
        "xg_proxy": max((geometric_shot_quality(by_stamp[shot["timestamp_ns"]], goal, field["goal_width"])
                         for shot in team_shots), default=0.),
    }


def label_file(source, output):
    """Keep exactly one typed label row for each recorded rollout."""
    output.mkdir(parents=True, exist_ok=False)
    keys = set()
    totals = np.zeros(len(OUTCOME_FIELDS), dtype=np.float64)
    with source.open(encoding="utf-8") as stream, (output / "outcomes.jsonl").open("x", encoding="utf-8") as sink:
        for line in stream:
            row = json.loads(line)
            key = (row["layout_id"], row["replicate"])
            if key in keys:
                raise ValueError(f"Repeated layout/action row {key}")
            labels = label_rollout(row)
            values = np.asarray([labels[field] for field in OUTCOME_FIELDS])
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite outcome for {key}")
            keys.add(key)
            totals += values
            sink.write(json.dumps({"layout_id": key[0], "replicate": key[1],
                                   "source_family": row["source_family"], **labels}, allow_nan=False) + "\n")
    if not keys:
        raise ValueError("No rollouts")
    result = {"rollouts": len(keys), "fields": OUTCOME_FIELDS, "source_sha256": checksum(source),
              "outcomes_sha256": checksum(output / "outcomes.jsonl"),
              "means": dict(zip(OUTCOME_FIELDS, (totals / len(keys)).tolist())),
              "shot_quality": "Uncalibrated product of goal angle, distance decay and keeper offset",
              "same_possession": "Attacking-team shot after observed stable attacking control and before first opponent control",
              "goal": "Attacking-team scoreboard increment acknowledged within the rollout window",
              "pass_completed": "First stable contact after a native acknowledged pass kick belongs to the intended receiver within 2 s"}
    write_json(output / "manifest.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(label_file(args.source, args.output))
