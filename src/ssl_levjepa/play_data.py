"""Convert continuous 2 Hz Sumatra records to causal TD transitions and metrics."""
from bisect import bisect_right
import json

import numpy as np

from .entity_data import PERIOD_NS, canonical_play_episode
from .experiment import checksum
from .pass_history_study import team_outcomes
from .support_outcomes import geometric_shot_quality


PLAY_PERIOD_NS = 10 * PERIOD_NS
GUARD_NS = 10_000_000
REWARD_WEIGHTS = {"progression": .4, "lane_gain": .1, "shot_xg": 1., "turnover": -.25, "opponent_shot": -.5}
CONSERVATIVE_REWARD_WEIGHTS = {**REWARD_WEIGHTS, "progression": .15, "goal": 5., "opponent_goal": -5.}
DENSE_TACTICAL_REWARD_WEIGHTS = {**CONSERVATIVE_REWARD_WEIGHTS, "goal": 0., "opponent_goal": 0.}
ATTACK_BALANCED_REWARD_WEIGHTS = {**DENSE_TACTICAL_REWARD_WEIGHTS, "shot_xg": 4.}


def verify_hold(episode, *, uniform):
    decisions = episode["decisions"]
    for index, decision in enumerate(decisions):
        legal, play = decision["legal_alternatives"], decision["play"]
        before, after = decision["hold_before"], decision["hold_after"]
        if not legal or decision.get("fallback"):
            if play != 0 or after:
                raise ValueError("Referee restriction or fallback retained a non-native hold")
        elif before:
            if (play != decision["previous_play"] or after != before - 1 or not index
                    or before != decisions[index - 1]["hold_after"] or play != decisions[index - 1]["play"]
                    or decision["propensity"] != 1):
                raise ValueError("A held action changed on a non-decision boundary")
        elif after not in (2, 3) or not 0 < decision["propensity"] <= 1:
            raise ValueError("Sticky exploration requires a new three- or four-tick action and valid propensity")
        elif uniform and decision["propensity"] != 1 / 6:
            raise ValueError("Round 1 must sample all six legal plays uniformly")


def source_episodes(directory):
    path = directory / "episodes.jsonl"
    runtime = json.loads((directory / "runtime.json").read_text(encoding="utf-8"))
    if runtime["status"] != "completed" or checksum(path) != runtime["source_sha256"]:
        raise ValueError(f"Unqualified source episodes at {directory}")
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def canonical_observation(rows, team, sign, field_size):
    roster = sorted((bot["team"], bot["id"]) for bot in rows[0]["robots"])
    frames = []
    for frame in rows:
        bots = sorted(frame["robots"], key=lambda bot: (bot["team"], bot["id"]))
        if [(bot["team"], bot["id"]) for bot in bots] != roster:
            raise ValueError("The tracked roster changed within the causal history")
        robot_state = [[*bot["pose_m_rad"], *bot["velocity_mps_radps"], int(bot["ball_contact"])] for bot in bots]
        frames.append((frame["timestamp_ns"], [*frame["ball"]["position_m"], *frame["ball"]["velocity_mps"]], robot_state))
    state, valid, _ = canonical_play_episode({"field_size_m": field_size, "roster": roster, "frames": frames}, sign, team,
                                              minimum_frames=16)
    return state, valid


def lane_clearance(frame, team):
    """Best straight ball-to-ally lane clearance, clipped to one meter."""
    ball = np.asarray(frame["ball"]["position_m"][:2])
    allies = np.asarray([bot["pose_m_rad"][:2] for bot in frame["robots"] if bot["team"] == team]) - ball
    opponents = np.asarray([bot["pose_m_rad"][:2] for bot in frame["robots"] if bot["team"] != team]) - ball
    length = (allies ** 2).sum(1)
    passes = length >= .25
    if not passes.any():
        return 0.
    vectors = allies[passes]
    projection = np.clip(opponents @ vectors.T / length[passes], 0., 1.)
    separation = opponents[:, None] - projection[..., None] * vectors[None]
    return float(np.clip(np.linalg.norm(separation, axis=-1).min(axis=0).max(), 0., 1.))


def running_intervals(ticks):
    """Map outcome timestamps to a continuous period of open play, or -1 during a stoppage."""
    intervals = {}
    period, was_running = -1, False
    for tick in ticks:
        running = tick.get("running", True)  # Engineering traces precede per-tick referee logging.
        if running and not was_running:
            period += 1
        intervals[tick["timestamp_ns"]] = period if running else -1
        was_running = running
    return intervals


def switch_counts(decisions, intervals):
    """Count adjacent legal ticks and play changes within uninterrupted open play."""
    pairs = [(left, right) for left, right in zip(decisions, decisions[1:])
             if left["legal_alternatives"] and right["legal_alternatives"]
             and intervals[left["timestamp_ns"]] == intervals[right["timestamp_ns"]]]
    return {
        "eligible_switch_pairs": len(pairs),
        "open_play_switches": sum(left["play"] != right["play"] for left, right in pairs),
        "non_native_switches": sum(left["play"] != right["play"] and right["play"] != 0 for left, right in pairs),
    }


def scoreboard_deltas(outcome_ticks, our_slot):
    previous = None
    for tick in outcome_ticks:
        score = tick.get("score_blue_yellow")
        if score is None:
            continue
        if previous is not None and previous != score:
            yield tick["timestamp_ns"], score[our_slot] - previous[our_slot], score[1 - our_slot] - previous[1 - our_slot]
        previous = score


def transitions(episode, *, reward_weights=None):
    if reward_weights is None:
        reward_weights = REWARD_WEIGHTS
    frames, decisions, team = (episode[name] for name in ("frames", "decisions", "team"))
    stamps = [frame["timestamp_ns"] for frame in frames]
    decision_times = [decision["timestamp_ns"] for decision in decisions]
    if (len(decisions) != 2 * episode["duration_s"] or not np.all(np.diff(decision_times) == PLAY_PERIOD_NS)
            or not np.all(np.diff(stamps) == PERIOD_NS)
            or stamps[15] + GUARD_NS != decision_times[0]
            or stamps[-1] + GUARD_NS != decision_times[-1] + PLAY_PERIOD_NS
            or len({decision["inverted"] for decision in decisions}) != 1):
        raise ValueError("Rollout cadence or attacking side changed")
    sign = -1 if decisions[0]["inverted"] else 1
    times = [*decision_times, decision_times[-1] + PLAY_PERIOD_NS]
    field = episode["field_size_m"]
    goal = np.asarray([sign * field[0] / 2, 0.])
    tick_by_stamp = {tick["timestamp_ns"]: tick for tick in episode["outcome_ticks_100hz"]}
    intervals = running_intervals(tick_by_stamp.values())
    label_ticks = [tick if intervals[stamp] >= 0 else {"timestamp_ns": stamp, "robots": []}
                   for stamp, tick in tick_by_stamp.items()]
    outcomes = team_outcomes(label_ticks, {"team": team, "observer": episode["offense_observations"]})
    bouts = outcomes["stable_control_bouts"]
    control_at = [bout["timestamp_ns"] for bout in bouts]
    shot_times, metrics = [], {"shots": 0, "opponent_shots": 0, "same_possession_xg": 0., "turnovers": 0}
    for shot in outcomes["shots"]:
        stamp, actor = shot["timestamp_ns"], shot["actor"][0]
        previous = bisect_right(control_at, stamp) - 1
        same = (previous >= 0 and bouts[previous]["actor"][0] == team
                and intervals[control_at[previous]] == intervals[stamp])
        xg = geometric_shot_quality(tick_by_stamp[stamp], goal, episode["goal_width_m"]) if actor == team else 0.
        shot_times.append((stamp, actor, xg))
        metrics["shots" if actor == team else "opponent_shots"] += 1
        if actor == team and same:
            metrics["same_possession_xg"] += xg
    turnover_times = [right["timestamp_ns"] for left, right in zip(bouts, bouts[1:])
                      if left["actor"][0] == team and right["actor"][0] != team
                      and intervals[left["timestamp_ns"]] == intervals[right["timestamp_ns"]]]
    metrics["turnovers"] = len(turnover_times)
    metrics["unclassified_kicks"] = len(outcomes["unclassified_kicks"])
    contact_ticks = sum(len(tick["robots"]) == 1 and tick["robots"][0]["team"] == team for tick in label_ticks)
    metrics["possession_share"] = contact_ticks / len(tick_by_stamp)
    has_referee_trace = all("running" in tick for tick in tick_by_stamp.values())
    metrics["referee_cadence_hz"] = 100 if has_referee_trace else 2
    metrics["open_play_share"] = (sum(period >= 0 for period in intervals.values()) / len(intervals)
                                  if has_referee_trace else sum(decision["legal_alternatives"] for decision in decisions) / len(decisions))
    scores = [tick["score_blue_yellow"] for tick in tick_by_stamp.values() if "score_blue_yellow" in tick]
    ours = 0 if team == "BLUE" else 1
    goal_events = list(scoreboard_deltas(tick_by_stamp.values(), ours))
    metrics["goals"] = scores[-1][ours] - scores[0][ours] if scores else 0
    metrics["opponent_goals"] = scores[-1][1 - ours] - scores[0][1 - ours] if scores else 0

    contexts, masks, anchors = [], [], []
    for index in range(len(times)):
        end = 16 + index * 10
        rows = frames[end - 16:end]
        state, valid = canonical_observation(rows, team, sign, field)
        contexts.append(state)
        masks.append(valid)
        anchors.append(rows[-1])
    balls = np.asarray([frame["ball"]["position_m"][:2] for frame in anchors])
    metrics["ball_path_m"] = float(np.linalg.norm(np.diff(balls, axis=0), axis=-1).sum())
    ally_xy = np.asarray([[bot["pose_m_rad"][:2] for bot in frame["robots"] if bot["team"] == team] for frame in anchors])
    metrics["team_path_m"] = float(np.linalg.norm(np.diff(ally_xy, axis=0), axis=-1).sum(axis=0).mean())
    metrics["team_width_m"] = float(np.ptp(ally_xy[..., 1], axis=1).mean())
    metrics["team_lateral_centroid_m"] = float(sign * ally_xy[..., 1].mean())
    metrics["eligible_decisions"] = sum(decision["legal_alternatives"] for decision in decisions)
    metrics["scheduled_decisions"] = len(decisions)
    metrics.update(switch_counts(decisions, intervals))
    metrics["non_native_switch_fraction"] = metrics["non_native_switches"] / max(1, metrics["eligible_switch_pairs"])

    rewards, reward_terms = [], []
    for index, (start, end) in enumerate(zip(times, times[1:])):
        period = intervals[start]
        continuous = period >= 0 and period == intervals[end - GUARD_NS]
        progress = np.clip(sign * (balls[index + 1, 0] - balls[index, 0]) / (field[0] / 2), -1, 1) if continuous else 0.
        lane = lane_clearance(anchors[index + 1], team) - lane_clearance(anchors[index], team) if continuous else 0.
        window_shots = [(actor, xg) for stamp, actor, xg in shot_times if start <= stamp < end]
        terms = {"progression": progress, "lane_gain": lane, "shot_xg": sum(xg for _, xg in window_shots),
                 "turnover": sum(start <= stamp < end for stamp in turnover_times),
                 "opponent_shot": sum(actor != team for actor, _ in window_shots),
                 "goal": sum(us for stamp, us, _ in goal_events if start <= stamp < end),
                 "opponent_goal": sum(them for stamp, _, them in goal_events if start <= stamp < end)}
        reward_terms.append([terms[key] for key in reward_weights])
        rewards.append(sum(weight * terms[key] for key, weight in reward_weights.items()))
    legal = np.ones((len(times), 6), dtype=bool)
    legal[:-1, 1:] = np.asarray([decision["legal_alternatives"] for decision in decisions])[:, None]
    legal[-1, 1:] = False
    action = np.asarray([decision["play"] for decision in decisions], dtype=np.int64)
    if not legal[:-1][np.arange(len(action)), action].all():
        raise ValueError("A collected action was illegal")
    done = np.arange(len(decisions)) == len(decisions) - 1
    return {"history": np.asarray(contexts), "valid": np.asarray(masks), "legal": legal, "action": action,
            "reward": np.asarray(rewards, dtype=np.float32), "done": done, "decision_ns": np.asarray(times),
            "reward_terms": np.asarray(reward_terms, dtype=np.float32),
            "previous_play": np.asarray([decision.get("previous_play", 0) for decision in decisions], dtype=np.int64),
            "hold_before": np.asarray([decision.get("hold_before", 0) for decision in decisions], dtype=np.int64),
            "propensity": np.asarray([decision["propensity"] for decision in decisions], dtype=np.float32)}, metrics
