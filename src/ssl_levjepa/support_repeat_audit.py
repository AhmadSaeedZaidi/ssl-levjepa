"""Compare independent simulator repeats without mixing parity and post-action agreement."""
from argparse import ArgumentParser
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .support_campaign import ACTIONS, state_hash
from .support_corpus import pack_layout, physics_signature
from .support_outcomes import OUTCOME_FIELDS, label_rollout


def groups(stream):
    seen = set()
    for layout, rows in groupby(map(json.loads, stream), key=lambda row: row["layout_id"]):
        if layout in seen:
            raise ValueError(f"Repeated layout {layout}")
        seen.add(layout)
        yield layout, sorted(rows, key=lambda row: row["replicate"])


def physical_distances(left, right):
    left_positions = {(bot["team"], bot["id"]): bot["pose_m_rad"][:2] for bot in left["robots"]}
    right_positions = {(bot["team"], bot["id"]): bot["pose_m_rad"][:2] for bot in right["robots"]}
    if left["timestamp_ns"] != right["timestamp_ns"] or left_positions.keys() != right_positions.keys():
        raise ValueError("Repeat comparison requires the same time and robot roster")
    bots = sorted(left_positions)
    delta = np.subtract([left_positions[bot] for bot in bots], [right_positions[bot] for bot in bots])
    robots = np.linalg.norm(delta, axis=1)
    ball = np.linalg.norm(np.subtract(left["ball"]["position_m"], right["ball"]["position_m"]))
    return float(ball), float(robots.max())


def candidate_events(row):
    return [event for event in row["support_events"] if event["event"] == "support_candidates"]


def initial_command_divergence(reference, repeat):
    """Locate the earliest recorded command and physical differences on the 10 ms grid."""
    a, b = reference.get("initial_physics_100hz"), repeat.get("initial_physics_100hz")
    if a is None and b is None:
        return None
    if a is None or b is None or len(a) != len(b) or not 1 <= len(a) <= 251:
        raise ValueError("Mixed or incomplete initial physics capture")
    trigger = reference["intervention_state"]["timestamp_ns"]
    states, commands = None, None
    for index, (left, right) in enumerate(zip(a, b, strict=True)):
        expected = trigger + index * 10_000_000
        if left["timestamp_ns"] != expected or right["timestamp_ns"] != expected:
            raise ValueError("Initial physics trace missed its exact time grid")
        if states is None and state_hash(left) != state_hash(right):
            states = index * 10
        x = {(bot["team"], bot["id"]): bot["action_applied_last_10ms"] for bot in left["robots"]}
        y = {(bot["team"], bot["id"]): bot["action_applied_last_10ms"] for bot in right["robots"]}
        if x.keys() != y.keys():
            raise ValueError("Command trace changed robot roster")
        differences = [{"team": team, "robot": identity, "left": x[team, identity], "right": y[team, identity]}
                       for team, identity in sorted(x) if x[team, identity] != y[team, identity]]
        if commands is None and differences:
            commands = {"time_ms": index * 10, "robots": differences}
    return {"first_physical_difference_ms": states, "first_command_difference": commands,
            "command_comparison": "Exact recorded values. Physics hashes use the campaign's 1e-4 quantization."}


def action_effect_repeatability(layouts):
    """Compare each action's observed native-relative effect between independent repeats."""
    if len(layouts) == 0:
        return None
    values = np.asarray(layouts, dtype=np.float64)
    # [layout, independent repeat, action, named outcome].
    effects = values - values[:, :, :1]
    changed = np.abs(effects[:, 0] - effects[:, 1]) > 1e-6
    opposite = effects[:, 0] * effects[:, 1] < 0
    return {"matched_eligible_layouts": len(values), "action_effects": {
        action: {field: {"left_mean_effect": float(effects[:, 0, arm, col].mean()),
                         "right_mean_effect": float(effects[:, 1, arm, col].mean()),
                         "changed_effect_layouts": int(changed[:, arm, col].sum()),
                         "opposite_sign_layouts": int(opposite[:, arm, col].sum())}
                 for col, field in enumerate(OUTCOME_FIELDS)}
        for arm, action in enumerate(ACTIONS)}}


def compare(left, right):
    comparisons, counts, endpoints = [], Counter(), Counter()
    all_distance = []
    outcome_layouts = []
    with left.open(encoding="utf-8") as a, right.open(encoding="utf-8") as b:
        for (layout_a, first), (layout_b, second) in zip(groups(a), groups(b), strict=True):
            if layout_a != layout_b or first[0]["source_family"] != second[0]["source_family"]:
                raise ValueError("Repeat schedules differ in layout or family")
            left_quality, _ = pack_layout(first)
            right_quality, _ = pack_layout(second)
            counts["layouts"] += 1
            counts["within_left_eligible_matched"] += left_quality["included"]
            counts["within_right_eligible_matched"] += right_quality["included"]
            layout_outcomes = []
            for arm, (reference, repeat) in enumerate(zip(first, second, strict=True)):
                fields = {"physics": state_hash(reference["intervention_state"]) == state_hash(repeat["intervention_state"]),
                          "observed": state_hash(reference["intervention_observation"]) == state_hash(repeat["intervention_observation"]),
                          "context": reference["decision_context"] == repeat["decision_context"],
                          "robot": reference["controlled_robot"] == repeat["controlled_robot"],
                          "candidates": candidate_events(reference) == candidate_events(repeat),
                          "history": tuple(map(physics_signature, reference["history"])) == tuple(map(physics_signature, repeat["history"])),
                          "eligible": left_quality["eligible_by_action"][arm] == right_quality["eligible_by_action"][arm]}
                counts["trials"] += 1
                counts.update(name for name, matches in fields.items() if matches)
                row = {"layout": layout_a, "family": reference["source_family"], "action": ACTIONS[arm],
                       "matching_at_trigger": fields}
                if not all(fields.values()) or not left_quality["included"] or not right_quality["included"]:
                    comparisons.append(row)
                    continue
                counts["comparable_eligible_trials"] += 1
                initial = initial_command_divergence(reference, repeat)
                if initial is not None:
                    row["initial_divergence"] = initial
                if all("native_math_state_at_end" in trial for trial in (reference, repeat)):
                    row["native_rng"] = {"same_start": reference["native_math_initial_state"] == repeat["native_math_initial_state"],
                                         "same_at_trigger": reference["native_math_state_at_t0"] == repeat["native_math_state_at_t0"],
                                         "same_end": reference["native_math_state_at_end"] == repeat["native_math_state_at_end"],
                                         "advanced_after_trigger": [trial["native_math_state_at_end"] != trial["native_math_state_at_t0"]
                                                                    for trial in (reference, repeat)]}
                frames = list(zip(reference["future"], repeat["future"], strict=True))
                distances = np.asarray([physical_distances(x, y) for x, y in frames])
                all_distance.append(distances)
                original_labels, repeat_labels = label_rollout(reference), label_rollout(repeat)
                layout_outcomes.append([[float(labels[key]) for key in OUTCOME_FIELDS]
                                        for labels in (original_labels, repeat_labels)])
                changes = {key: float(repeat_labels[key]) - float(original_labels[key]) for key in OUTCOME_FIELDS}
                endpoints.update(key for key, delta in changes.items() if delta != 0.)
                equal = [state_hash(x) == state_hash(y) for x, y in frames]
                trigger = reference["intervention_state"]["timestamp_ns"]
                first_divergent = next((x["timestamp_ns"] for (x, _), same in zip(frames, equal, strict=True) if not same), None)
                row.update(exact_future_hashes=sum(equal),
                           first_divergent_ms=None if first_divergent is None else (first_divergent - trigger) / 1e6,
                           first_distance_m=distances[0].tolist(), max_distance_m=distances.max(axis=0).tolist(),
                           outcome_changes=changes)
                comparisons.append(row)
            if len(layout_outcomes) == len(ACTIONS):
                outcome_layouts.append(np.asarray(layout_outcomes).transpose(1, 0, 2))
    if not comparisons:
        raise ValueError("A repeat comparison needs at least one scheduled layout")
    summary = None
    if all_distance:
        summary = {"distance_columns": ["ball_position", "largest_robot_position"],
                   "all_future_frame_median_p95_max_m": np.quantile(np.concatenate(all_distance), [.5, .95, 1.], axis=0).tolist(),
                   "binary_endpoint_disagreements": {key: endpoints[key] for key in OUTCOME_FIELDS[:6]}}
    family_summary = {}
    for family in sorted({row["family"] for row in comparisons}):
        scheduled = [row for row in comparisons if row["family"] == family]
        paired = [row for row in scheduled if "outcome_changes" in row]
        family_summary[family] = {
            "scheduled_layouts": len({row["layout"] for row in scheduled}),
            "scheduled_action_pairs": len(scheduled), "comparable_eligible_action_pairs": len(paired),
            "binary_endpoint_disagreements": {key: sum(row["outcome_changes"][key] != 0 for row in paired)
                                              for key in OUTCOME_FIELDS[:6]},
            "exact_future_frames": sum(row["exact_future_hashes"] for row in paired),
            "compared_future_frames": 50 * len(paired)}
    return {"left_sha256": checksum(left), "right_sha256": checksum(right), "counts": dict(counts),
            "post_action": summary, "native_relative_effect_repeatability": action_effect_repeatability(outcome_layouts),
            "by_family": family_summary, "trials": comparisons,
            "scope": "Repeat comparison only. No test-set selection or equivalence claim."}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.left, args.right)
    write_json(args.output, result)
    print({key: value for key, value in result.items() if key != "trials"})
