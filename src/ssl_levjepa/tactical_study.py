"""Measure reproducibility and candidate coverage with native, state-only rollouts."""
from collections import Counter, defaultdict
import hashlib
import json
import random

import numpy as np

from .coordination_sim import episodes_from_trace
from .experiment import checksum, write_json
from .layout import resolve_path
from .passing_experiment import SUCCESS, MS, passing_outcome, simulate_schedule
from .outcome_training import decision_inputs, past_frames

ARMS = {"native_a": "NATIVE", "native_b": "NATIVE",
        "preferred": "PREFERRED", "alternate": "ALTERNATE"}
TICKS = 430
SNAPSHOT_FEATURES = (
    "sender_x_m","sender_y_m","sender_vx_mps","sender_vy_mps",
    "relative_ball_x_m","relative_ball_y_m","relative_ball_vx_mps","relative_ball_vy_mps",
    "receiver_x_m","receiver_y_m","receiver_vx_mps","receiver_vy_mps",
    "relative_receiver_x_m","relative_receiver_y_m","relative_receiver_vx_mps","relative_receiver_vy_mps",
    "receiver_distance_m","lane_clearance_1_m","lane_clearance_2_m",
    "receiver_clearance_1_m","receiver_clearance_2_m")
FEATURES = tuple(f"history_{i}_{k}" for i in (0,7,15) for k in SNAPSHOT_FEATURES)+(
    "team_target_from_ball_x_m","team_target_from_ball_y_m","team_target_from_receiver_x_m",
    "team_target_from_receiver_y_m","route_length_m","target_lane_clearance_m","target_clearance_m",
    "receiver_to_target_m","native_preference")


def study_schedule(first, blocks, seed):
    rng = random.Random(seed)
    planned = []
    for block in range(first, first+blocks):
        trial = [{"block": block, "condition": label, "arm": mode, "encoder_seed": 42,
                  "defenders": 3, "short_trace": True, "exact_pair": True,
                  "assignment_seed": rng.getrandbits(63)} for label, mode in ARMS.items()]
        rng.shuffle(trial)
        planned.extend(trial)
    return planned


def run_coverage(output, first, blocks, seed, lombok):
    output = resolve_path(output)
    if blocks<1 or first<0:
        raise ValueError("Use a positive layout budget and a nonnegative first block")
    output.mkdir(parents=True, exist_ok=False)
    plan = study_schedule(first, blocks, seed)
    write_json(output/"protocol.json", {
        "layout_first": first, "layout_count": blocks, "schedule_seed": seed,
        "conditions": ARMS, "ticks": TICKS, "defenders": 3, "feasible_receivers_at_assignment": 2,
        "layout_seed": "SplittableRandom(2026111801 + layout ID).nextLong()",
        "control_target": "assigned receiver with verified stable contact after an attributed pass",
        "progression": "signed forward ball displacement at the first verified controlled reception",
        "advance_thresholds_m": [0, .5, 1],
        "bootstrap": "5000 paired layout resamples; descriptive intervals",
        "phase": "development coverage and reset feasibility",
    })
    simulate_schedule(output,plan,lombok,TICKS)
    return audit(output)


def kinematics(row):
    robots = sorted(row["robots"], key=lambda bot: (bot["team"],bot["id"]))
    pose = np.asarray([r["pose_m_rad"] for r in robots], dtype=float)
    vel = np.asarray([r["velocity_mps_radps"] for r in robots], dtype=float)
    ball = np.array(row["ball"]["position_m"]+row["ball"]["velocity_mps"])
    roster = tuple((r["team"],r["id"]) for r in robots)
    return roster, pose, vel, ball


def snapshot_hash(row):
    roster,pose,vel,ball = kinematics(row)
    payload = [roster,pose.tolist(),vel.tolist(),ball.tolist()]
    return hashlib.sha256(json.dumps(payload,separators=(",",":")).encode()).hexdigest()


def trace_array(rows):
    return {row["timestamp_ns"]:kinematics(row) for row in rows}


def compare_motion(left, right):
    stamps = sorted(set(left)&set(right))
    first = None
    ball_errors, robot_errors = [], []
    for stamp in stamps:
        ids,a,v,x = left[stamp]
        other,b,w,y = right[stamp]
        if ids!=other:
            raise ValueError("Paired snapshot roster changed")
        ball_errors.append(float(np.linalg.norm(x[:3]-y[:3])))
        robot_errors.append(float(np.max(np.linalg.norm(a[:,:2]-b[:,:2],axis=1))))
        if first is None and (not np.allclose(a,b,rtol=0,atol=1e-9)
                or not np.allclose(v,w,rtol=0,atol=1e-9)
                or not np.allclose(x,y,rtol=0,atol=1e-9)):
            first = stamp/MS
    return {"shared_ticks":len(stamps),"first_kinematic_difference_ms":first,
            "max_ball_distance_m":max(ball_errors,default=0),
            "max_robot_distance_m":max(robot_errors,default=0)}


def label(rows, result):
    a = result["assignment"]
    first = next(r for r in rows if r["timestamp_ns"]==a["timestamp_ns"])
    actual = (result.get("last_pass",{}).get("intended_receiver")==a["assigned_receiver"]
              and result.get("last_pass",{}).get("sender_has_pass",False))
    result["attributed_attempt"] = bool(actual)
    result["completed"] = result["outcome"] in SUCCESS
    result["controlled_gain_m"] = None
    if result["outcome"]=="controlled_reception":
        received = next(r for r in rows if r["timestamp_ns"]==result["outcome_ns"])
        sign = -1 if result["last_pass"]["team_frame_inverted"] else 1
        result["controlled_gain_m"] = sign*(received["ball"]["position_m"][0]-first["ball"]["position_m"][0])
    for threshold in (0,.5,1):
        gain = result["controlled_gain_m"]
        result[f"advanced_{threshold}m"] = gain is not None and gain>=threshold


def arm_summary(entries):
    eligible = [r for r in entries if "assignment" in r]
    attributed = sum(r["attributed_attempt"] for r in eligible)
    completed = sum(r["completed"] for r in eligible)
    gain = [r["controlled_gain_m"] for r in eligible if r["controlled_gain_m"] is not None]
    return {"scheduled":len(entries),"eligible":len(eligible),
            "sender_kicks":sum("sender_kick_ns" in r for r in eligible),
            "attributed_attempts":attributed,"completions":completed,
            "completion_per_attempt":completed/attributed if attributed else None,
            "completion_per_start":completed/len(entries),
            "retained_contact":sum(r["retained_possession"] for r in eligible),
            "verified_receptions":len(gain),
            "mean_controlled_gain_m":float(np.mean(gain)) if gain else None,
            "advanced":{str(t):sum(r[f"advanced_{t}m"] for r in eligible) for t in (0,.5,1)},
            "outcomes":dict(Counter(r["outcome"] for r in entries)),
            "missed_ai_ticks":sum(r["missed_ai_ticks"] for r in entries)}


def pair_summary(pairs):
    endpoint = {}
    for name in ("completed","advanced_0.5m","retained_possession"):
        delta = np.asarray([int(b.get(name,False))-int(a.get(name,False)) for a,b in pairs])
        samples = delta[np.random.default_rng(20261120).integers(len(delta),size=(5000,len(delta)))].mean(1)
        endpoint[name] = {"alternate_minus_preferred_per_start":float(delta.mean()),
                          "ci95":np.quantile(samples,[.025,.975]).tolist()}
    both = [(a,b) for a,b in pairs if "assignment" in a and "assignment" in b]
    same = [(a,b) for a,b in both if set(a["assignment"]["candidates"])==set(b["assignment"]["candidates"])]
    return {"jointly_eligible":len(both),"same_candidate_ids":len(same),
            "same_ids_different_executed_receiver":sum(a["attributed_attempt"] and b["attributed_attempt"] and
                a["assignment"]["assigned_receiver"]!=b["assignment"]["assigned_receiver"] for a,b in same),
            "effects":endpoint}


def compare_decisions(preferred, p_motion, alternate, a_motion):
    if "assignment" not in preferred or "assignment" not in alternate:
        return None
    p,a = preferred["assignment"],alternate["assignment"]
    t,u = p["timestamp_ns"],a["timestamp_ns"]
    state = compare_motion({0:p_motion[t]},{0:a_motion[u]})
    same_ids = set(p["candidates"])==set(a["candidates"])
    target_error = None
    if same_ids:
        target_error = max(float(np.linalg.norm(np.array(x)-a["pass_targets_field_m"][id_]))
                           for id_,x in p["pass_targets_field_m"].items())
    return {"timestamp_difference_ms":abs(t-u)/MS,"same_candidate_ids":same_ids,
            "exact_kinematics_and_timestamp":t==u and state["first_kinematic_difference_ms"] is None,
            "robot_distance_m":state["max_robot_distance_m"],"ball_distance_m":state["max_ball_distance_m"],
            "maximum_target_difference_m":target_error}


def candidate_rows(rows, result):
    a = result["assignment"]
    history = past_frames(rows,a["timestamp_ns"])
    design,_,mask,ids = decision_inputs({**a,"history":history},include_image_positions=False)
    assert design.shape[1]==len(FEATURES) and np.isfinite(design[mask]).all()
    return [
        {"decision_id":result["decision_id"],"team":a["team"],"sender":a["sender"],"receiver":receiver,
         "decision_ns":a["timestamp_ns"],"latest_feature_observation_ns":history[-1]["timestamp_ns"],
         "pass_target_field_m":a["pass_targets_field_m"][str(receiver)],
         "native_ratings":a["candidate_native_scores"].get(str(receiver),{}),
         "features":vector.tolist()}
        for vector,eligible,receiver in zip(design,mask,ids,strict=True) if eligible]


def audit(output):
    output = resolve_path(output)
    planned = json.loads((output/"schedule.json").read_text())
    groups = defaultdict(dict)
    entries, candidates, requested_ratings, matched_ratings = [], [], 0, 0
    score_values = defaultdict(list)
    for (rows,trace),run in zip(episodes_from_trace(output/"rollouts.jsonl.gz"),planned,strict=True):
        result = passing_outcome(rows,trace)
        assert (result["block"],result["arm"],result["assignment_seed"])==(
            run["block"],run["arm"],run["assignment_seed"])
        result.update(condition=run["condition"],snapshot_sha256=snapshot_hash(trace["initial_kinematics"]))
        result["decision_id"] = f'{result["block"]}:{result["condition"]}'
        if "assignment" in result:
            a = result["assignment"]
            assert len(a["candidates"])==2
            requested_ratings += len(a["candidates"])
            matched_ratings += sum(bool(v) for v in a["candidate_native_scores"].values())
            for receiver,vector in a["candidate_native_scores"].items():
                prior = "native" if int(receiver)==a["native_receiver"] else "alternate"
                for feature,value in vector.items():
                    score_values[prior,feature].append(value)
            label(rows,result)
            candidates.extend(candidate_rows(rows,result))
        early = [row for row in rows if row["timestamp_ns"]<=
                 result.get("assignment",{}).get("timestamp_ns",float("inf"))]
        groups[run["block"]][run["condition"]] = result,trace_array(early)
        entries.append(result)

    replay = []
    for layout,group in sorted(groups.items()):
        assert set(group)==set(ARMS)
        a,pa = group["native_a"]
        b,pb = group["native_b"]
        c,pc = group["preferred"]
        d,pd = group["alternate"]
        aa = compare_motion(pa,pb)
        ab = compare_motion(pc,pd)
        replay.append({"block":layout,"initial_kinematics_all_match":len({r["snapshot_sha256"] for r,_ in group.values()})==1,
                       "repeat_native":aa,"preferred_alternate":ab,
                       "matched_decisions":compare_decisions(c,pc,d,pd),
                       "both_native_eligible":"assignment" in a and "assignment" in b,
                       "native_eligibility_differs":("assignment" in a)!=("assignment" in b),
                       "native_success_differs":bool(a.get("completed"))!=bool(b.get("completed"))})
    disagreements = [r["repeat_native"]["first_kinematic_difference_ms"] for r in replay
                     if r["repeat_native"]["first_kinematic_difference_ms"] is not None]
    pairs = [(group["preferred"][0],group["alternate"][0]) for group in groups.values()]
    matches = [row["matched_decisions"] for row in replay if row["matched_decisions"] is not None]
    summary = {"layouts":len(groups),"rollouts":len(entries),
               "arms":{arm:arm_summary([r for r in entries if r["condition"]==arm]) for arm in ARMS},
               "all_four_initial_kinematics_equal":sum(a["initial_kinematics_all_match"] for a in replay),
               "native_pairs_diverged_before_action":len(disagreements),
               "native_first_difference_ms_min_median_max":np.quantile(disagreements,[0,.5,1]).tolist() if disagreements else [],
               "native_eligibility_disagreement":sum(r["native_eligibility_differs"] for r in replay),
               "native_completion_disagreement":sum(r["native_success_differs"] for r in replay),
               "native_candidate_ratings_matched":matched_ratings,"native_candidate_ratings_requested":requested_ratings,
               "decision_exact_match_count":sum(entry["exact_kinematics_and_timestamp"] for entry in matches),
               "same_receiver_set_with_ball_and_robots_within_0.10m_count":sum(
                   e["same_candidate_ids"] and e["robot_distance_m"]<=.1 and e["ball_distance_m"]<=.1
                   and e["timestamp_difference_ms"]<=40 for e in matches),
               "candidate_rating_distributions":{f"{tag}/{name}":{"n":len(values),
                   "min_median_max":np.quantile(values,[0,.5,1]).tolist()}
                   for (tag,name),values in sorted(score_values.items())},
               "coverage":pair_summary(pairs)}
    summary["coverage_by_layout_seed_band"] = {
        str(i+1):pair_summary(band) for i,band in enumerate(np.array_split(pairs,min(3,len(pairs))))}
    write_json(output/"rollout_outcomes.json",entries)
    with (output/"candidates.jsonl").open("w",encoding="utf-8") as stream:
        for row in candidates:
            stream.write(json.dumps(row)+"\n")
    write_json(output/"candidate_schema.json",{"version":1,"feature_order":FEATURES,
        "target_units":"metres in field coordinates","join_key":"decision_id",
        "source_rollout_sha256":checksum(output/"rollouts.jsonl.gz"),
        "native_ratings":"empty or absent category means the rating for the exact pass was unavailable"})
    write_json(output/"replay_comparisons.json",replay)
    write_json(output/"metrics.json",summary)
    return summary
