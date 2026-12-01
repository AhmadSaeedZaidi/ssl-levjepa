"""Pack matched support actions into split-isolated shards with auditable exclusions."""
from argparse import ArgumentParser
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from .entity_data import FEATURES, MAX_ENTITIES, canonical_episode
from .experiment import checksum, write_json
from .support_campaign import ACTIONS, FAMILIES, GUARD_NS, HISTORY, PERIOD_NS, causal_window, state_hash, validate_ranges
from .support_outcomes import OUTCOME_FIELDS, label_rollout


ACTION_FEATURES = ("target_dx_m", "target_dy_m", "target_distance_m", *ACTIONS)
TACTICAL_ACTION_FEATURES = (*ACTION_FEATURES, "target_opponent_clearance_m", "passing_lane_clearance_m",
                            "target_goal_distance_m", "target_teammate_spacing_m")


def enrich_action_descriptors(history, valid, opponent, actions, controlled):
    """Append four causal geometry features to archived descriptors without rewriting shards."""
    import torch

    last = history[:, -1]
    positions = -last[..., 12:14]  # Team-frame meters relative to the ball.
    runner = positions.gather(1, controlled[..., None].expand(-1, -1, 2))
    waypoint = runner + actions[..., :2]
    offset = positions[:, None] - waypoint[:, :, None]
    distances = torch.linalg.vector_norm(offset, dim=-1)
    defenders = (valid & opponent)[:, None]

    def clearance(distance, mask):
        return distance.masked_fill(~mask, 12.).amin(dim=-1).clamp(max=12.)

    nearby_defender = clearance(distances, defenders)
    length_sq = waypoint.square().sum(-1)
    line_fraction = ((positions[:, None] * waypoint[:, :, None]).sum(-1)
                     / length_sq[:, :, None].clamp_min(1e-12)).clamp(0, 1)
    lane_distance = torch.linalg.vector_norm(positions[:, None] - line_fraction[..., None] * waypoint[:, :, None], dim=-1)
    lane_clearance = clearance(lane_distance, defenders)
    goal = last[:, 0, 15:16] * last[:, 0, 16:18]
    goal_distance = torch.linalg.vector_norm(goal[:, None] - waypoint, dim=-1)
    slots = torch.arange(positions.shape[1], device=history.device)
    teammates = valid & ~opponent & (slots != 0)
    contact = teammates & (last[..., 21] > .5)
    possession_candidates = torch.where(contact.any(-1, keepdim=True), contact, teammates)
    holder = positions.square().sum(-1).masked_fill(~possession_candidates, float("inf")).argmin(-1)
    spacing_mask = teammates[:, None] & (slots != holder[:, None, None]) & (slots != controlled[..., None])
    spacing = clearance(distances, spacing_mask)
    return torch.cat((actions, torch.stack((nearby_defender, lane_clearance, goal_distance, spacing), dim=-1)), dim=-1)
K = len(ACTIONS)
PAIRING_FIELDS = ("intervention_state", "intervention_observation", "decision_context", "robot", "history", "candidates")
TARGET_PAIRING_FIELDS = (*PAIRING_FIELDS, "target_prefix_physics")


def split_for(layout, ranges, development):
    if development:
        if not 0 <= layout < min(bounds[0] for bounds in ranges.values()):
            raise ValueError(f"Development layout {layout} overlaps a campaign range or reserved IDs")
        return "development"
    for name, (start, end) in ranges.items():
        if start <= layout <= end:
            return name
    raise ValueError(f"Layout {layout} lies outside every registered campaign split")


def encode_frames(frames, roster, field, sign, team):
    compact = []
    for frame in frames:
        bots = {(b["team"], b["id"]): b for b in frame["robots"]}
        if len(bots) != len(frame["robots"]) or set(bots) != set(roster):
            raise ValueError("Robot roster changed within the rollout")
        vectors = [[*bots[key]["pose_m_rad"], *bots[key]["velocity_mps_radps"],
                    int(bots[key]["ball_contact"]) if "ball_contact" in bots[key] else -1] for key in roster]
        ball = frame["ball"]
        compact.append([frame["timestamp_ns"], [*ball["position_m"], *ball["velocity_mps"]], vectors])
    return canonical_episode({"roster": roster, "field_size_m": field, "frames": compact},
                             sign, team, minimum_frames=HISTORY)


def physics_signature(frame):
    contact = tuple(sorted((bot["team"], bot["id"], bot.get("ball_contact")) for bot in frame["robots"]))
    return state_hash(frame), contact


def target_windows(prefix, future, horizons_ms):
    """Slice exact-grid target windows; the target-only prefix ends at the action tick."""
    if prefix.shape[-3] != HISTORY or future.shape[-3] != 50:
        raise ValueError("Expected 16 lead-in and 50 post-action frames")
    sequence = np.concatenate((prefix, future), axis=-3)
    windows = []
    for horizon_ms in horizons_ms:
        offset, remainder = divmod(horizon_ms * 1_000_000, PERIOD_NS)
        if remainder or not 0 < offset <= 50:
            raise ValueError("Target horizon must be on the post-action 20 Hz grid")
        windows.append(sequence[..., offset:offset + HISTORY, :, :])
    return np.stack(windows, axis=-4)


def execution_order(rows):
    """Validate recorded execution ranks while retaining stable candidate identities."""
    if not any("action_execution_order" in row or "execution_order_rank" in row for row in rows):
        return None  # Historical captures did not record this metadata.
    order = rows[0].get("action_execution_order", [])
    if (len(order) != K or sorted(order) != list(range(K)) or len(rows) != K
            or any(row.get("action_execution_order") != order or
                   row.get("execution_order_rank") != order.index(row["replicate"]) for row in rows)):
        raise ValueError("Action execution ranks disagree with candidate identities")
    return order


def is_legal_subset_eligible(legal_flags, min_legal=2):
    """True when native (index 0) is legal and at least `min_legal` total candidates are legal."""
    if len(legal_flags) != K or not 2 <= min_legal <= K:
        raise ValueError(f"Expected {K} legal flags and 2 <= min_legal <= {K}")
    return bool(legal_flags[0]) and sum(bool(flag) for flag in legal_flags) >= min_legal


def eligible_subset_summary(audit_rows, min_legal=2):
    """Compare all-K5 vs variable >=min_legal retention by scenario family on raw audit rows."""
    by_family = {family: {"scheduled": 0, "k5_retained": 0, "subset_retained": 0} for family in FAMILIES}
    for row in audit_rows:
        family = row["family"]
        stats = by_family.setdefault(family, {"scheduled": 0, "k5_retained": 0, "subset_retained": 0})
        stats["scheduled"] += 1
        matched_ok = all(row["matches"].values())
        legal_flags = row.get("legal_by_action", row["eligible_by_action"])
        if matched_ok and all(row["eligible_by_action"]):
            stats["k5_retained"] += 1
        if matched_ok and is_legal_subset_eligible(legal_flags, min_legal=min_legal):
            stats["subset_retained"] += 1
    total_sched = sum(v["scheduled"] for v in by_family.values())
    total_k5 = sum(v["k5_retained"] for v in by_family.values())
    total_sub = sum(v["subset_retained"] for v in by_family.values())
    return {
        "min_legal": min_legal,
        "scheduled": total_sched,
        "k5_retained": total_k5,
        "subset_retained": total_sub,
        "k5_retention_rate": total_k5 / total_sched if total_sched else 0.0,
        "subset_retention_rate": total_sub / total_sched if total_sched else 0.0,
        "by_family": by_family,
    }


def pack_layout(rows, min_legal=K):
    if not 2 <= min_legal <= K:
        raise ValueError(f"min_legal must be between 2 and {K}")
    rows = sorted(rows, key=lambda row: row["replicate"])
    if [row["replicate"] for row in rows] != list(range(K)):
        raise ValueError("Each scheduled layout requires exactly one row for each action")
    if any(row.get("support_controller", "scheduled_action") != "scheduled_action" for row in rows):
        raise ValueError("Live policy decisions cannot be labeled as scheduled counterfactual actions")
    order = execution_order(rows)
    if any(row["status"] != "completed" or row["missed_ai_ticks"] for row in rows):
        raise ValueError("The corpus requires completed actions without missed AI ticks")
    if len({row["source_family"] for row in rows}) != 1:
        raise ValueError("A layout cannot change scenario families across arms")
    matched = {}
    for key in ("intervention_state", "intervention_observation"):
        matched[key] = len({state_hash(row[key]) for row in rows}) == 1
    matched["decision_context"] = all(row.get("decision_context") for row in rows) and len(
        {json.dumps(row["decision_context"], sort_keys=True) for row in rows}) == 1
    matched["robot"] = len({row["controlled_robot"] for row in rows}) == 1
    contexts, choices, eligible, prefixes = [], [], [], []
    for arm, row in enumerate(rows):
        trigger = row["intervention_state"]["timestamp_ns"]
        if row["intervention_observation"]["timestamp_ns"] != trigger:
            raise ValueError("Tracked and physics observations must share the intervention tick")
        contexts.append(causal_window(row["history"], trigger))
        if "target_prefix_physics" in row:
            prefix = row["target_prefix_physics"]
            if ([frame["timestamp_ns"] for frame in prefix] !=
                    [trigger + PERIOD_NS * i for i in range(1 - HISTORY, 1)]
                    or physics_signature(prefix[-1]) != physics_signature(row["intervention_state"])):
                raise ValueError("Target-only prefix must use the action-aligned physics grid")
            prefixes.append(prefix)
        stamps = [frame["timestamp_ns"] for frame in row["future"]]
        if stamps != [trigger + PERIOD_NS * i for i in range(1, 51)]:
            raise ValueError("Exactly 50 post-trigger physics observations are required")
        options = [event for event in row["support_events"] if event["event"] == "support_candidates"]
        picked = [event for event in row["support_events"] if event["event"] == "support_assignment"]
        if len(options) > 1 or len(picked) > 1:
            raise ValueError("Candidate set or assignment was logged more than once")
        option = options[0] if options else None
        if option and (option["timestamp_ns"] != trigger or option["robot"] != row["controlled_robot"]):
            raise ValueError("Candidate set doesn't match the controlled robot and decision tick")
        if picked:
            if option is None or picked[0]["action"] != ACTIONS[arm] or picked[0]["timestamp_ns"] != trigger:
                raise ValueError("Assigned action doesn't match the registered legal set")
            if min_legal == K and list(option["legal"]) != [True] * K:
                raise ValueError("Assigned action doesn't match the registered legal set")
            if min_legal < K and not bool(option["legal"][arm]):
                raise ValueError("Assigned action is marked illegal in candidate set")
        choices.append(option)
        eligible.append(bool(picked))
    matched["history"] = len({tuple(map(physics_signature, context)) for context in contexts}) == 1
    matched["candidates"] = all(choice is not None for choice in choices) and len(
        {json.dumps(choice, sort_keys=True) for choice in choices}) == 1
    if prefixes:
        if len(prefixes) != K:
            raise ValueError("Layout mixes rollouts with and without target-only lead-in")
        matched["target_prefix_physics"] = len({tuple(map(physics_signature, prefix)) for prefix in prefixes}) == 1
    legal_flags = list(choices[0]["legal"]) if matched["candidates"] else [False] * K
    if min_legal == K:
        included = all(matched.values()) and all(eligible)
    else:
        included = (
            all(matched.values())
            and is_legal_subset_eligible(legal_flags, min_legal=min_legal)
            and eligible == legal_flags
        )
    quality = {"layout_id": rows[0]["layout_id"], "family": rows[0]["source_family"],
               "matches": matched, "eligible_by_action": eligible, "legal_by_action": legal_flags,
               "included": included, "action_execution_order": order}
    if not quality["included"]:
        return quality, None

    context = rows[0]["decision_context"]
    team, sign = context["team"], -1 if context["team_frame_inverted"] else 1
    geometry = rows[0]["field_geometry_m"]
    if any(row["field_geometry_m"] != geometry for row in rows):
        raise ValueError("Field geometry changed across arms")
    size = [geometry["length"], geometry["width"]]
    anchor = rows[0]["intervention_observation"]
    roster = sorted((b["team"], b["id"]) for b in anchor["robots"])
    robot = (team, rows[0]["controlled_robot"])
    slot = roster.index(robot) + 1
    position = next(bot["pose_m_rad"][:2] for bot in anchor["robots"] if (bot["team"], bot["id"]) == robot)
    targets = np.asarray(choices[0]["targets_team_mm"], dtype=np.float32) / 1000
    if targets.shape != (K, 2) or not np.isfinite(targets).all():
        raise ValueError("Malformed candidate waypoints")
    offsets = targets - sign * np.asarray(position)
    descriptors = np.concatenate((offsets, np.linalg.norm(offsets, axis=1, keepdims=True), np.eye(K)), axis=1)
    histories, futures, history_times, future_times, labels = [], [], [], [], []
    target_prefixes, target_prefix_times = [], []
    for index, (row, frames) in enumerate(zip(rows, contexts, strict=True)):
        hist, valid, stamps = encode_frames(frames, roster, size, sign, team)
        target_frames = prefixes[index] + row["future"] if prefixes else row["future"]
        future, future_valid, next_stamps = encode_frames(target_frames, roster, size, sign, team)
        if not np.array_equal(valid, future_valid):
            raise ValueError("Future roster differs from the history")
        if prefixes:
            target_prefixes.append(future[:HISTORY])
            target_prefix_times.append(next_stamps[:HISTORY])
            future, next_stamps = future[HISTORY:], next_stamps[HISTORY:]
        histories.append(hist)
        futures.append(future)
        history_times.append(stamps)
        future_times.append(next_stamps)
        if legal_flags[index]:
            outcomes = label_rollout(row)
            labels.append([outcomes[field] for field in OUTCOME_FIELDS])
        else:
            labels.append([0.] * len(OUTCOME_FIELDS))
    labels = np.asarray(labels, dtype=np.float32)
    if not np.isfinite(labels).all():
        raise ValueError("Nonfinite rollout labels")
    item = {"history": np.stack(histories), "future": np.stack(futures), "valid": valid,
            "opponent": (histories[0][-1, :, FEATURES.index("is_enemy")] == 1) & valid,
            "history_ns": np.stack(history_times), "future_ns": np.stack(future_times),
            "trigger_ns": anchor["timestamp_ns"], "layout_id": rows[0]["layout_id"],
            "family_id": FAMILIES.index(quality["family"]), "actions": descriptors.astype(np.float32),
            "controlled": np.full(K, slot, dtype=np.int64), "outcomes": labels}
    if prefixes:
        item["target_prefix"] = np.stack(target_prefixes)
        item["target_prefix_ns"] = np.stack(target_prefix_times)
    if min_legal < K:
        item["legal"] = np.asarray(legal_flags, dtype=np.bool_)
    return quality, item


def pack(sources, campaign, output, development=False, shard_size=64, *, min_legal=K):
    if not 2 <= min_legal <= K:
        raise ValueError(f"min_legal must be between 2 and {K}")
    config = json.loads(campaign.read_text())
    ranges = config["splits"]
    validate_ranges(ranges)
    if tuple(config["actions"]) != ACTIONS or tuple(config["families"]) != FAMILIES or shard_size < 1:
        raise ValueError("Campaign schema or shard size differs")
    output.mkdir(parents=True, exist_ok=False)
    pending, shards, seen = {}, [], set()
    raw, retained, eligibility, matches = Counter(), Counter(), {}, {}
    provenance = []
    trace_fields = None

    def flush(split):
        rows = pending[split]
        target = output / f"{split}_{len(shards):05d}.npz"
        with target.open("xb") as stream:
            np.savez_compressed(stream, **{name: np.stack([row[name] for row in rows]) for name in rows[0]})
        shards.append({"split": split, "file": target.name, "layouts": len(rows), "sha256": checksum(target)})
        rows.clear()

    with (output / "layout_audit.jsonl").open("x", encoding="utf-8") as audit:
        for source in sources:
            provenance.append({"path": str(source.resolve()), "sha256": checksum(source)})
            with source.open(encoding="utf-8") as stream:
                for layout, group in groupby((json.loads(line) for line in stream), key=lambda row: row["layout_id"]):
                    if layout in seen:
                        raise ValueError(f"Duplicate or non-contiguous layout {layout}")
                    seen.add(layout)
                    split = split_for(layout, ranges, development)
                    quality, item = pack_layout(list(group), min_legal=min_legal)
                    observed_fields = TARGET_PAIRING_FIELDS if "target_prefix_physics" in quality["matches"] else PAIRING_FIELDS
                    if trace_fields is None:
                        trace_fields = observed_fields
                    if observed_fields != trace_fields or (not development and trace_fields != TARGET_PAIRING_FIELDS):
                        raise ValueError("Mixed capture schemas or missing required exact-grid target-only lead-in")
                    raw[split] += 1
                    eligibility.setdefault(split, np.zeros(K, dtype=np.int64))[:] += quality["eligible_by_action"]
                    matches.setdefault(split, Counter()).update(k for k, value in quality["matches"].items() if value)
                    audit.write(json.dumps({"split": split, **quality}) + "\n")
                    if item is not None:
                        retained[split] += 1
                        queue = pending.setdefault(split, [])
                        queue.append(item)
                        if len(queue) >= shard_size:
                            flush(split)
        for split, rows in pending.items():
            if rows:
                flush(split)
    if not seen:
        raise ValueError("No scheduled layouts")
    version = "v2" if trace_fields == TARGET_PAIRING_FIELDS else "v1"
    result = {"schema": f"support-counterfactual-{version}", "development_only": development,
              "min_legal": min_legal,
              "campaign_sha256": checksum(campaign), "ranges": ranges, "actions": ACTIONS,
              "features": FEATURES, "action_features": ACTION_FEATURES, "outcomes": OUTCOME_FIELDS,
              "max_entities": MAX_ENTITIES, "sources": provenance, "shards": shards,
              "layout_audit_sha256": checksum(output / "layout_audit.jsonl"),
              "qualification": {split: {"scheduled": raw[split], "retained": retained[split],
                  "eligible_by_action": eligibility[split].tolist(),
                  "match_rate": {name: matches[split][name] / raw[split] for name in trace_fields}}
                  for split in raw}}
    write_json(output / "manifest.json", result)
    return result["qualification"]


def verify(root, split_allowlist=None):
    manifest = json.loads((root / "manifest.json").read_text())
    min_legal = manifest.get("min_legal", K)
    if type(min_legal) is not int or not 2 <= min_legal <= K:
        raise ValueError("Invalid minimum legal action count")
    exact_targets = manifest["schema"] == "support-counterfactual-v2"
    trace_fields = TARGET_PAIRING_FIELDS if exact_targets else PAIRING_FIELDS
    if ((not exact_targets and (manifest["schema"] != "support-counterfactual-v1" or not manifest["development_only"]))
            or tuple(manifest["features"]) != FEATURES
            or tuple(manifest["actions"]) != ACTIONS or tuple(manifest["action_features"]) != ACTION_FEATURES
            or tuple(manifest["outcomes"]) != OUTCOME_FIELDS or manifest["max_entities"] != MAX_ENTITIES):
        raise ValueError("Unexpected counterfactual schema")
    ranges = manifest["ranges"]
    validate_ranges(ranges)
    audit_path = root / "layout_audit.jsonl"
    if checksum(audit_path) != manifest["layout_audit_sha256"]:
        raise ValueError("Pairing audit checksum mismatch")
    retained, audited, expected_legal = set(), set(), {}
    registered_splits = {"development"} if manifest["development_only"] else set(ranges)
    verified_splits = registered_splits if split_allowlist is None else set(split_allowlist)
    if not verified_splits or not verified_splits <= registered_splits:
        raise ValueError("Requested splits differ from the registered corpus")
    counts, matched, eligible, legal_assignment_mismatches = Counter(), {}, {}, Counter()
    coverage_rows = {}
    for line in audit_path.read_text().splitlines():
        row = json.loads(line)
        split, layout = row["split"], row["layout_id"]
        if layout in audited or split != split_for(layout, ranges, manifest["development_only"]):
            raise ValueError("Layout audit repeats a layout or uses the wrong split")
        if (set(row["matches"]) != set(trace_fields) or len(row["eligible_by_action"]) != K
                or any(type(value) is not bool for value in (*row["matches"].values(), *row["eligible_by_action"]))):
            raise ValueError("Invalid raw pairing audit flags")
        audited.add(layout)
        counts[split] += 1
        matched.setdefault(split, Counter()).update(name for name, value in row["matches"].items() if value)
        eligible.setdefault(split, np.zeros(K, dtype=np.int64))[:] += row["eligible_by_action"]
        assignments = row["eligible_by_action"]
        legal = row.get("legal_by_action", assignments) if min_legal == K else row["legal_by_action"]
        if len(legal) != K or any(type(flag) is not bool for flag in legal):
            raise ValueError("Invalid candidate legality flags")
        if split in verified_splits and "family" in row:
            coverage_rows.setdefault(split, []).append(row)
        if min_legal < K and all(row["matches"].values()) and is_legal_subset_eligible(legal, min_legal):
            legal_assignment_mismatches[split] += int(assignments != legal)
        inclusion = all(row["matches"].values()) and (
            all(assignments) if min_legal == K else
            is_legal_subset_eligible(legal, min_legal) and assignments == legal)
        if inclusion != row["included"]:
            raise ValueError("Inclusion conflicts with raw pairing eligibility")
        if inclusion and split in verified_splits:
            retained.add(layout)
            expected_legal[layout] = legal
    seen = set()
    outcome_sums, outcome_counts, action_counts, shot_headroom = {}, Counter(), {}, Counter()
    shot_index = OUTCOME_FIELDS.index("same_pos_shot")
    verified_shards = 0
    for shard in manifest["shards"]:
        split = shard["split"]
        if split not in registered_splits:
            raise ValueError(f"Unregistered shard split {split}")
        if split not in verified_splits:
            continue
        path = root / shard["file"]
        if checksum(path) != shard["sha256"]:
            raise ValueError(f"Shard checksum mismatch: {path}")
        n = shard["layouts"]
        shapes = {"layout_id": (n,), "family_id": (n,), "trigger_ns": (n,), "valid": (n, MAX_ENTITIES),
                  "opponent": (n, MAX_ENTITIES), "controlled": (n, K), "actions": (n, K, len(ACTION_FEATURES)),
                  "outcomes": (n, K, len(OUTCOME_FIELDS)), "history_ns": (n, K, HISTORY), "future_ns": (n, K, 50),
                  "history": (n, K, HISTORY, MAX_ENTITIES, len(FEATURES)),
                  "future": (n, K, 50, MAX_ENTITIES, len(FEATURES))}
        if min_legal < K:
            shapes["legal"] = (n, K)
        if exact_targets:
            shapes["target_prefix_ns"] = shapes["history_ns"]
            shapes["target_prefix"] = shapes["history"]
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(shapes):
                raise ValueError(f"Wrong tensor schema in {path}")
            data = {key: archive[key] for key in shapes}
            if any(data[key].shape != shape for key, shape in shapes.items()):
                raise ValueError(f"Wrong tensor schema in {path}")
            if min_legal < K and (data["legal"].dtype != np.bool_ or any(
                    flags.tolist() != expected_legal.get(layout)
                    for layout, flags in zip(data["layout_id"].tolist(), data["legal"], strict=True))):
                raise ValueError(f"Packed legal mask disagrees with raw audit in {path}")
            if any(not np.isfinite(data[key]).all() for key in shapes):
                raise ValueError(f"Nonfinite tensor in {path}")
            hist, fut, trigger = (data[key] for key in ("history_ns", "future_ns", "trigger_ns"))
            if (any(t.dtype != np.int64 for t in (hist, fut, trigger)) or np.any(np.diff(hist, axis=-1) != PERIOD_NS)
                    or np.any(hist[..., -1] > trigger[:, None] - GUARD_NS)
                    or np.any(fut != trigger[:, None, None] + PERIOD_NS * np.arange(1, 51))):
                raise ValueError(f"Noncausal history or incorrect label horizon in {path}")
            if exact_targets and (data["target_prefix"].dtype != np.float16
                    or data["target_prefix_ns"].dtype != np.int64
                    or np.any(data["target_prefix_ns"] != trigger[:, None, None] + PERIOD_NS * np.arange(1 - HISTORY, 1))):
                raise ValueError(f"Misaligned target-only prefix in {path}")
            if not np.array_equal(data["actions"][..., 3:], np.broadcast_to(np.eye(K), (n, K, K))):
                raise ValueError(f"Candidate order differs from the manifest in {path}")
            valid, opponent, controlled = (data[key] for key in ("valid", "opponent", "controlled"))
            if (valid.dtype != np.bool_ or opponent.dtype != np.bool_ or controlled.dtype != np.int64
                    or not valid[:, 0].all() or not opponent.any(axis=1).all()
                    or np.any(opponent & ~valid) or np.any(opponent[:, 0])
                    or np.any((controlled <= 0) | (controlled >= MAX_ENTITIES))
                    or not np.all(valid[np.arange(n)[:, None], controlled] & ~opponent[np.arange(n)[:, None], controlled])
                    or data["history"].dtype != np.float16 or data["future"].dtype != np.float16
                    or not np.isin(data["outcomes"][..., :6], [0., 1.]).all()
                    or np.any((data["family_id"] < 0) | (data["family_id"] >= len(FAMILIES)))):
                raise ValueError(f"Invalid mask, controlled robot or outcome in {path}")
            outcomes = data["outcomes"]
            mask = data.get("legal", np.ones((n, K), dtype=bool))
            if min_legal < K and np.any(outcomes[~mask] != 0):
                raise ValueError(f"Illegal actions must have zero placeholder labels in {path}")
            outcome_sums.setdefault(split, np.zeros((K, len(OUTCOME_FIELDS)), dtype=np.float64))[:] += np.where(mask[..., None], outcomes, 0).sum(axis=0, dtype=np.float64)
            action_counts.setdefault(split, np.zeros(K, dtype=np.int64))[:] += mask.sum(axis=0)
            outcome_counts[split] += n
            shot_headroom[split] += int(np.count_nonzero((outcomes[:, 0, shot_index] == 0)
                                                        & ((outcomes[:, 1:, shot_index] == 1) & mask[:, 1:]).any(axis=1)))
            for layout in data["layout_id"].tolist():
                if layout in seen or layout not in retained or split_for(layout, ranges, manifest["development_only"]) != shard["split"]:
                    raise ValueError("A retained layout is duplicated, mismatched or leaking across splits")
                seen.add(layout)
        verified_shards += 1
    if seen != retained:
        raise ValueError("Packed layouts and raw audit inclusion disagree")
    results = {}
    for split, count in counts.items():
        if split not in verified_splits:
            continue
        totals = eligible[split]
        gap = (int(totals.max()) - int(totals.min())) / int(totals.max()) if totals.max() else None
        match = {name: matched[split][name] / count for name in trace_fields}
        results[split] = {"scheduled": count, "retained": outcome_counts[split],
                          "match_rate": match, "eligible_by_action": totals.tolist(),
                          "eligible_relative_gap": gap, "legal_assignment_mismatches": legal_assignment_mismatches[split],
                          "pairing_pass": min(match.values()) >= .98 and (gap is not None and gap < .01 if min_legal == K
                                                                         else legal_assignment_mismatches[split] == 0)}
        if split in coverage_rows:
            results[split]["candidate_coverage"] = eligible_subset_summary(coverage_rows[split], min_legal=2)
        if outcome_counts[split]:
            counts_by_action = action_counts[split]
            means = outcome_sums[split] / counts_by_action[:, None].clip(min=1)
            results[split]["retained_legal_counts_by_action"] = counts_by_action.tolist()
            results[split]["retained_outcome_means_by_action"] = {
                action: dict(zip(OUTCOME_FIELDS, row.tolist(), strict=True)) if count else None
                for action, row, count in zip(ACTIONS, means, counts_by_action, strict=True)}
            results[split]["retained_layouts_with_alternative_same_possession_shot_only"] = shot_headroom[split]
    return {"verified_shards": verified_shards, "retained_layouts": len(seen), "splits": results,
            "development_only": manifest["development_only"],
            "pairing_qualified": not manifest["development_only"] and bool(seen)
            and all(item["pairing_pass"] for item in results.values())}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, nargs="+")
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--min-legal", type=int, choices=range(2, K + 1), default=K)
    args = parser.parse_args()
    if args.verify:
        result = verify(args.verify)
        if args.output is not None:
            write_json(args.output, result)
        print(result)
        if not result["pairing_qualified"] and not result["development_only"]:
            raise SystemExit(1)
    else:
        if args.campaign is None or args.output is None:
            parser.error("--source requires --campaign and --output")
        print(pack(args.source, args.campaign, args.output, development=args.development, min_legal=args.min_legal))
