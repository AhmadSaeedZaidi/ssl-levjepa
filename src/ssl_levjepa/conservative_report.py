"""Assemble issue #17 results after all registered experiments finish."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .conservative_live import BLOCKS_PER_ARENA, SEGMENTS_PER_BLOCK, fixed_schedule, live_schedule
from .conservative_replay import (CHECKS as REPLAY_CHECKS, FOLLOWUP_SECONDS, PAIRS_PER_SESSION,
                                  schedule as replay_schedule, summarize_follow_up)
from .conservative_slate import read_qualified_slates
from .conservative_sweep import ALPHAS, MARGINS, selection
from .experiment import checksum, write_json
from .play_data import CONSERVATIVE_REWARD_WEIGHTS, running_intervals, source_episodes, switch_counts, transitions
from .play_evaluation import ARMS, LIVE_ARMS
from .train_entity import SEEDS
from .train_play import BOOTSTRAP_MARGIN


REPORT = "issue-17-conservative-play-selector"
LIVE_FIELDS = ("shots", "same_possession_xg", "turnovers", "possession_share", "goals", "non_native_switch_fraction")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sweep_sensitivity(members):
    """Count grid settings that meet both inequalities against each fixed control."""
    sensitivity = {}
    for seed in SEEDS:
        candidates = members[f"pretrained_{seed}"]["validation_sweep"]
        sensitivity[str(seed)] = {}
        for control in ("random_encoder", "raw_state"):
            reference = members[f"{control}_{seed}"]["selected"]
            count = sum(row["best_validation_td"] < reference["best_validation_td"]
                        and row["fqe_initial_value"] > reference["fqe_initial_value"] for row in candidates)
            sensitivity[str(seed)][control] = {"beating_both_metrics": count, "total_settings": len(candidates)}
    return sensitivity


def audit_capture_results(path, registered, rows):
    """Link each summarized session to the registered starts and simulator artifacts."""
    schedule = path / "schedule.json"
    evidence = read(schedule)
    if evidence["schedule"] != registered or len(rows) != len(registered):
        raise ValueError(f"Evaluation schedule differs from the registered starts at {path}")
    sessions = []
    for task, row in zip(registered, rows, strict=True):
        if any(row[key] != value for key, value in task.items()):
            raise ValueError(f"Evaluation row differs from the scheduled task {task['name']}")
        episodes = row["metrics"]["per_episode"]
        if (len(episodes) != task["episodes"] or
                any(episode["episode_id"] != task["first"] + offset
                    or episode["layout_seed"] != task["layout_first"] + offset
                    or episode["duration_s"] != task["seconds"] or episode["division"] != task["division"]
                    for offset, episode in enumerate(episodes))):
            raise ValueError(f"Wrong layout, arena or duration for {task['name']}")
        folder = path / task["name"]
        runtime = read(folder / "runtime.json")
        protocol = folder / "protocol.json"
        metadata = read(protocol)
        if (runtime["status"] != "completed" or not runtime["source_sha256"]
                or metadata["build_sha256"] != evidence["build_sha256"]
                or metadata["controller_sha256"] != evidence["controller_sha256"]
                or metadata["onnx_sha256"] != evidence["model_sha256"].get(task.get("policy"))):
            raise ValueError(f"Unverified simulator artifacts for {task['name']}")
        sessions.append({"session": task["name"], "episodes_sha256": runtime["source_sha256"],
                         "protocol_sha256": checksum(protocol)})
    return {"schedule_sha256": checksum(schedule), "model_sha256": evidence["model_sha256"], "sessions": sessions}


def audit_prior_switches(path):
    """Recount switches in the original issue 15 traces using the current metric."""
    results = path / "results.json"
    counts = {arm: {"non_native_switches": 0, "eligible_adjacent_pairs": 0, "episodes": 0}
              for arm in LIVE_ARMS[3:]}
    for row in read(results)["sessions"]:
        if row["policy"] not in counts:
            continue
        totals = counts[row["policy"]]
        episodes = list(source_episodes(path / row["name"]))
        if len(episodes) != row["episodes"]:
            raise ValueError(f"Prior live episode count differs for {row['name']}")
        for episode in episodes:
            ticks = episode["outcome_ticks_100hz"]
            if not all("running" in tick for tick in ticks):
                raise ValueError(f"Prior live referee trace is incomplete for {row['name']}")
            switches = switch_counts(episode["decisions"], running_intervals(ticks))
            totals["non_native_switches"] += switches["non_native_switches"]
            totals["eligible_adjacent_pairs"] += switches["eligible_switch_pairs"]
        totals["episodes"] += len(episodes)
    if any(row["episodes"] != 30 or not row["eligible_adjacent_pairs"] for row in counts.values()):
        raise ValueError("Prior switch comparison requires all 30 segments per learned arm")
    return {"source_results_sha256": checksum(results), "switch_counts_by_arm": counts}


def audit_decision_support(path, manifest):
    """Separate choice opportunities and sparse outcome events from total learner ticks."""
    fields = ("goal", "opponent_goal", "shot_xg")
    goal, opponent_goal, shot_xg = (manifest["reward_term_fields"].index(field) for field in fields)
    support = {}
    for row in manifest["shards"]:
        split = support.setdefault(row["round"], {}).setdefault(row["split"], {
            "choice_ticks": 0, "goals": 0, "opponent_goals": 0, "positive_xg_ticks": 0, "choice_spans": {},
        })
        with np.load(path / row["file"], allow_pickle=False) as shard:
            can_choose = (shard["legal"][:, :-1].sum(axis=-1) > 1) & (shard["hold_before"] == 0)
            terms = shard["reward_terms"]
            split["choice_ticks"] += int(np.count_nonzero(can_choose))
            split["goals"] += int(terms[..., goal].sum())
            split["opponent_goals"] += int(terms[..., opponent_goal].sum())
            split["positive_xg_ticks"] += int(np.count_nonzero(terms[..., shot_xg] > 0))
            ticks = can_choose.shape[1]
            for choices in can_choose:
                indexes = np.flatnonzero(choices)
                for span in np.diff(indexes, append=ticks):
                    span = int(span)
                    split["choice_spans"][span] = split["choice_spans"].get(span, 0) + 1
    return support


def audit_fixed_decision_pairing(path, rows):
    """Check whether reset-matched fixed plays also shared the first causal observation."""
    layouts = defaultdict(dict)
    for row in rows:
        hashes = {episode["episode_id"]: episode["initial_kinematics_sha256"]
                  for episode in row["metrics"]["per_episode"]}
        for episode in source_episodes(path / row["name"]):
            data, _ = transitions(episode, reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
            history, valid = data["history"][0], data["valid"][0]
            field = np.asarray(episode["field_size_m"]) / 2
            layouts[episode["layout_seed"]][row["play"]] = (
                history[:, valid, :], field, hashes[episode["episode_id"]]
            )
    if len(layouts) != 40 or any(set(plays) != set(range(6)) for plays in layouts.values()):
        raise ValueError("Fixed-play pairing requires six plays for each of the 40 layouts")
    details = []
    for seed, plays in sorted(layouts.items()):
        native, field, digest = plays[0]
        histories = [history for history, _, _ in plays.values()]
        offsets = (np.asarray(histories)[:, -1, :, :2].astype(float) - native[-1, :, :2]) * field
        distances = np.linalg.norm(offsets, axis=-1)
        details.append({
            "layout_seed": seed,
            "exact_reset_kinematics": all(other == digest for _, _, other in plays.values()),
            "exact_first_history": all(np.array_equal(history, native) for history in histories),
            "max_ball_offset_m": float(distances[:, 0].max()),
            "max_robot_offset_m": float(distances[:, 1:].max()),
        })
    return details


def audit_warmup_replay(path, follow_up=False):
    ledger = read(path)
    sessions = ledger["sessions"]
    if follow_up and ledger["duration_s"] != FOLLOWUP_SECONDS:
        raise ValueError("Play follow-up has an unexpected observation horizon")
    for (division, _, layout, play), session in zip(replay_schedule(follow_up), sessions, strict=True):
        rows = session["comparisons"]
        if (len(rows) != PAIRS_PER_SESSION or not session["protocol_sha256"] or not session["trace_sha256"]
                or any(row["division"] != division or row["layout_seed"] != layout + index
                       or (row["first_play_legal_in_both"] and row["first_plays"] != [0, play])
                       for index, row in enumerate(rows))):
            raise ValueError("Warm-up replay evidence differs from the registered qualification")
    return ledger


def audit_fixed_alpha(path, reference, comparison):
    result = read(path)
    if (not reference or result.get("comparison") != comparison
            or result["manifest_sha256"] != reference["manifest_sha256"]
            or result["fqe"] != reference["fqe"]
            or set(result["members"]) != set(reference["members"])):
        raise ValueError("Fixed-alpha runs must use the existing corpus, FQE and matched arms")
    baseline = {}
    for arm, member in result["members"].items():
        rows = member["validation_sweep"]
        same_alpha = [row for row in reference["members"][arm]["validation_sweep"] if row["alpha_cql"] == .1]
        if (not same_alpha or {row["margin"] for row in rows} != set(MARGINS)
                or any(row["alpha_cql"] != .1 or row["stage1_sha256"] != same_alpha[0]["stage1_sha256"]
                       or row["epochs"] != same_alpha[0]["epochs"] or row["counts"] != same_alpha[0]["counts"] for row in rows)):
            raise ValueError(f"Unmatched fixed-alpha ablation for {arm}")
        baseline[arm] = selection(same_alpha)
    result["all_tick_fixed_alpha_controls"] = baseline
    return result


def audit_decision_boundary(path, reference, support):
    result = audit_fixed_alpha(path, reference, "decision_boundary_fixed_alpha")
    choices = sum(row["train"]["choice_ticks"] for row in support.values())
    if any(row["training_target"] != "next_free_choice" or row["choice_ticks"] != choices
           for member in result["members"].values() for row in member["validation_sweep"]):
        raise ValueError("Decision-boundary targets differ from the registered choices")
    return result


def attach_choice_audit(result, path, support):
    audit_path = path.with_name("choice_audit.json")
    if audit_path.exists():
        audit = read(audit_path)
        validation_choices = sum(row["validation"]["choice_ticks"] for row in support.values())
        if (set(audit) != set(result["members"])
                or any(row["checkpoint_sha256"] != result["members"][arm]["selected"]["checkpoint_sha256"]
                       or row["margin"] != result["members"][arm]["selected"]["margin"]
                       or row["free_choices"] != validation_choices for arm, row in audit.items())):
            raise ValueError("Choice audit refers to different checkpoints or validation contexts")
        result["choice_audit"] = audit


def audit_ordering_models(audit, result_path, sweep):
    if (audit["results_sha256"] != checksum(result_path) or set(audit["models"]) != set(sweep["members"])
            or any(model["onnx_sha256"] != sweep["members"][arm]["export"]["model_sha256"]
                   for arm, model in audit["models"].items())):
        raise ValueError("Q ordering audit differs from the follow-up traces or registered models")


def audit_full_slates(root, expanded):
    manifest_path = root / "manifest.json"
    probe_path = root / "frozen_probe.json"
    manifest = read(manifest_path)
    record = {"manifest": manifest, "manifest_sha256": checksum(manifest_path)}
    if probe_path.exists():
        scores = read(probe_path)
        keys = ("layout_seed", "division", "split", "native_repeat_delta", "target")
        expected = [{key: row[key] for key in keys} for row in read_qualified_slates(root)]
        if scores["manifest_sha256"] != record["manifest_sha256"] or scores["qualified"] != expected:
            raise ValueError("Frozen probe refers to different session-separated outcomes")
        for seed in SEEDS:
            if (scores["models"][f"pretrained_{seed}"]["stage1_sha256"]
                    != expanded["seeds"][str(seed)]["checkpoint_sha256"]):
                raise ValueError("Frozen probe uses a different expanded encoder checkpoint")
        record["probe"] = scores
    supplement_path = root / "supplement_probe.json"
    if supplement_path.exists():
        supplement = read(supplement_path)
        train = read_qualified_slates(root, splits={"train"})
        if (supplement["manifest_sha256"] != record["manifest_sha256"]
                or supplement["layouts"] != [row["layout_seed"] for row in train]
                or supplement["training_sessions"] != sorted({row["session"] for row in train})):
            raise ValueError("Feature supplement audit must use training sessions only")
        for seed in SEEDS:
            if (supplement["models"][f"raw_plus_pretrained_{seed}"]["stage1_sha256"]
                    != expanded["seeds"][str(seed)]["checkpoint_sha256"]):
                raise ValueError("Feature supplement audit uses a different expanded encoder checkpoint")
        record["supplement_probe"] = supplement
    repeat = root.parent / "repeated_training_slates"
    repeat_path = repeat / "rank_repeatability.json"
    if repeat_path.exists():
        repeat_manifest = repeat / "manifest.json"
        scores = read(repeat_path)
        repeated = read(repeat_manifest)
        training = [row["layout_seed"] for session in manifest["sessions"] if session["split"] == "train"
                    for row in session["layouts"]]
        if (scores["manifest_sha256"] != [record["manifest_sha256"], checksum(repeat_manifest)]
                or not repeated["repeated_training"] or any(session["split"] != "train" for session in repeated["sessions"])
                or [row["layout_seed"] for row in scores["layouts"]] != training):
            raise ValueError("Repeated slates differ from the registered training layouts")
        record["repeatability"] = scores
    return record


def assemble(root, tracker_archive=None, prior_live=None):
    stage1 = read(root / "stage1/gate_17a.json")
    transitions = read(root / "packed_round3/manifest.json")
    sweep = read(root / "fit_round3/results.json")
    fixed = read(root / "fixed_validation/results.json")
    timing = read(root / "qualification/results.json")
    live = read(root / "live/results.json")
    learned = set(LIVE_ARMS[3:])
    if (set(stage1["seeds"]) != set(map(str, SEEDS)) or set(sweep["members"]) != learned
            or set(timing["arms"]) != learned or set(live["policy_metrics"]) != set(LIVE_ARMS)
            or live["episodes"] != 2 * BLOCKS_PER_ARENA * SEGMENTS_PER_BLOCK * len(LIVE_ARMS)
            or live["paired_layout_starts"] != 2 * BLOCKS_PER_ARENA * SEGMENTS_PER_BLOCK):
        raise ValueError("The registered seeds, ONNX qualification, and live comparison must be complete")
    capture_evidence = {
        "fixed_validation": audit_capture_results(root / "fixed_validation", list(fixed_schedule()), fixed["validation"]),
        "live": audit_capture_results(root / "live", list(live_schedule(fixed["chosen_play"])), live["sessions"]),
    }
    for arm, member in sweep["members"].items():
        digest = member["export"]["model_sha256"]
        if not member["export"]["parity_pass"] or timing["arms"][arm]["onnx_sha256"] != digest or (
                capture_evidence["live"]["model_sha256"][arm] != digest):
            raise ValueError(f"ONNX qualification and live deployment differ for {arm}")
    round_counts = {}
    for number in (1, 2, 3):
        plan = root / f"round{number}/schedule.json"
        sessions = [row for row in transitions["shards"] if row["round"] == number]
        round_counts[number] = {split: {
            "episodes": sum(row["episodes"] for row in sessions if row["split"] == split),
            "transitions": sum(row["transitions"] for row in sessions if row["split"] == split),
            **{field: sum(row[field] for row in sessions if row["split"] == split)
               for field in ("sticky_starts", "selector_calls", "selector_fallbacks")},
            "action_counts": np.asarray([row["action_counts"] for row in sessions if row["split"] == split]).sum(0).tolist(),
        } for split in ("train", "validation")}
        if round_counts[number]["train"]["transitions"] != 21_000 or round_counts[number]["validation"]["transitions"] != 2520:
            raise ValueError("Sticky training and validation collection is incomplete")
        round_counts[number]["schedule_sha256"] = checksum(plan)
        round_counts[number]["failed_attempts"] = len(list((plan.parent / "failed_attempts").glob("*/attempt_*")))
    timings = {}
    for key, member in sweep["members"].items():
        rows = member["validation_sweep"]
        if {(row["alpha_cql"], row["margin"]) for row in rows} != {(a, m) for a in ALPHAS for m in MARGINS}:
            raise ValueError(f"Missing registered CQL or margin ablations for {key}")
        timings.update({row["candidate"]: row["wall_seconds"] for row in rows})
    sweep["pretrained_grid_sensitivity"] = sweep_sensitivity(sweep["members"])
    stage1["training"] = {}
    for seed in SEEDS:
        folder = root / f"stage1/seed_{seed}"
        training = read(folder / "training_result.json")
        protocol = read(folder / "protocol.json")
        epochs = read(folder / "epochs.json")
        if len(epochs) != stage1["epochs"] or training["checkpoint_sha256"] != stage1["seeds"][str(seed)]["checkpoint_sha256"]:
            raise ValueError("Stage-1 training telemetry differs from the gated checkpoint")
        stage1["training"][str(seed)] = {**training, "protocol": protocol, "epoch_metrics": epochs}
    state_manifest = root / "stage1_data/manifest.json"
    stage1["manifest"] = read(state_manifest)
    sensitivity_path = root / "stage1/checkpoint_sensitivity.json"
    if sensitivity_path.exists():
        sensitivity = read(sensitivity_path)
        if sensitivity["manifest_sha256"] != checksum(state_manifest):
            raise ValueError("Stage-1 checkpoint sensitivity refers to a different corpus")
        stage1["checkpoint_sensitivity"] = sensitivity
    replication_path = root / "stage1/cross_round_replication.json"
    if replication_path.exists():
        replication = read(replication_path)
        if replication["train_manifest_sha256"] != checksum(state_manifest):
            raise ValueError("Stage-1 replication refers to a different training corpus")
        stage1["cross_round_replication"] = replication
    expanded_path = root / "stage1_expanded/gate_17a.json"
    if expanded_path.exists():
        expanded = read(expanded_path)
        expanded_manifest_path = root / "stage1_expanded_data/manifest.json"
        expanded_manifest = read(expanded_manifest_path)
        if (expanded["epochs"] != stage1["epochs"] or set(expanded["seeds"]) != set(stage1["seeds"])
                or expanded_manifest["episodes"] <= stage1["manifest"]["episodes"]):
            raise ValueError("Expanded Stage-1 run differs from the planned corpus-size comparison")
        for seed, row in expanded["seeds"].items():
            folder = expanded_path.parent / f"seed_{seed}"
            protocol = read(folder / "protocol.json")
            if (protocol["data_verification"]["manifest_sha256"] != checksum(expanded_manifest_path)
                    or checksum(folder / f"epoch_{expanded['epochs']:03}.pt") != row["checkpoint_sha256"]):
                raise ValueError("Expanded Stage-1 gate refers to a different dataset or checkpoint")
        stage1["expanded_corpus"] = {
            **expanded, "manifest": expanded_manifest,
            "train_episodes": sum(row["episodes"] for row in expanded_manifest["shards"] if row["split"] == "train"),
            "validation_episodes": sum(row["episodes"] for row in expanded_manifest["shards"] if row["split"] == "validation"),
        }
    trackers = read(tracker_archive) if tracker_archive else None
    expanded_td_path = root / "fit_expanded/results.json"
    expanded_td = read(expanded_td_path) if expanded_td_path.exists() else None
    if expanded_td:
        if (expanded_td["phase"] != "final" or expanded_td["manifest_sha256"] != sweep["manifest_sha256"]
                or set(expanded_td["members"]) != learned or expanded_td["fqe"] != sweep["fqe"]):
            raise ValueError("Expanded Stage-1 TD comparison changed the dataset or evaluation protocol")
        for arm, member in expanded_td["members"].items():
            if arm.startswith("pretrained_"):
                seed = arm.rsplit("_", 1)[1]
                expected = stage1["expanded_corpus"]["seeds"][seed]["checkpoint_sha256"]
                rows = member["validation_sweep"]
                if ({(row["alpha_cql"], row["margin"]) for row in rows} != {(a, m) for a in ALPHAS for m in MARGINS}
                        or any(row["stage1_sha256"] != expected for row in rows)):
                    raise ValueError(f"Expanded Stage-1 TD initialization or grid differs for {arm}")
            elif member != sweep["members"][arm]:
                raise ValueError(f"Expanded Stage-1 TD comparison changed matched control {arm}")
        expanded_td["pretrained_grid_sensitivity"] = sweep_sensitivity(expanded_td["members"])
    early_timing_path = root / "early_timing_seed11/probe.json"
    early_timing = read(early_timing_path) if early_timing_path.exists() else None
    timing_ablation_path = root / "early_timing_cached_ort/probe.json"
    timing_ablation = read(timing_ablation_path) if timing_ablation_path.exists() else None
    replay_path = root / "warmup_replay/qualification_cli/results.json"
    follow_up_path = replay_path.parent.parent / "follow_up/results.json"
    follow_up = audit_warmup_replay(follow_up_path, follow_up=True) if follow_up_path.exists() else None
    if follow_up:
        follow_up["paired_effects"] = summarize_follow_up(follow_up["sessions"])
        audit_path = follow_up_path.with_name("q_order_audit.json")
        if audit_path.exists():
            audit = read(audit_path)
            audit_ordering_models(audit, follow_up_path, sweep)
            follow_up["q_order_audit"] = audit
    decision_support = audit_decision_support(root / "packed_round3", transitions)
    decision_boundary_path = root / "fit_decision_boundary/results.json"
    boundary = (audit_decision_boundary(decision_boundary_path, expanded_td, decision_support)
                if decision_boundary_path.exists() else None)
    raw_skip_path = root / "fit_raw_skip/results.json"
    raw_skip = (audit_fixed_alpha(raw_skip_path, expanded_td, "raw_plus_frozen_entity_fixed_alpha")
                if raw_skip_path.exists() else None)
    if raw_skip:
        for arm, member in raw_skip["members"].items():
            expected = None if arm.startswith("raw_state_") else "raw_plus_frozen_entity"
            if any(row.get("representation") != expected or row.get("training_target") is not None
                   for row in member["validation_sweep"]):
                raise ValueError(f"Hybrid Q representation or TD target changed for {arm}")
    paired_path = root / "fit_paired_replay/results.json"
    paired = audit_fixed_alpha(paired_path, raw_skip, "paired_replay_fixed_alpha") if paired_path.exists() else None
    if paired:
        labels = root / "slate_supervision"
        manifest_path = labels / "manifest.json"
        manifest = read(manifest_path)
        audit_path = root / "repeated_training_slates/rank_repeatability.json"
        matches = [row["layout_seed"] for row in read(audit_path)["layouts"] if all(row["parity"].values())]
        if (manifest["split"] != "train" or manifest["sha256"] != checksum(labels / "advantages.npz")
                or manifest["repeatability_sha256"] != checksum(audit_path) or manifest["layout_seeds"] != matches):
            raise ValueError("Paired advantage data differs from the qualified training repeats")
        for arm, member in paired["members"].items():
            reference = raw_skip["members"][arm]["selected"]
            for row in member["validation_sweep"]:
                protocol = row["paired_supervision"]
                if (protocol["manifest_sha256"] != checksum(manifest_path) or protocol["layout_count"] != len(matches)
                        or any(row.get(key) != reference.get(key) for key in ("representation", "training_target"))):
                    raise ValueError(f"Paired advantage input or TD regime changed for {arm}")
        paired["advantage_manifest"] = manifest
    hysteresis_path = root / "fit_hysteresis_bootstrap/results.json"
    hysteresis = (audit_fixed_alpha(hysteresis_path, raw_skip, "hysteresis_bootstrap_fixed_alpha")
                  if hysteresis_path.exists() else None)
    if hysteresis:
        for arm, member in hysteresis["members"].items():
            reference = raw_skip["members"][arm]["selected"]
            if any(row["bootstrap_margin"] != BOOTSTRAP_MARGIN
                   or any(row.get(key) != reference.get(key)
                          for key in ("representation", "training_target", "paired_supervision"))
                   for row in member["validation_sweep"]):
                raise ValueError(f"Training changed beyond the bootstrap margin for {arm}")
        mechanism_path = root / "bootstrap_margin_mechanism.json"
        if mechanism_path.exists():
            mechanism = read(mechanism_path)
            if (mechanism["reference_sha256"] != checksum(raw_skip_path)
                    or mechanism["manifest_sha256"] != hysteresis["manifest_sha256"]
                    or mechanism["margin"] != BOOTSTRAP_MARGIN
                    or set(mechanism["members"]) != set(raw_skip["members"])
                    or any(row["checkpoint_sha256"] != raw_skip["members"][arm]["selected"]["checkpoint_sha256"]
                           for arm, row in mechanism["members"].items())):
                raise ValueError("Bootstrap mechanism audit refers to different reference checkpoints")
            hysteresis["bootstrap_mechanism"] = mechanism
    for result, path in ((boundary, decision_boundary_path), (raw_skip, raw_skip_path), (paired, paired_path),
                         (hysteresis, hysteresis_path)):
        if result is None:
            continue
        attach_choice_audit(result, path, decision_support)
        audit_path = path.with_name("q_order_audit.json")
        if follow_up and audit_path.exists():
            audit = read(audit_path)
            audit_ordering_models(audit, follow_up_path, result)
            original = follow_up["q_order_audit"]
            if (audit["outcomes"] != original["outcomes"] or audit["informative_pairs"] != original["informative_pairs"]
                    or audit["minimum_absolute_return_delta"] != original["minimum_absolute_return_delta"]):
                raise ValueError("The ablation ordering audit must use the same held-out pairs")
            result["q_order_audit"] = audit
    slates = root / "complete_slates"
    full_slates = (audit_full_slates(slates, stage1["expanded_corpus"])
                   if (slates / "manifest.json").exists() else None)
    value_audit_path = root / "fqe_live_audit.json"
    value_audit = read(value_audit_path) if value_audit_path.exists() else None
    if value_audit:
        if (value_audit["live_results_sha256"] != checksum(root / "live/results.json")
                or value_audit["sweep_sha256"] != checksum(root / "fit_round3/results.json")
                or set(value_audit["metrics"]) != set(LIVE_ARMS)
                or sum(len(session["results"]) for session in value_audit["sessions"]) != live["episodes"]):
            raise ValueError("The value audit must use the original sweep and every registered live rollout")
    decision_audit_path = root / "fqe_decision_audit.json"
    decision_audit = read(decision_audit_path) if decision_audit_path.exists() else None
    if decision_audit:
        required = ("live_results_sha256", "sweep_sha256", "duration_s", "discount")
        if not value_audit or not decision_audit["decision_boundary"] or any(
                decision_audit[key] != value_audit[key] for key in required):
            raise ValueError("Decision-level FQE requires the original horizon-matched live audit")
        def realized(audit):
            return {row["episode_id"]: row["return"] for session in audit["sessions"] for row in session["results"]}
        if realized(decision_audit) != realized(value_audit):
            raise ValueError("Decision-level FQE changed the realized live rewards")
        estimates = decision_audit["decision_validation_estimates"]
        if set(estimates) != learned:
            raise ValueError("Decision-level FQE requires all nine matched learned policies")
        decision_audit["gate_sensitivity"] = {str(seed): {
            control: {"lower_td": sweep["gate_17b"][str(seed)][control]["lower_td"],
                      "higher_fqe": estimates[f"pretrained_{seed}"] > estimates[f"{control}_{seed}"]}
            for control in ARMS[1:]} for seed in SEEDS}
    terminal_path = root / "common_terminal_audit.json"
    terminal = read(terminal_path) if terminal_path.exists() else None
    if terminal:
        if terminal["dataset_sha256"] != checksum(root / "packed_round3/manifest.json"):
            raise ValueError("Common terminal targets refer to a different validation dataset")
        for name, ledger in terminal["sweeps"].items():
            if ledger["results_sha256"] != checksum(root / name / "results.json") or set(ledger["scores"]) != learned:
                raise ValueError(f"Terminal audit refers to different selected checkpoints in {name}")
    coverage_path = root / "coverage_probe.json"
    coverage = read(coverage_path) if coverage_path.exists() else None
    if coverage:
        if coverage["manifest_sha256"] != checksum(root / "coverage_slates/manifest.json"):
            raise ValueError("Coverage results refer to a different simulator cohort")
        qualified = coverage["layouts"]
        distinct = {row["layout_seed"] for row in qualified}
        if len(distinct) != len(qualified) or set(coverage["runs"]) != {str(seed) for seed in SEEDS}:
            raise ValueError("Coverage reporting requires distinct layouts and every registered seed")
        training_count = sum(row["split"] == "train" for row in qualified)
        for seed, run in coverage["runs"].items():
            sparse, broad = (run["coverage"][name]["observed_layouts_by_play"]
                             for name in ("single_uniform", "full_slate"))
            if (sum(sparse) != training_count or broad != [training_count] * len(coverage["plays"])
                    or run["stage1_sha256"] != stage1["expanded_corpus"]["seeds"][seed]["checkpoint_sha256"]):
                raise ValueError("Coverage comparison changed the training budget or frozen initializer")
    return {"stage1": stage1, "sticky_rounds": round_counts, "public_tracker_audit": trackers,
            "decision_support": decision_support, "decision_boundary_ablation": boundary,
            "raw_skip_ablation": raw_skip,
            "paired_replay_ablation": paired,
            "hysteresis_bootstrap_ablation": hysteresis,
            "fqe_live_audit": value_audit,
            "fqe_decision_audit": decision_audit,
            "common_terminal_audit": terminal,
            "full_slate_pilot": full_slates,
            "candidate_coverage_probe": coverage,
            "fixed_decision_pairing": audit_fixed_decision_pairing(root / "fixed_validation", fixed["validation"]),
            "warmup_replay_qualification": audit_warmup_replay(replay_path) if replay_path.exists() else None,
            "warmup_replay_follow_up": follow_up,
            "td_training_hours": sum(timings.values()) / 3600, "sweep": sweep, "fixed_validation": fixed,
            "early_timing_probe": early_timing, "ort_input_caching_ablation": timing_ablation, "expanded_stage1_td": expanded_td,
            "isolated_timing": timing, "live": live, "capture_provenance": capture_evidence,
            "prior_switch_audit": audit_prior_switches(prior_live) if prior_live else None,
            "transition_manifest_sha256": checksum(root / "packed_round3/manifest.json")}


def report(data):
    stage1, sweep, timing, live = (data[key] for key in ("stage1", "sweep", "isolated_timing", "live"))
    protocol = stage1["training"][str(SEEDS[0])]["protocol"]
    architecture = protocol["architecture"]
    status = lambda value: "passed" if value else "failed"
    lines = ["# Issue #17 Conservative Play Selector", "",
             f"Gate 17A **{status(stage1['pass'])}**. Gate 17B **{status(sweep['pass'])}**. "
             f"Isolated 11v11 timing and fallback qualification **{status(timing['pass'])}**.", "",
             "## Stage 1", "",
             f"The compact 26-feature encoder trained for {stage1['epochs']} epochs in each of three seeds. "
             f"The state corpus contained {stage1['manifest']['episodes']} simulator episodes and "
             f"{stage1['manifest']['public_match_episodes']} public match episodes.", "",
             f"Training used width {architecture['width']}, {architecture['heads']} heads, "
             f"feedforward size {architecture['feedforward']}, and preloaded batches of {protocol['batch_size']}. "
             f"It used cosine decay from learning rate {protocol['learning_rate']}, "
             f"regularization weight {protocol['objective']['regularization']}, and "
             f"kinematic auxiliary loss weight {protocol['aux_kinematic_weight']}. The JSON includes the per-epoch curves.", ""]
    if data["public_tracker_audit"]:
        matches = data["public_tracker_audit"]["matches"]
        observed = sum(row["observations"] for row in matches)
        usable = sum(row["strict_windows"] for row in matches)
        lines.extend([f"The public archive contained {observed:,} filtered observations from {len(matches)} matches "
                      f"and {usable} windows at the required exact 20 Hz cadence.", ""])
    lines.extend(["Forecast errors are in meters. Each cell pairs the pretrained and matched random encoder.", "",
                  "| Seed | Arena | Ball RMSE (trained / random) | Lane RMSE (trained / random) | Trained min latent std |",
                  "|---|---|---|---|---|"])
    for seed, row in stage1["seeds"].items():
        for arena in ("DIV_B", "DIV_A"):
            trained, random = row["pretrained"][arena], row["random"][arena]
            lines.append(f"| {seed} | {arena} | {trained['ball_rmse_m']:.4f} / {random['ball_rmse_m']:.4f} | "
                         f"{trained['lane_rmse_m']:.4f} / {random['lane_rmse_m']:.4f} | {trained['min_dim_std']:.4f} |")
    if "checkpoint_sensitivity" in stage1:
        lines.extend(["", "The retrospective checkpoint check uses the same validation episodes. "
                      "The 100-epoch checkpoints remained the TD initializers.", "",
                      "| Earlier checkpoint | Seeds passing every Stage-1 check | Smallest arena latent std |",
                      "|---|---|---|"])
        for epoch, rows in stage1["checkpoint_sensitivity"]["epochs"].items():
            passed = sum(row["gate_17a"] for row in rows.values())
            min_std = min(arena["min_dim_std"] for row in rows.values() for arena in row["pretrained"].values())
            lines.append(f"| {epoch} | {passed}/{len(rows)} | {min_std:.4f} |")
    if "cross_round_replication" in stage1:
        endpoints = stage1["cross_round_replication"]["endpoints"]
        lines.extend(["", "The same readout protocol also scored Round-2 validation episodes, with the readouts "
                      "fit on Round-1 training data. These episodes were collected with a different behavior policy.", "",
                      "| Checkpoint epoch | Seeds passing all checks on Round 2 | Smallest arena latent std |",
                      "|---|---|---|"])
        for epoch, result in endpoints.items():
            rows = result["seeds"]
            passed = sum(row["gate_17a"] for row in rows.values())
            min_std = min(arena["min_dim_std"] for row in rows.values() for arena in row["pretrained"].values())
            lines.append(f"| {epoch} | {passed}/{len(rows)} | {min_std:.4f} |")
    if "expanded_corpus" in stage1:
        expanded = stage1["expanded_corpus"]
        min_std = min(arena["min_dim_std"] for row in expanded["seeds"].values() for arena in row["pretrained"].values())
        lines.extend(["", f"The follow-up fit on all three rounds used {expanded['train_episodes']:,} training "
                      f"and {expanded['validation_episodes']} validation episodes and **{status(expanded['pass'])}** "
                      f"the Stage-1 checks, with a minimum latent standard deviation of {min_std:.4f}. "
                      "It retains the original model and epoch schedule. More episodes also give more optimizer updates "
                      "at the same epoch count. The paired live policies use the original Round-1 initializers.", ""])
    lines.extend(["", "## Sticky exploration and conservative fitting", "",
                  "| Round | Train episodes | Train transitions | Validation episodes | Validation transitions | Train selector fallbacks | Retried captures |",
                  "|---|---|---|---|---|---|---|"])
    for number, row in data["sticky_rounds"].items():
        train, val = row["train"], row["validation"]
        lines.append(f"| {number} | {train['episodes']} | {train['transitions']:,} | {val['episodes']} | "
                     f"{val['transitions']:,} | {train['selector_fallbacks']}/{train['selector_calls']} | {row['failed_attempts']} |")
    support = data["decision_support"]
    train_ticks = sum(row["train"]["transitions"] for row in data["sticky_rounds"].values())
    choices, goals, concessions, xg_ticks = (sum(row["train"][key] for row in support.values())
                                             for key in ("choice_ticks", "goals", "opponent_goals", "positive_xg_ticks"))
    lines.extend(["", "Round 1 used uniform exploration. Rounds 2 and 3 used the previous round’s pretrained "
                  "Q scorer with Boltzmann exploration. Each sampled play lasted three or four 500 ms ticks unless "
                  "referee stoppage cleared the hold. During a hold, the fitted Q target and CQL penalty use the "
                  "one available action. Each split retained whole simulator sessions.", "",
                  f"Only {choices:,} of {train_ticks:,} training ticks ({choices / train_ticks:.1%}) had a choice "
                  "between legal plays with no active hold. The training data recorded "
                  f"{goals} official goals, {concessions} conceded goals, and {xg_ticks} ticks with positive "
                  "shot xG in the reward. The total transition count includes forced actions and "
                  "therefore overstates the number of opportunities to learn a play comparison.", "",
                  f"The final CQL sweep consumed {data['td_training_hours']:.2f} hours of training wall time. "
                  "The FQE model fitted training transitions and scored validation starts to select alpha and margin. "
                  "The selected FQE estimates can be optimistic because the same validation data drove selection. "
                  "FQE uses the logged previous play and remaining hold at each observed state. It does not simulate "
                  "the states or hold histories that an alternative action would create. The independently scheduled "
                  "live comparison measures executed tactical performance.", "",
                  "| Arm | CQL alpha | Margin | Validation TD | Validation FQE | ONNX max abs error | 11v11 p99 (ms) | Isolated fallbacks |",
                  "|---|---|---|---|---|---|---|---|"])
    for key, member in sweep["members"].items():
        selected, isolated = member["selected"], timing["arms"][key]
        parity = max(member["export"]["max_abs_pytorch_ort_error"].values())
        p99 = isolated.get("latency_ms_p50_p95_p99", [None] * 3)[2]
        attempts = isolated["eligible_calls"]
        fallbacks = sum(isolated.get("fallbacks", {}).values())
        latency = "unavailable" if p99 is None else f"{p99:.3f}"
        lines.append(f"| {key} | {selected['alpha_cql']} | {selected['margin']} | {selected['best_validation_td']:.5f} | "
                     f"{selected['fqe_initial_value']:.5f} | {parity:.3g} | {latency} | {fallbacks}/{attempts} |")
    lines.extend(["", "For each pretrained seed, the table counts the tested settings that beat the selected "
                  "control on both validation TD loss and FQE. It includes the zero-penalty ablation.", "",
                  "| Seed | Against random encoder | Against raw state |", "|---|---|---|"])
    for seed, controls in sweep["pretrained_grid_sensitivity"].items():
        counts = [f"{row['beating_both_metrics']}/{row['total_settings']}" for row in controls.values()]
        lines.append(f"| {seed} | " + " | ".join(counts) + " |")
    if data["expanded_stage1_td"]:
        expanded = data["expanded_stage1_td"]
        lines.extend(["", f"The expanded Stage-1 checkpoints **{status(expanded['pass'])}** Gate 17B "
                      "in a separate TD sweep on the same transitions, with the original matched controls.", "",
                      "| Seed | Original pretrained TD | Expanded pretrained TD | Original pretrained FQE | Expanded pretrained FQE |",
                      "|---|---|---|---|---|"])
        for seed in SEEDS:
            arm = f"pretrained_{seed}"
            original, followup = (result["members"][arm]["selected"] for result in (sweep, expanded))
            lines.append(f"| {seed} | {original['best_validation_td']:.5f} | {followup['best_validation_td']:.5f} | "
                         f"{original['fqe_initial_value']:.5f} | {followup['fqe_initial_value']:.5f} |")
    boundary = data.get("decision_boundary_ablation")
    if boundary:
        spans = [int(ticks) for row in support.values() for ticks, count in row["train"]["choice_spans"].items()
                 for _ in range(count)]
        median, p95 = np.quantile(spans, [.5, .95]) * .5
        hours = sum(member["selected"]["wall_seconds"] for member in boundary["members"].values()) / 3600
        lines.extend(["", "## Decision-boundary TD ablation", "",
                      "All nine arms used a fixed CQL weight of 0.1 for 80 epochs. The pretrained arms used the "
                      f"expanded encoder checkpoints. Training took {hours:.2f} hours on the RTX 3060. Training "
                      "accrued rewards until the next tick with a free "
                      "choice or the end of the segment and applied TD and CQL only at free choices. "
                      f"The reward spans had a median of {median:.1f} seconds and a p95 of {p95:.1f} seconds. "
                      "The latent objective still used the full trajectories. Checkpoint selection and FQE used "
                      "the original validation targets and held-out sessions.", "",
                      f"The matched decision-boundary comparison **{status(boundary['pass'])}** the Gate 17B "
                      "inequalities. The live evaluation uses the original sweep.", "",
                      "| Arm | All-tick TD | Decision-boundary TD | All-tick FQE | Decision-boundary FQE |",
                      "|---|---:|---:|---:|---:|"])
        for arm, member in boundary["members"].items():
            original, new = boundary["all_tick_fixed_alpha_controls"][arm], member["selected"]
            lines.append(f"| {arm} | {original['best_validation_td']:.5f} | {new['best_validation_td']:.5f} | "
                         f"{original['fqe_initial_value']:.5f} | {new['fqe_initial_value']:.5f} |")
        choices = boundary.get("choice_audit")
        if choices:
            count = next(iter(choices.values()))["free_choices"]
            lines.extend(["", f"The table counts changes from the legal active or native reference at the "
                          f"selected margin across {count:,} free validation choices.", "",
                          "| Model family | Seed 11 | Seed 29 | Seed 47 |", "|---|---:|---:|---:|"])
            for family in ARMS:
                values = [str(choices[f"{family}_{seed}"]["overrides"]) for seed in SEEDS]
                lines.append(f"| {family} | " + " | ".join(values) + " |")
        ordering = boundary.get("q_order_audit")
        if ordering:
            lines.extend(["", f"On the same {ordering['informative_pairs']} informative pairs from the eight-second "
                          "outcome pilot, the fraction of predicted Q differences with the same direction as "
                          "the realized return difference was:", "",
                          "| Model family | Seed 11 | Seed 29 | Seed 47 |", "|---|---:|---:|---:|"])
            for family in ARMS:
                scores = [ordering["models"][f"{family}_{seed}"]["direction_agreement"] for seed in SEEDS]
                values = [f"{value:.1%}" if value is not None else "Unavailable" for value in scores]
                lines.append(f"| {family} | " + " | ".join(values) + " |")
    raw_skip = data.get("raw_skip_ablation")
    if raw_skip:
        choices = raw_skip.get("choice_audit", {})
        ordering_audit = raw_skip.get("q_order_audit", {})
        ordering = ordering_audit.get("models", {})
        hours = sum(member["selected"]["wall_seconds"] for member in raw_skip["members"].values()) / 3600
        lines.extend(["", "## Raw-state path with frozen encoder features", "",
                      "The pretrained and random arms both kept a trainable raw-state path and added the same "
                      "scaled frozen-encoder input to the value head. Both used the original TD horizon, reward, "
                      "training corpus and validation sessions. All arms ran 80 epochs at CQL alpha 0.1. "
                      f"Training took {hours:.2f} hours on the RTX 3060.", "",
                      f"The matched fixed-alpha comparison **{status(raw_skip['pass'])}** the Gate 17B inequalities. "
                      "These checkpoints have a separate validation ledger. The original live table below uses "
                      "the registered checkpoints from the full sweep.", "",
                      "| Arm | Validation TD | Validation FQE | Margin | Validation overrides | Replay-order agreement |",
                      "|---|---:|---:|---:|---:|---:|"])
        for arm, member in raw_skip["members"].items():
            chosen = member["selected"]
            overrides = choices.get(arm, {}).get("overrides", "Unavailable")
            agreement = ordering.get(arm, {}).get("direction_agreement")
            value = f"{agreement:.1%}" if agreement is not None else "Unavailable"
            lines.append(f"| {arm} | {chosen['best_validation_td']:.5f} | "
                         f"{chosen['fqe_initial_value']:.5f} | {chosen['margin']:.3f} | {overrides} | {value} |")
        if ordering:
            threshold = ordering_audit["minimum_absolute_return_delta"]
            outcomes = ordering_audit["outcomes"]
            better = sum(row["return_delta"] > threshold for row in outcomes)
            count = ordering_audit["informative_pairs"]
            lines.extend(["", f"An always-native ordering would agree on {count - better}/{count} informative "
                          "replay pairs. Each pair still compares one realized rollout per action.", ""])
    paired = data.get("paired_replay_ablation")
    if paired:
        protocol = next(iter(paired["members"].values()))["selected"]["paired_supervision"]
        choices = paired.get("choice_audit", {})
        ordering = paired.get("q_order_audit", {}).get("models", {})
        hours = sum(member["selected"]["wall_seconds"] for member in paired["members"].values()) / 3600
        lines.extend(["", "## Training with paired play advantages", "",
                      f"The auxiliary objective used {protocol['layout_count']} state-matched training layouts. "
                      "Each alternative's label was its discounted return relative to the mean native return, "
                      "averaged over the original and repeated slates. The labels measure a short intervention "
                      "followed by native control. A Huber loss on Q differences had weight "
                      f"{protocol['weight']:.2f} on every {protocol['batch_interval']}th training batch. "
                      "The base TD objective, frozen-encoder comparison, and evaluation protocol stayed fixed. "
                      f"Training took {hours:.2f} hours on the RTX 3060.", "",
                      f"The three-seed comparison **{status(paired['pass'])}** the Gate 17B inequalities.", "",
                      "| Arm | TD | TD change | FQE | FQE change | Validation overrides | Replay-order agreement |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for arm, member in paired["members"].items():
            selected = member["selected"]
            control = paired["all_tick_fixed_alpha_controls"][arm]
            td, fqe = selected["best_validation_td"], selected["fqe_initial_value"]
            overrides = choices.get(arm, {}).get("overrides", "Unavailable")
            agreement = ordering.get(arm, {}).get("direction_agreement")
            value = f"{agreement:.1%}" if agreement is not None else "Unavailable"
            lines.append(f"| {arm} | {td:.5f} | {td - control['best_validation_td']:+.5f} | "
                         f"{fqe:.5f} | {fqe - control['fqe_initial_value']:+.5f} | {overrides} | {value} |")
    hysteresis = data.get("hysteresis_bootstrap_ablation")
    if hysteresis:
        choices = hysteresis.get("choice_audit", {})
        ordering = hysteresis.get("q_order_audit", {}).get("models", {})
        hours = sum(member["selected"]["wall_seconds"] for member in hysteresis["members"].values()) / 3600
        lines.extend(["", "## Hysteresis in the training bootstrap", "",
                      "The bootstrap action used the logged active play as its reference and kept the existing "
                      f"hysteresis rule with a fixed training margin of {BOOTSTRAP_MARGIN:.3f}. The value head "
                      "still used the ordinary three-tick target horizon. The validation checkpoint loss and "
                      f"deployment margin sweep stayed fixed. Training took {hours:.2f} hours on the RTX 3060.", "",
                      f"The matched comparison **{status(hysteresis['pass'])}** the Gate 17B inequalities.", "",
                      "| Arm | TD | TD change | FQE | FQE change | Validation overrides | Replay-order agreement |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for arm, member in hysteresis["members"].items():
            selected = member["selected"]
            control = hysteresis["all_tick_fixed_alpha_controls"][arm]
            td, fqe = selected["best_validation_td"], selected["fqe_initial_value"]
            overrides = choices.get(arm, {}).get("overrides", "Unavailable")
            agreement = ordering.get(arm, {}).get("direction_agreement")
            value = f"{agreement:.1%}" if agreement is not None else "Unavailable"
            lines.append(f"| {arm} | {td:.5f} | {td - control['best_validation_td']:+.5f} | "
                         f"{fqe:.5f} | {fqe - control['fqe_initial_value']:+.5f} | {overrides} | {value} |")
        mechanism = hysteresis.get("bootstrap_mechanism")
        if mechanism:
            shares = [row["changed"] / row["multiaction_bootstraps"] for row in mechanism["members"].values()]
            lines.extend(["", f"On the original fixed reference checkpoints, applying the training margin changed "
                          f"{min(shares):.1%}–{max(shares):.1%} of the bootstrap actions with multiple legal "
                          "choices in the held-out traces.", ""])
    if data["ort_input_caching_ablation"]:
        ablation = data["ort_input_caching_ablation"]
        original = ablation["original"]["latency_ms_p50_p95_p99"][2]
        cached = ablation["cached_ort_inputs"]["latency_ms_p50_p95_p99"][2]
        lines.extend(["", f"In the preliminary 11v11 timing trial, p99 was {original:.2f} ms with the existing "
                      f"scorer and {cached:.2f} ms with reused ONNX input buffers. The same graph and layout seeds "
                      "were used in both runs while the GPU sweep continued. The formal trial uses the existing scorer.", ""])
    lines.extend(["", "## Live results", "",
                  f"Each arm ran {live['matched_segments_per_arm']} fresh 20-second segments, half 6v6 and half 11v11. "
                  f"Initial kinematics agreed across all arms on {live['paired_exact_initial_kinematics']}/"
                  f"{live['paired_layout_starts']} layout seeds. The fixed-play control was {data['fixed_validation']['chosen_name']}.", "",
                  "Cells show the per-segment mean followed by the 95% session-bootstrap interval. "
                  "The switch fraction uses adjacent open-play ticks and counts changes into a non-native play.", "",
                  "| Arm | Shots | Same-possession xG | Turnovers | Possession share | Official goals | Non-native switch fraction |",
                  "|---|---|---|---|---|---|---|"])
    for arm, metrics in live["policy_metrics"].items():
        cells = []
        for field in LIVE_FIELDS:
            metric = metrics[field]
            lo, hi = metric["mean_ci95"]
            cells.append(f"{metric['mean']:.3f} [{lo:.3f}, {hi:.3f}]")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    prior = data.get("prior_switch_audit")
    if prior:
        lines.extend(["", "The archived issue #15 traces were recounted using the same switch metric. "
                      "The earlier figure of 2,058 refers to delivered pretrained non-native selections. "
                      "The fractions below pool eligible adjacent ticks within each family across seeds. "
                      "The two campaigns used different starts and training, so this is a descriptive comparison.",
                      "", "| Learned family | Issue #15 | Issue #17 |", "|---|---:|---:|"])
        for family in ARMS:
            cells = []
            for counts in (prior["switch_counts_by_arm"], live["switch_counts_by_arm"]):
                switches = sum(counts[f"{family}_{seed}"]["non_native_switches"] for seed in SEEDS)
                pairs = sum(counts[f"{family}_{seed}"]["eligible_adjacent_pairs"] for seed in SEEDS)
                cells.append(f"{switches:,}/{pairs:,} ({switches / pairs:.1%})")
            lines.append(f"| {family} | " + " | ".join(cells) + " |")
    shots = live["seed_mean_metrics"]["pretrained"]["shots"]
    lo, hi = shots["session_ci95"]
    lines.extend(["", f"Pretrained minus the mean of Native and Native Repeat was {shots['delta_vs_native']:+.3f} shots per segment "
                  f"(95% paired session interval {lo:+.3f} to {hi:+.3f}).", "",
                  "| Matched learned control | Pretrained shot difference | 95% paired session interval |",
                  "|---|---:|---:|"])
    for control, metrics in live["pretrained_minus_matched_control"].items():
        contrast = metrics["shots"]
        lo, hi = contrast["session_ci95"]
        lines.append(f"| {control} | {contrast['delta']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    shot_intervals = [shots["session_ci95"], *(row["shots"]["session_ci95"]
                                              for row in live["pretrained_minus_matched_control"].values())]
    if all(lo <= 0 <= hi for lo, hi in shot_intervals):
        lines.extend(["", "The shot intervals include zero against the mean of the native replicates and "
                      "against each matched learned control. This experiment leaves the tactical benefit uncertain."])
    native, repeat = (live["policy_metrics"][arm]["shots"]["mean"] for arm in ("native", "native_repeat"))
    inference = live["inference_by_arm"]
    calls = sum(row["eligible"] for row in inference.values())
    fallbacks = sum(row["fallbacks"] for row in inference.values())
    worst = max(row["ms_p50_p95_p99"][2] for row in inference.values())
    lines.extend(["",
                  f"During the parallel live evaluation, there were {fallbacks:,} fallbacks in {calls:,} eligible "
                  f"calls ({fallbacks / calls:.2%}). The highest per-arm p99 was {worst:.2f} ms. "
                  "The isolated qualification above used one simulator.", "",
                  "Simulator trajectories can diverge after identical starting kinematics. Native Repeat measures "
                  f"that variability under the same layout schedule. The absolute difference between the native "
                  f"replicates was {abs(native - repeat):.3f} shots per segment. The JSON includes arena and seed "
                  "results and per-episode telemetry.", "",
                  "## Fixed-play counterfactual audit", ""])
    pairing = data["fixed_decision_pairing"]
    resets = sum(row["exact_reset_kinematics"] for row in pairing)
    histories = sum(row["exact_first_history"] for row in pairing)
    worst_robots = [row["max_robot_offset_m"] for row in pairing]
    lines.extend([f"All six fixed plays matched at reset on {resets}/{len(pairing)} validation layouts and "
                  f"had identical first-decision histories on {histories}/{len(pairing)}. "
                  f"At the final observation before the first decision, the largest robot displacement "
                  f"from the native rollout had a median of {np.median(worst_robots):.3f} m and a "
                  f"maximum of {max(worst_robots):.3f} m across layouts. The fixed-play cohort supports "
                  "a comparison over matched reset layouts. Ranking alternative plays from one decision "
                  "state requires a replay that also reproduces the predecision state.", ""])
    value_audit = data.get("fqe_live_audit")
    if value_audit:
        lines.extend(["## Fitted Q estimates and live returns", "",
                      f"The value audit used the first {value_audit['duration_s']} seconds of each original "
                      f"live segment and discount {value_audit['discount']:.2f}. The fitted evaluator used only "
                      "the original training data. For each learned model, the audit reproduced the original "
                      "validation estimate before evaluating the actual live starting observation. "
                      "The fitted evaluator still uses logged hold histories in its training transitions.", "",
                      "| Arm | FQE at live start | Realized live return | 95% interval on realized return |",
                      "|---|---:|---:|---:|"])
        for arm, values in value_audit["metrics"].items():
            fitted, realized = values["fqe_at_live_start"], values["return"]
            lo, hi = realized["ci95"]
            lines.append(f"| {arm} | {fitted['mean']:+.3f} | {realized['mean']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        diagnostics = value_audit.get("diagnostics")
        if diagnostics:
            gap = diagnostics["learned_mean_gap"]
            lo, hi = gap["ci95"]
            ordering = diagnostics["policy_order_matches"]
            matches = diagnostics["first_plays_compared"] - diagnostics["first_play_mismatches"]
            lines.extend(["", f"Across the nine learned policies, FQE was higher than realized return by "
                          f"{gap['fqe_minus_return']:+.3f} on average (95% paired session interval {lo:+.3f} to {hi:+.3f}). "
                          f"The relative ordering agreed for {ordering['live_start']}/{diagnostics['policy_pair_count']} "
                          f"policy pairs when evaluated at live starts and for {ordering['validation']}/"
                          f"{diagnostics['policy_pair_count']} on the original validation estimates. "
                          f"The first play matched the delivered play on {matches:,}/"
                          f"{diagnostics['first_plays_compared']:,} starts. The ordering compares point estimates.", ""])
        overlap = value_audit.get("logged_validation_prefix_support")
        if overlap:
            first = [row["1"]["matching_prefixes"] for row in overlap.values()]
            middle = [row["10"]["effective_sample_size"] for row in overlap.values()]
            full = [row["30"]["matching_prefixes"] for row in overlap.values()]
            tail = (f"At 15 seconds, {min(full)}–{max(full)} full prefixes matched per policy."
                    if any(full) else "At 15 seconds, no policy matched a full logged action prefix.")
            lines.extend([f"On the original validation logs, {min(first)}–{max(first)} episodes matched a learned "
                          "policy's first decision. At five seconds, the logged action propensities gave effective "
                          f"sample sizes from {min(middle):.2f} to {max(middle):.2f}. {tail} "
                          "A sequential importance-weighted correction would have very little logged support "
                          "after the first few decisions.", ""])
        lines.extend(["The uncertainty intervals resample paired live sessions. They describe rollout variation. "
                      "The Gate 17B comparison still uses the registered held-out validation estimates.", ""])
    decision_audit = data.get("fqe_decision_audit")
    if decision_audit:
        lines.extend(["## Decision-to-decision fitted Q", "",
                      "This estimator fits only at free play choices. It discounts the rewards accrued "
                      "during the hold and any intervening forced-native ticks, then bootstraps at the "
                      "next free choice. For starts with a forced prefix, the comparison includes the "
                      "observed prefix rewards. Training data, frozen live policies and realized live "
                      "returns are shared with the tick-level audit.", "",
                      "| Estimator | Mean FQE minus live return | 95% paired interval | Agreements among 36 live policy orderings |",
                      "|---|---:|---:|---:|"])
        for label, item in (("Tick-level", value_audit), ("Decision-to-decision", decision_audit)):
            diagnostics = item["diagnostics"]
            gap = diagnostics["learned_mean_gap"]
            lo, hi = gap["ci95"]
            lines.append(f"| {label} | {gap['fqe_minus_return']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
                         f"{diagnostics['policy_order_matches']['live_start']} |")
        comparisons = decision_audit["gate_sensitivity"]
        joint = sum(all(pair.values()) for rows in comparisons.values() for pair in rows.values())
        count = sum(len(rows) for rows in comparisons.values())
        lines.extend(["", f"Using the decision-level validation estimates in a sensitivity check, "
                      f"{joint}/{count} seed-control comparisons meet both the original Bellman-loss "
                      "inequality and the alternative FQE inequality. The registered gate remains based "
                      "on the original evaluation.", ""])
    terminal = data.get("common_terminal_audit")
    if terminal:
        labels = {"fit_round3": "Original sweep", "fit_expanded": "Expanded encoder",
                  "fit_decision_boundary": "Decision-boundary training", "fit_raw_skip": "Raw state plus frozen features",
                  "fit_paired_replay": "Paired replay supervision"}
        lines.extend(["## Bellman error on common terminal targets", "",
                      f"The audit scored the logged action on the last three decision ticks of each validation episode. "
                      f"The {terminal['targets']:,} targets span {len(terminal['targets_by_session'])} sessions "
                      f"and include {terminal['validation_free_choices']:,} free choices and "
                      f"{terminal['nonzero_reward_targets']:,} nonzero reward targets. "
                      "Every head saw the same observed reward target, with zero bootstrap. "
                      "The registered Bellman gate uses the full validation horizon.", "",
                      "| Sweep | Lower pretrained loss | Interval favors pretrained | Interval favors control |",
                      "|---|---:|---:|---:|"])
        for name, result in terminal["sweeps"].items():
            pairs = [row for comparisons in result["pretrained_minus_control"].values() for row in comparisons.values()]
            wins = sum(row["delta"] < 0 for row in pairs)
            clear = sum(row["ci95"][1] < 0 for row in pairs)
            losses = sum(row["ci95"][0] > 0 for row in pairs)
            lines.append(f"| {labels[name]} | {wins}/{len(pairs)} | {clear}/{len(pairs)} | {losses}/{len(pairs)} |")
        lines.extend(["", "The intervals resample validation sessions. The comparisons are exploratory.", ""])
    coverage = data.get("candidate_coverage_probe")
    if coverage:
        lines.extend(["## Candidate coverage on fresh simulator starts", "",
                      "The registered cohort scheduled 240 layouts across 60 simulator sessions. "
                      "The sparse fit sees one balanced random alternative per training state. The full fit sees "
                      "all five alternatives. Both fits use the same training states, frozen features, ridge penalty, "
                      "and two native returns per layout as the reference. The full fit uses five times as many "
                      "alternative outcomes, so this comparison measures the effect of collecting those extra outcomes.", "",
                      "| Qualified split and arena | Layouts | Sessions |",
                      "|---|---:|---:|"])
        for name, row in coverage["input_audit"]["strata"].items():
            lines.append(f"| {name} | {row['layouts']} | {row['sessions']} |")
        lines.extend(["", "| Seed | Frozen input | Sparse test pair agreement | Full test pair agreement | "
                      "Full minus sparse selected return (95% CI) |",
                      "|---|---|---:|---:|---:|"])
        def contrast(row):
            lo, hi = row["session_bootstrap_95"]
            return f"{row['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        for seed, run in coverage["runs"].items():
            for model in ("raw_state", "random_encoder", "pretrained"):
                ranks = [run["coverage"][name]["models"][model]["metrics"]["test"]["direction_agreement"]
                         for name in ("single_uniform", "full_slate")]
                scores = [f"{value:.1%}" if value is not None else "n/a" for value in ranks]
                delta = run["paired_selected_return"][f"full_minus_single_{model}"]["test"]
                lines.append(f"| {seed} | {model} | {scores[0]} | {scores[1]} | {contrast(delta)} |")
        lines.extend(["", "| Seed | Full pretrained minus native | Full pretrained minus play mean | "
                      "Full pretrained minus raw state | Full pretrained minus random encoder |",
                      "|---|---:|---:|---:|---:|"])
        for seed, run in coverage["runs"].items():
            scores = [contrast(run["paired_selected_return"][f"full_pretrained_minus_{model}"]["test"])
                      for model in ("native", "play_mean", "raw_state", "random_encoder")]
            lines.append(f"| {seed} | " + " | ".join(scores) + " |")
        lines.extend(["", "Intervals resample whole held-out sessions within each arena. Selected return uses "
                      "the observed 12-second branch for the probe's top action, with the assigned alternative "
                      "released after two seconds. This is a replay ranking experiment. Gate 17B uses multi-step TD "
                      "and off-policy FQE from the registered validation protocol.", ""])
    replay = data.get("warmup_replay_qualification")
    if replay:
        pairs = [row for session in replay["sessions"] for row in session["comparisons"]]
        same_history = sum(row["exact_history"] for row in pairs)
        same_context = sum(all(row[f"same_{key}"] for key in REPLAY_CHECKS) for row in pairs)
        legal = sum(row["first_play_legal_in_both"] for row in pairs)
        lines.extend(["## Recorded warm-up qualification", "",
                      "An opt-in overlay recorded and replayed native actuator commands through the "
                      "80-tick warm-up. The probe used stable bot ID hashes, a seeded pathfinder and ordered pass "
                      "sampling. The first segment used native decisions and the replay used one scheduled fixed "
                      "play for two seconds. Both arenas had the same number of pairs for each fixed play.", "",
                      f"Physics histories matched on {same_history}/{len(pairs)} pairs. The tracked observations, "
                      f"roles, native action records and game state jointly matched on {same_context}/{len(pairs)}. "
                      f"The first action was eligible in both segments on {legal}/{len(pairs)} pairs. "
                      "Each pair represents one native and one fixed-play execution. Parity is measured on the "
                      "logged decision state.", ""])
        if all("outcomes" in session for session in replay["sessions"]):
            shots, goals = (sum(counts[field] for session in replay["sessions"]
                                for counts in session["outcomes"].values()) for field in ("shots", "goals"))
            lines.extend([f"Across {len(pairs) * 2} two-second segments, the shot count was {shots} and the "
                          f"official goal count was {goals}. That horizon qualified replay parity. It provided "
                          "too few scoring events to use as a tactical-value target.", ""])
    follow_up = data.get("warmup_replay_follow_up")
    if follow_up:
        results = follow_up["paired_effects"]
        total = sum(len(session["comparisons"]) for session in follow_up["sessions"])
        alternatives = results["effects"]["all_alternative_plays"]
        outcomes = {side: {metric: sum(session["outcomes"][side][metric] for session in follow_up["sessions"])
                           for metric in ("shots", "goals")} for side in ("native", "branch")}
        lines.extend(["## Eight-second paired outcome pilot", "",
                      f"On {total} new layout pairs, the intervention lasted up to four decision ticks and "
                      "ended early at referee stoppage. Both branches used native choices for the remaining "
                      "six seconds. Recorded decision-state checks passed on "
                      f"{results['comparable_pairs']}/{total} pairs, and {results['non_native_exposures']} "
                      "replay branches actually executed a non-native play.", "",
                      "Differences are pooled across the five alternative plays. The intervals resample "
                      "the two sessions within each arena and assigned play. All scheduled alternative-play pairs "
                      "enter the estimates. The native-repeat contrasts are in the JSON.", "",
                      "| Outcome | Branch minus native | 95% interval |", "|---|---:|---:|"])
        for metric, effect in alternatives.items():
            lo, hi = effect["ci95"]
            lines.append(f"| {metric} | {effect['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
        lines.extend(["", f"Across all pairs including native repeats, the original and replay branches recorded "
                      f"{outcomes['native']['shots']} and {outcomes['branch']['shots']} shots and "
                      f"{outcomes['native']['goals']} and {outcomes['branch']['goals']} official goals, respectively."])
        ordering = follow_up.get("q_order_audit")
        if ordering:
            lines.extend(["", f"The original ONNX models also ranked native against the assigned alternative. "
                          f"Of {len(ordering['outcomes'])} comparable alternative-play pairs, "
                          f"{ordering['informative_pairs']} had an absolute undiscounted return difference above "
                          f"{ordering['minimum_absolute_return_delta']:.2f}. The model agreement fractions below "
                          "are descriptive because each action was executed once per layout.", "",
                          "| Model family | Seed 11 | Seed 29 | Seed 47 |", "|---|---:|---:|---:|"])
            for family in ARMS:
                agreement = [ordering["models"][f"{family}_{seed}"]["direction_agreement"] for seed in SEEDS]
                values = [f"{value:.1%}" if value is not None else "Unavailable" for value in agreement]
                lines.append(f"| {family} | " + " | ".join(values) + " |")
        lines.extend(["", "This outcome pilot measures short interventions. The learned policies and Gate 17B "
                      "are evaluated in the conservative TD sweep above.", ""])
    slate = data.get("full_slate_pilot")
    if slate and slate.get("probe"):
        frozen = slate["probe"]
        rows = frozen["qualified"]
        total = sum(len(session["layouts"]) for session in slate["manifest"]["sessions"])
        train, val, test = (sum(row["split"] == split for row in rows) for split in ("train", "validation", "test"))
        outcomes = [outcome for session in slate["manifest"]["sessions"] for layout in session["layouts"]
                    for outcome in layout["outcomes"].values()]
        shots, goals = (sum(outcome[metric] for outcome in outcomes) for metric in ("shots", "goals"))
        median, p95 = np.quantile([abs(row["native_repeat_delta"]) for row in rows], [.5, .95])
        test_sessions = sum(session["split"] == "test" for session in slate["manifest"]["sessions"])
        lines.extend(["## Full-slate outcome probe", "",
                      "Each layout supplied all six plays and an extra native run after one recorded warm-up. "
                      "Each non-native play lasted up to two seconds and native control continued until 12 seconds. "
                      f"{len(rows)}/{total} layouts matched on the logged predecision state and action delivery. "
                      f"The qualified train, validation and test splits contained {train}, {val} and {test} layouts "
                      "from separate simulator sessions.", "",
                      f"The {len(outcomes)} segments produced {shots} shots and {goals} official goals. The absolute "
                      f"difference between the two native discounted returns had median {median:.3f} and p95 {p95:.3f}. "
                      "The target subtracts the mean of those two returns from each alternative's single rollout. "
                      f"Ridge fits and normalization used the training layouts only. The {test_sessions} independent "
                      "test sessions make the ordering estimates exploratory.", "",
                      "| Input | Test RMSE | Play-order agreement |",
                      "|---|---:|---:|"])
        for name, model in frozen["models"].items():
            metric = model["metrics"]["test"]
            agreement = metric["direction_agreement"]
            value = f"{agreement:.1%}" if agreement is not None else "Unavailable"
            lines.append(f"| {name} | {metric['rmse']:.3f} | {value} |")
        lines.append("")
    if slate and slate.get("supplement_probe"):
        supplement = slate["supplement_probe"]
        lines.extend([f"A separate comparison left each of the {len(supplement['training_sessions'])} training "
                      "sessions out in turn and kept the original validation and test layouts out of the analysis. "
                      f"It fixed the encoder kernel weight at {supplement['supplement_weight']:.2f}.", "",
                      "| Input | Out-of-fold RMSE | Play-order agreement |", "|---|---:|---:|"])
        for name, model in supplement["models"].items():
            metric = model["metrics"]
            agreement = metric["direction_agreement"]
            value = f"{agreement:.1%}" if agreement is not None else "Unavailable"
            lines.append(f"| {name} | {metric['rmse']:.3f} | {value} |")
        lines.append("")
    if slate and slate.get("repeatability"):
        repeated = slate["repeatability"]
        layouts = repeated["layouts"]
        matched = sum(all(row["parity"].values()) for row in layouts)
        lines.extend(["## Repeatability of play outcomes", "",
                      f"Each full training slate ran again in a fresh simulator session. "
                      f"{matched}/{len(layouts)} layouts matched on the recorded decision state and action delivery "
                      "within and across sessions. The table uses those matched layouts. Play pairs tied in both "
                      "runs were excluded, and an asymmetric tie contributed half credit. The intervals resample "
                      "sessions within arena.", "",
                      "| Outcome | Informative play pairs | Direction agreement | 95% interval |",
                      "|---|---:|---:|---:|"])
        for field, row in repeated["outcomes"].items():
            rate = "Unavailable" if row["agreement"] is None else f"{row['agreement']:.1%}"
            interval = "Unavailable" if row["ci95"] is None else f"[{row['ci95'][0]:.1%}, {row['ci95'][1]:.1%}]"
            lines.append(f"| {field} | {row['informative_pairs']} | {rate} | {interval} |")
        lines.append("")
    lines.extend(["## Reproduction", "",
                  "Use the play_rollout build, conservative_campaign, multi_arena_stage1, train_play pack, "
                  "conservative_sweep, conservative_live, and conservative_report entry points in ssl_levjepa. "
                  "Record round 1, train Stage 1, fit the first behavior policy, record and fit round 2, record round 3, "
                  "run the final sweep, qualify isolated inference, and run the paired live comparison. "
                  "Fixed-play selection uses a separate validation schedule and can run during Stage 1. "
                  "Pass the archived issue #15 live directory to `conservative_report --prior-live` "
                  "to reproduce the switch comparison.", ""])
    if replay:
        lines.extend(["For the recorded warm-up qualification, build with `play_rollout build --reproducible-warmup` "
                      "and run `conservative_replay` against that build. Put its output in "
                      "`warmup_replay/qualification_cli` under the run directory.", ""])
    if follow_up:
        lines.extend(["Use `conservative_replay --follow-up` for the longer observation schedule and save it "
                      "under `warmup_replay/follow_up`. Use `--sweep` with the original final sweep to reproduce "
                      "the Q ordering audit.", ""])
    if boundary:
        lines.extend(["Use `conservative_sweep --phase final --epochs 80 --decision-boundary` with the expanded "
                      "Stage-1 checkpoints and packed Round-3 corpus. Save the run under `fit_decision_boundary`.", ""])
    if slate:
        lines.extend(["Run `conservative_slate collect` on the repeatable warm-up build into `complete_slates`. "
                      "Use `conservative_slate probe` with the expanded Stage-1 checkpoints and write "
                      "`complete_slates/frozen_probe.json`.", ""])
    if slate and slate.get("supplement_probe"):
        lines.extend(["Run `conservative_slate supplement-probe` with the same data and checkpoints to write "
                      "`complete_slates/supplement_probe.json`.", ""])
    if raw_skip:
        lines.extend(["Run `conservative_sweep --phase final --epochs 80 --raw-skip` with the expanded Stage-1 "
                      "checkpoints and packed Round-3 corpus under `fit_raw_skip`.", ""])
    if paired:
        lines.extend(["Pack the matched training targets with `conservative_slate pack-advantages`. Then "
                      "repeat the raw-state sweep with `--paired-supervision` pointing to that data. "
                      "Save the result under `fit_paired_replay`.", ""])
    if hysteresis:
        lines.extend(["Repeat the raw-state sweep with `--hysteresis-bootstrap` and save it under "
                      "`fit_hysteresis_bootstrap`.", ""])
        lines.extend(["Use `conservative_value_audit --bootstrap-margin` to write "
                      "`bootstrap_margin_mechanism.json` from the original raw-state comparison.", ""])
    if value_audit:
        lines.extend(["Run `conservative_value_audit --run … --output …` against the original artifacts to produce "
                      "`fqe_live_audit.json` in the run directory.", ""])
    if decision_audit:
        lines.extend(["Use `conservative_value_audit --decision-boundary` to generate "
                      "`fqe_decision_audit.json` with the same archived inputs.", ""])
    if terminal:
        lines.extend(["Use `conservative_value_audit --terminal-targets` to write "
                      "`common_terminal_audit.json` from the saved sweep checkpoints.", ""])
    if slate and slate.get("repeatability"):
        lines.extend(["Use `conservative_slate collect --repeat-training` to capture the same training layouts "
                      "in a new directory. Run `conservative_slate measure-repeatability` with both datasets.", ""])
    if coverage:
        lines.extend(["Run `conservative_slate collect --cohort coverage` under `coverage_slates`. Use "
                      "`conservative_slate coverage-probe` with the expanded encoder to write `coverage_probe.json`.", ""])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracker-archive", type=Path)
    parser.add_argument("--prior-live", type=Path, help="Optional issue 15 live directory for switch comparison")
    args = parser.parse_args()
    evidence = assemble(args.run, args.tracker_archive, args.prior_live)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / f"{REPORT}.json", evidence)
    (args.output / f"{REPORT}.md").write_text(report(evidence), encoding="utf-8")


if __name__ == "__main__":
    main()
