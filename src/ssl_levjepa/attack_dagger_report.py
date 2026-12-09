"""Verify and summarize the Issue #21 passivity and on-policy campaign artifacts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .attack_dagger import PILOT_ARMS, PILOT_BLOCKS, PILOT_SEGMENTS, pilot_advances, read
from .attack_slate import PILOT_ARMS as SLATE_PILOT_ARMS
from .conservative_campaign import schedule_round
from .conservative_report import audit_capture_results
from .experiment import checksum, write_json
from .play_data import ATTACK_BALANCED_REWARD_WEIGHTS
from .play_learning import PLAYS
from .tactical_live_eval import arm_mapping, live_schedule
from .tactical_play_sweep import DENSE_ALPHAS, SWEEP_ARMS
from .train_entity import SEEDS
from .windows_cpu_load import load_summary


REPORT = "issue-21-attack-balanced-dagger"


def optional(root, path):
    file = root / path
    return read(file) if file.exists() else None


def action_support(packed_root, shards):
    """Measure play support at free legal decisions in each collection round."""
    counts = defaultdict(lambda: np.zeros(len(PLAYS), dtype=np.int64))
    propensity = defaultdict(list)
    for shard in shards:
        key = (shard["round"], shard["split"], shard["division"])
        path = packed_root / shard["file"]
        if checksum(path) != shard["sha256"]:
            raise ValueError(f"Action support refers to a changed shard {shard['name']}")
        with np.load(path, allow_pickle=False) as capture:
            choice = (capture["hold_before"] == 0) & (capture["legal"][:, :-1, 1:].any(axis=-1))
            played = capture["action"][choice]
            sampled = capture["propensity"][choice]
            if not np.isfinite(sampled).all() or not ((sampled > 0.) & (sampled <= 1.)).all():
                raise ValueError(f"Invalid logged choice probability in {shard['name']}")
            counts[key] += np.bincount(played, minlength=len(PLAYS))
            propensity[key].extend(sampled.tolist())
    return [{"round": phase, "split": split, "division": arena, "free_legal_choices": int(values.sum()),
             "play_counts": dict(zip(PLAYS, values.tolist(), strict=True)),
             "logged_propensity_p10_p50_p90": np.quantile(propensity[phase, split, arena], [.1, .5, .9]).tolist()}
            for (phase, split, arena), values in sorted(counts.items())]


def assemble(run):
    audit = read(run / "passivity_audit.json")
    fits = optional(run, "reward_fit/results.json") or {}
    for seed, row in fits.items():
        path = run / "reward_fit" / f"ac_tactical_{seed}" / "best.pt"
        if checksum(path) != row["training"]["checkpoint_sha256"]:
            raise ValueError(f"Reward fit checkpoint changed for seed {seed}")
    pilot = optional(run, "pilot/results.json")
    if pilot:
        paired = 2 * PILOT_BLOCKS * PILOT_SEGMENTS
        if (set(fits) != {str(seed) for seed in SEEDS} or pilot["paired_exact_initial_kinematics"] != paired
                or pilot["episodes"] != paired * len(PILOT_ARMS)):
            raise ValueError("The archived reward pilot is incomplete")
        pilot["advance"] = pilot_advances(pilot)
    slate_validation = optional(run, "slate_scorer/validation.json")
    slate_pilot = optional(run, "slate_pilot/results.json")
    if slate_pilot:
        paired = 2 * PILOT_BLOCKS * PILOT_SEGMENTS
        if (not slate_validation or slate_pilot["paired_exact_initial_kinematics"] != paired
                or slate_pilot["episodes"] != paired * len(SLATE_PILOT_ARMS)):
            raise ValueError("The archived slate-head pilot is incomplete")
        slate_pilot["advance"] = pilot_advances(slate_pilot)
    bounded_behavior = optional(run, "bounded_behavior.json")
    if bounded_behavior and (not slate_pilot or bounded_behavior["previous_pilot_sha256"] != checksum(run / "slate_pilot/results.json")
                             or bounded_behavior["validation_sha256"] != checksum(run / "slate_scorer/validation.json")):
        raise ValueError("The bounded data-collection policy refers to different development evidence")
    packed = optional(run, "packed_round4/manifest.json")
    dagger = None
    if packed:
        plan = run / "round4/schedule.json"
        plan_data = read(plan)
        source = {"reward": "pilot/results.json", "slate": "slate_pilot/results.json",
                  "bounded_slate": "bounded_behavior.json"}[plan_data["behavior_source"]]
        if (checksum(plan) != packed["source_schedule_sha256"][-1]
                or checksum(run / source) != plan_data["behavior_evidence_sha256"]):
            raise ValueError("Round 4 dataset provenance differs from the pilot and schedule")
        registered = {task["name"]: task for task in schedule_round(4)}
        if plan_data["schedule"] != list(registered.values()):
            raise ValueError("Round 4 schedule differs from the registered training experiment")
        episodes, transitions, overall_episodes, overall_steps = Counter(), Counter(), Counter(), Counter()
        behavior = {split: {"sticky_starts": 0, "selector_calls": 0, "selector_fallbacks": 0,
                            "action_counts": dict.fromkeys(PLAYS, 0)} for split in ("train", "validation")}
        used = set()
        for shard in packed["shards"]:
            split = shard["split"]
            if split not in behavior or used.intersection(shard["episode_ids"]) or len(set(shard["episode_ids"])) != shard["episodes"]:
                raise ValueError("Packed play corpus contains overlapping or incomplete episodes")
            used.update(shard["episode_ids"])
            overall_episodes[split] += shard["episodes"]
            overall_steps[split] += shard["transitions"]
            if shard["round"] == 4:
                task = registered.pop(shard["name"])
                if any(shard[key] != value for key, value in task.items()):
                    raise ValueError("A packed shard does not match its Round 4 rollout")
                runtime_path = run / "round4" / shard["name"] / "runtime.json"
                timing = read(runtime_path)
                if timing["status"] != "completed" or timing["source_sha256"] != shard["source_sha256"]:
                    raise ValueError("A packed Round 4 shard lacks its completed source")
                episodes[split] += shard["episodes"]
                transitions[split] += shard["transitions"]
                bucket = behavior[split]
                for key in ("sticky_starts", "selector_calls", "selector_fallbacks"):
                    bucket[key] += shard[key]
                for play, count in zip(PLAYS, shard["action_counts"], strict=True):
                    bucket["action_counts"][play] += count
        if registered:
            raise ValueError("The packed corpus omits registered Round 4 sessions")
        dagger = {"schedule": plan_data, "packed_sha256": checksum(run / "packed_round4/manifest.json"),
                  "episodes": dict(episodes), "transitions": dict(transitions), "behavior": behavior,
                  "total_episodes": dict(overall_episodes), "total_transitions": dict(overall_steps),
                  "action_support": action_support(run / "packed_round4", packed["shards"])}
    stage1 = optional(run, "ac_stage1/gate_19b.json")
    if stage1:
        if not dagger or set(stage1["seeds"]) != {str(seed) for seed in SEEDS}:
            raise ValueError("Stage 1 lacks the registered corpus or seed set")
        stage1["training"] = {}
        for seed, member in stage1["seeds"].items():
            folder = run / "ac_stage1" / f"seed_{seed}"
            training = read(folder / "training_result.json")
            checkpoint = folder / f"epoch_{stage1['epochs']:03}.pt"
            artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (artifact["manifest_sha256"] != dagger["packed_sha256"]
                    or artifact["seed"] != int(seed) or artifact["epoch"] != stage1["epochs"]
                    or checksum(checkpoint) != member["ac_tactical_pretrained"]["checkpoint_sha256"]
                    or training["checkpoint_sha256"] != member["ac_tactical_pretrained"]["checkpoint_sha256"]):
                raise ValueError(f"Stage 1 evidence links to a different checkpoint or corpus for seed {seed}")
            stage1["training"][seed] = {key: value for key, value in training.items() if key != "checkpoint"}
    sweep = optional(run, "td_sweep/summary.json")
    if sweep:
        expected = {f"{arm}_{seed}" for arm in SWEEP_ARMS for seed in SEEDS}
        if (not dagger or not stage1 or sweep["transition_manifest_sha256"] != dagger["packed_sha256"]
                or set(sweep["members"]) != expected or sweep["alphas"] != list(DENSE_ALPHAS)):
            raise ValueError("The final selector sweep refers to another training corpus or arm set")
        sweep["compute"] = {}
        for name, member in sweep["members"].items():
            if {row["alpha_cql"] for row in member["candidates_summary"]} != set(DENSE_ALPHAS):
                raise ValueError(f"Missing registered TD configuration for {name}")
            timings = []
            for row in member["candidates_summary"]:
                candidate = run / "td_sweep/candidates" / row["candidate"]
                fit = read(candidate / "training.json")
                if (fit["manifest_sha256"] != dagger["packed_sha256"] or fit["seed"] != member["seed"]
                        or fit["alpha_cql"] != row["alpha_cql"] or fit["reward_weights"] != ATTACK_BALANCED_REWARD_WEIGHTS
                        or checksum(candidate / "best.pt") != fit["checkpoint_sha256"]):
                    raise ValueError(f"A reported TD fit differs from its checkpoint or configuration for {name}")
                if row["alpha_cql"] == member["selected_alpha_cql"] and fit["checkpoint_sha256"] != member["checkpoint_sha256"]:
                    raise ValueError(f"The selected TD fit changed for {name}")
                timings.append({key: fit[key] for key in ("alpha_cql", "wall_seconds", "device", "peak_reserved_bytes")})
            graph = run / "td_sweep/exports" / name / "play_selector.onnx"
            if (checksum(graph) != member["export"]["model_sha256"]
                    or member["export"]["checkpoint_sha256"] != member["checkpoint_sha256"]):
                raise ValueError(f"Reported TD export differs from its selected checkpoint for {name}")
            sweep["compute"][name] = timings
    post_live_timing = optional(run, "qualification_after_live/results.json")
    qualification = post_live_timing or optional(run, "qualification/results.json")
    if qualification and (not sweep or not qualification.get("fresh_cohort") or any(
            row["onnx_sha256"] != sweep["members"][row["sweep_name"]]["export"]["model_sha256"]
            for row in qualification["arms"].values())):
        raise ValueError("The isolated Java result refers to another selector sweep")
    live = optional(run, "live/results.json")
    if live:
        if (not sweep or live["sweep_sha256"] != checksum(run / "td_sweep/summary.json")
                or live["matched_segments_per_arm"] != 240 or live["episodes"] != 2880
                or live["paired_exact_initial_kinematics"] != 240):
            raise ValueError("Final live evidence lacks the registered sweep or full paired cohort")
        provenance = audit_capture_results(run / "live", list(live_schedule(fresh=True)), live["sessions"])
        expected_models = {arm: sweep["members"][member]["export"]["model_sha256"]
                           for arm, member in arm_mapping().items()}
        if provenance["model_sha256"] != expected_models:
            raise ValueError("Live session checkpoints differ from the selected exports")
        live["capture_provenance"] = provenance
    initial_preflight = [load_summary(read(path)["before"])
                         for path in sorted((run / "qualification_cpu_busy").rglob("cpu_load.json"))]
    retry_windows = []
    for folder in ("qualification", "qualification_after_live"):
        for path in sorted((run / folder).rglob("cpu_load.json")):
            measurements = read(path)
            retry_windows.extend(measurements.get("prior_preflight_windows", []))
            observed = load_summary(measurements["before"])
            if not observed["pass"]:
                retry_windows.append(observed)
    return {"passivity_audit": audit, "reward_fits": fits, "reward_pilot": pilot, "round4": dagger,
            "action_conditioned_stage1": stage1, "td_sweep": sweep,
            "isolated_qualification": qualification, "live_evaluation": live,
            "initial_qualification_preflight": initial_preflight, "rejected_qualification_windows": retry_windows,
            "slate_validation": slate_validation, "slate_pilot": slate_pilot, "bounded_behavior": bounded_behavior,
            "q_only_probe": optional(run, "q_only_probe/results.json")}


def report(evidence):
    audit = evidence["passivity_audit"]
    lines = ["# Issue #21 Attack-balanced Sumatra play selection", "", "## Issue #19 passivity audit", "",
             f"The audit covers {audit['train_ticks']:,} archived training ticks before the new reward fit.", "",
             "| Dense reward term | Weight | Nonzero ticks | Mean absolute contribution per tick |",
             "|---|---:|---:|---:|"]
    for name, row in audit["reward_contribution"].items():
        lines.append(f"| {name} | {row['weight']:g} | {row['nonzero_ticks']:,} | {row['absolute_mean_per_tick']:.5f} |")
    lines.extend(["", "| Arena | Policy | Recycle share on eligible ticks | Shots per 20 s | Same-possession xG |",
                  "|---|---|---:|---:|---:|"])
    for arena, members in audit["live_by_arena"].items():
        for name, row in members.items():
            share = row["play_counts"]["possession_recycle"] / row["eligible_ticks"]
            lines.append(f"| {arena} | {name} | {share:.1%} | {row['shots']:.3f} | {row['same_possession_xg']:.4f} |")
    if "live_decision_mix" in audit:
        def recycle_share(counts):
            total = sum(counts.values())
            return f"{counts['possession_recycle']}/{total} ({counts['possession_recycle']/total:.1%})" if total else "n/a"

        lines.extend(["", "| Arena | Policy | Recycle at fresh choices | Recycle while tied | Recycle while leading | "
                      "Recycle while trailing |",
                      "|---|---|---:|---:|---:|---:|"])
        for arena, members in audit["live_decision_mix"]["selection_counts"].items():
            for name, row in members.items():
                shares = " | ".join(recycle_share(row[phase]) for phase in ("fresh", "tied", "leading", "trailing"))
                lines.append(f"| {arena} | {name} | {shares} |")
        if "timing_by_arena" in audit["live_decision_mix"]:
            lines.extend(["", "Archived parallel 11v11 inference separated decision time from causal feature preparation.", "",
                          "| Policy | Decision p99 (ms) | Preparation p99 (ms) | Decision fallbacks |",
                          "|---|---:|---:|---:|"])
            for name, row in audit["live_decision_mix"]["timing_by_arena"]["DIV_A"].items():
                lines.append(f"| {name} | {row['decision_ms_p50_p95_p99'][2]:.2f} | {row['prepare_ms_p50_p95_p99'][2]:.2f} | "
                             f"{sum(row['fallback_reasons'].values())}/{row['calls']} |")
    lines.extend(["", "Play frequencies are observational. The matched fits change the shot-quality weight from 1 to 4 "
                  "and preserve the other reward terms and deployment margins.", "", "## Matched reward comparison", ""])
    for seed, row in evidence["reward_fits"].items():
        fit = row["training"]
        lines.append(f"- Seed {seed} completed {fit['epochs']} epochs in {fit['wall_seconds']:.1f} seconds. "
                     f"Its minimum validation TD loss under the new reward was {fit['best_validation_td']:.5f}.")
    pilot = evidence["reward_pilot"]
    lines.append("")
    if pilot:
        lines.extend(["", f"The screening cohort used {pilot['paired_exact_initial_kinematics']} matched starts. "
                      f"The candidate {'advanced' if pilot['advance'] else 'failed the advancement criteria'}.", "",
                      "| Outcome | Reweighted minus Stage 19C | Session-bootstrap 95% interval |", "|---|---:|---:|"])
        fields = pilot["pretrained_minus_matched_control"]["stage19c"]
        for key in ("shots", "same_possession_xg", "turnovers", "goals", "opponent_goals"):
            row = fields[key]
            lo, hi = row["session_ci95"]
            lines.append(f"| {key} | {row['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    else:
        lines.append("The paired reward screening is pending.")
    slate = evidence["slate_validation"]
    if slate:
        lines.extend(["", "## Matched-outcome slate heads", "",
                      f"A linear head predicts shot count, same-possession xG, turnovers, and goals from "
                      f"{slate['train_layouts']} matched training layouts. The head prefers predicted shot upside under independent "
                      f"xG and turnover constraints. Thresholds used {slate['validation_layouts']} archived validation layouts.", "",
                      "| Frozen features | Turnover limit | Validation shots vs Stage 19C | xG delta | Turnover delta |",
                      "|---|---:|---:|---:|---:|"])
        for name, row in slate["selection"].items():
            limit = row["selected_turnover_limit"]
            if limit is not None:
                metrics = row["mean_validation_deltas"][str(limit)]
                lines.append(f"| {name} | {limit} | {metrics['shots']:+.3f} | {metrics['same_possession_xg']:+.4f} | "
                             f"{metrics['turnovers']:+.3f} |")
        slate_pilot = evidence["slate_pilot"]
        if slate_pilot:
            lines.extend(["", f"The slate-head pilot reproduced {slate_pilot['paired_exact_initial_kinematics']} fresh physical starts.", "",
                          "| Comparison | Shots per segment (95% interval) | xG delta | Turnover delta | Goal-difference delta |",
                          "|---|---:|---:|---:|---:|"])
            for control, metrics in slate_pilot["pretrained_minus_matched_control"].items():
                shots = metrics["shots"]
                lo, hi = shots["session_ci95"]
                lines.append(f"| Slate minus {control} | {shots['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                             f"{metrics['same_possession_xg']['delta']:+.4f} | {metrics['turnovers']['delta']:+.3f} | "
                             f"{metrics['goal_difference']['delta']:+.3f} |")
            lines.extend(["", "The slate head advanced to DAgger." if slate_pilot["advance"] else
                          "The slate head missed the DAgger advancement criteria."])
        else:
            lines.extend(["", "The separate live slate-head pilot is pending."])
    dagger = evidence["round4"]
    bounded = evidence["bounded_behavior"]
    if bounded:
        lines.extend(["", "## Bounded on-policy exploration", "",
                      f"After both screening experiments, the exploratory policy keeps the Stage 19C scores and adds "
                      f"at most {bounded['score_bonus']} to an alternative. The model must predict at least "
                      f"{bounded['shot_floor']} additional shots and nonnegative changes to team xG and goals scored, with no increase in "
                      "predicted turnovers. The three seed-matched policies generate new training rollouts. "
                      "Their deployment value remains to be measured on fresh live starts."])
    if dagger:
        lines.extend(["", "## Sticky DAgger training corpus", ""])
        for split, count in dagger["episodes"].items():
            selection = dagger["behavior"][split]
            lines.append(f"- {split.capitalize()} added {count:,} episodes and {dagger['transitions'][split]:,} transitions. "
                         f"The combined split contains {dagger['total_episodes'][split]:,} episodes. Round 4 logged "
                         f"{selection['sticky_starts']:,} sticky starts and {selection['selector_fallbacks']:,} fallbacks "
                         f"in {selection['selector_calls']:,} selector calls.")
        lines.extend(["", "Action support at unheld legal decisions in the training split. "
                      "The counts include any native decisions produced by inference fallback.", "",
                      "| Round | Arena | Choices | Non-native share | Possession recycle share | Median logged probability |",
                      "|---|---|---:|---:|---:|---:|"])
        for row in dagger["action_support"]:
            if row["split"] == "train":
                decisions = row["free_legal_choices"]
                non_native = 1 - row["play_counts"]["native_auto"] / decisions
                recycle = row["play_counts"]["possession_recycle"] / decisions
                median = row["logged_propensity_p10_p50_p90"][1]
                lines.append(f"| {row['round']} | {row['division']} | {decisions:,} | "
                             f"{non_native:.1%} | {recycle:.1%} | {median:.3f} |")
    stage1 = evidence["action_conditioned_stage1"]
    if stage1:
        status = "passed" if stage1["latent_health_pass"] else "failed"
        lines.extend(["", "## Retrained action-conditioned Stage 1", "",
                      f"Three runs completed {stage1['epochs']} epochs each. The latent-health gate {status}.", "",
                      "| Seed | AC tactical RMSE | Passive RMSE | Random RMSE | Ball min std, Div A / Div B | GPU wall hours |",
                      "|---|---:|---:|---:|---:|---:|"])
        for seed, member in stage1["seeds"].items():
            pretrained = member["ac_tactical_pretrained"]
            errors = [member[arm]["dense_tactical_val_rmse"] for arm in ("ac_tactical_pretrained", "passive_pretrained", "random_encoder")]
            std = [pretrained["latent_health"][arena]["ball_min_dim_std"] for arena in ("DIV_A", "DIV_B")]
            hours = stage1["training"][seed]["wall_seconds"] / 3600
            lines.append(f"| {seed} | {errors[0]:.4f} | {errors[1]:.4f} | {errors[2]:.4f} | {std[0]:.3f} / {std[1]:.3f} | {hours:.3f} |")
    sweep = evidence["td_sweep"]
    if sweep:
        fits = [row for values in sweep["compute"].values() for row in values]
        hours = sum(row["wall_seconds"] for row in fits) / 3600
        lines.extend(["", "## Retrained conservative TD sweep", "",
                      f"All {len(fits)} fits completed and consumed {hours:.2f} hours of training wall time. "
                      "Margins were selected on validation layouts. The replay returns below use the archived test cohort.", "",
                      "| Model | Val TD | CQL | Hysteresis | Replay return vs native (95% CI) | ONNX p99 ms |",
                      "|---|---:|---:|---:|---:|---:|"])
        for name, row in sweep["members"].items():
            replay = row["gated_test_vs_native"]
            lo, hi = replay["session_bootstrap_95"]
            p99 = row["export"]["standalone_q_ms_p50_p95_p99"][2]
            lines.append(f"| {name} | {row['best_validation_td']:.5f} | {row['selected_alpha_cql']:g} | "
                         f"{row['selected_margin']:g} | {replay['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p99:.3f} |")
    q_probe = evidence["q_only_probe"]
    if q_probe:
        lines.extend(["", "## Exploratory Q-only export", "",
                      f"The probe alternated {q_probe['samples_per_model']} calls per graph while the simulator pilot was running. "
                      "Both variants used the same checkpoint and requested only Q scores. The portable export retains both outputs.", "",
                      "| Seed | Original p99 (ms) | Q-only p99 (ms) | Maximum Q error vs PyTorch |",
                      "|---|---:|---:|---:|"])
        for seed, row in q_probe["seeds"].items():
            lines.append(f"| {seed} | {row['two_outputs_ms'][2]:.2f} | {row['q_only_ms'][2]:.2f} | {row['max_error']:.3g} |")
    timing = evidence["isolated_qualification"]
    preflight = evidence["initial_qualification_preflight"]
    if preflight:
        lines.extend(["", f"The initial qualification stopped before launching the first arm after {len(preflight)} "
                      "background CPU preflight windows exceeded the idle threshold. The quiet-window retry uses the same limits."])
    retry_windows = evidence["rejected_qualification_windows"]
    if retry_windows:
        lines.extend(["", f"The retry recorded {len(retry_windows)} further windows above the idle threshold."])
    if timing:
        lines.extend(["", "## Isolated Java qualification", "",
                      "The decision timer starts after causal input preparation. The preparation measurement is reported separately.", "",
                      "| Arm | Decision p99 (ms) | Preparation p99 (ms) | Fallbacks | Background CPU p95 | Gate |",
                      "|---|---:|---:|---:|---:|---|"])
        for arm, row in timing["arms"].items():
            decision = row.get("latency_ms_p50_p95_p99", ["n/a"] * 3)[2]
            prepare = row.get("causal_preparation_ms_p50_p95_p99", ["n/a"] * 3)[2]
            fallbacks = sum(row.get("fallbacks", {}).values())
            load = row.get("background_cpu", {}).get("during", {}).get("percent_p50_p95")
            measured = f"{load[1]:.1f}%" if load else "n/a"
            lines.append(f"| {arm} | {decision} | {prepare} | {fallbacks}/{row['eligible_calls']} | {measured} | {row['gate_pass']} |")
    live = evidence["live_evaluation"]
    if live:
        lines.extend(["", "## Final paired live evaluation", "",
                      f"The official goal-difference gate {'passed' if live['live_win_gate'] else 'failed'} "
                      f"across {live['paired_exact_initial_kinematics']} verified physical starts.", "",
                      "| AC-Tactical policy | Goal difference vs pooled native (95% interval) | Shots vs pooled native |",
                      "|---|---:|---:|"])
        groups = {str(seed): live["policy_metrics"][f"pretrained_{seed}"] for seed in SEEDS}
        groups["Three-seed mean"] = live["seed_mean_metrics"]["pretrained"]
        for label, scores in groups.items():
            row = scores["goal_difference"]
            lo, hi = row["session_ci95"]
            lines.append(f"| {label} | {row['delta_vs_native']:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                         f"{scores['shots']['delta_vs_native']:+.3f} |")
        if not live["isolated_latency_gate"]:
            lines.extend(["", "The live cohort ran while isolated timing certification was pending. "
                          "Live inference telemetry is available per arm in the metrics file."])
        lines.extend(["", "The metrics file records the registered schedule and the source and protocol hashes for every session."])
    else:
        lines.extend(["", "The final live win gate remains open."])
    lines.extend(["", "## Reproduction", "",
                  "1. Run `python -m ssl_levjepa.attack_dagger audit` on the Issue #17 packed Round 3 corpus and "
                  "Issue #19 live evidence and `--traces` pointing to its live captures. Run `fit-reward` with "
                  "the Issue #19 action-conditioned encoder and sweep.",
                  "2. Run `attack_dagger pilot` with those fits and the same simulator overlay. A passing pilot "
                  "permits `attack_dagger dagger` to collect Round 4.",
                  "   The matched-outcome follow-up uses `attack_slate study`, `attack_slate pilot`, and "
                  "`attack_slate dagger` with the archived full slates, original Stage 19C checkpoints, and fresh live starts.",
                  "   The fallback training-data experiment uses `attack_slate bounded-dagger` after reporting both pilots.",
                  "3. Use `train_play pack` with all four captures, then run `ac_tactical_stage1 --epochs 80` and "
                  "`tactical_play_sweep --attack-balanced` on the new corpus.",
                  "4. Run `tactical_live_eval --fresh --stage qualification` when the host is quiet. Run "
                  "`tactical_live_eval --fresh --stage live` for the independent paired comparison. Both phases use the same sweep."])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = assemble(args.run)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / f"{REPORT}.json", evidence)
    (args.output / f"{REPORT}.md").write_text(report(evidence), encoding="utf-8")


if __name__ == "__main__":
    main()
