"""Verify and summarize the Issue #21 passivity and on-policy campaign artifacts."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from .attack_dagger import PILOT_ARMS, PILOT_BLOCKS, PILOT_SEGMENTS, pilot_advances, read
from .attack_slate import PILOT_ARMS as SLATE_PILOT_ARMS
from .experiment import checksum, write_json
from .train_entity import SEEDS


REPORT = "issue-21-attack-balanced-dagger"


def optional(root, path):
    file = root / path
    return read(file) if file.exists() else None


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
        episodes, transitions = Counter(), Counter()
        for shard in packed["shards"]:
            if shard["round"] == 4:
                episodes[shard["split"]] += shard["episodes"]
                transitions[shard["split"]] += shard["transitions"]
        dagger = {"schedule": plan_data, "packed_sha256": checksum(run / "packed_round4/manifest.json"),
                  "episodes": dict(episodes), "transitions": dict(transitions)}
    sweep = optional(run, "td_sweep/summary.json")
    if sweep and (not dagger or sweep["transition_manifest_sha256"] != dagger["packed_sha256"]):
        raise ValueError("The final selector sweep refers to another training corpus")
    qualification = optional(run, "qualification/results.json")
    if qualification and (not sweep or not qualification.get("fresh_cohort") or any(
            row["onnx_sha256"] != sweep["members"][row["sweep_name"]]["export"]["model_sha256"]
            for row in qualification["arms"].values())):
        raise ValueError("The isolated Java result refers to another selector sweep")
    live = optional(run, "live/results.json")
    if live and (not qualification or not qualification["pass"] or live["matched_segments_per_arm"] != 240
                 or live["episodes"] != 2880 or live["paired_exact_initial_kinematics"] != 240):
        raise ValueError("Final live evidence lacks the qualified sweep and full paired cohort")
    return {"passivity_audit": audit, "reward_fits": fits, "reward_pilot": pilot, "round4": dagger,
            "action_conditioned_stage1": optional(run, "ac_stage1/gate_19b.json"), "td_sweep": sweep,
            "isolated_qualification": qualification, "live_evaluation": live,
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
            lines.append(f"- {split.capitalize()} added {count:,} episodes and {dagger['transitions'][split]:,} transitions.")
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
    if timing:
        lines.extend(["", "## Isolated Java qualification", "",
                      "The decision timer starts after causal input preparation. The preparation measurement is reported separately.", "",
                      "| Arm | Decision p99 (ms) | Preparation p99 (ms) | Fallbacks | Gate |",
                      "|---|---:|---:|---:|---|"])
        for arm, row in timing["arms"].items():
            decision = row.get("latency_ms_p50_p95_p99", ["n/a"] * 3)[2]
            prepare = row.get("causal_preparation_ms_p50_p95_p99", ["n/a"] * 3)[2]
            fallbacks = sum(row.get("fallbacks", {}).values())
            lines.append(f"| {arm} | {decision} | {prepare} | {fallbacks}/{row['eligible_calls']} | {row['gate_pass']} |")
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
                  "4. Run `tactical_live_eval --fresh --stage qualification` and, after qualification, "
                  "`tactical_live_eval --fresh --stage live`. Save each phase in the Issue #21 run directory."])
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
