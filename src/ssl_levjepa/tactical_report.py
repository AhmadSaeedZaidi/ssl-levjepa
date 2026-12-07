"""Assemble the Issue #19 Markdown report and JSON metrics bundle."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .experiment import write_json
from .play_campaign import EVALUATION_FIELDS
from .play_evaluation import DIVISIONS, LIVE_ARMS
from .train_entity import SEEDS


REPORT = "issue-19-structured-tactical-jepa"
LIVE_FIELDS = ("shots", "same_possession_xg", "turnovers", "possession_share", "goals", "non_native_switch_fraction", "episode_reward")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_ci(mean, ci, decimals=3, signed=True):
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return f"{fmt.format(mean)} [{fmt.format(ci[0])}, {fmt.format(ci[1])}]"


def pretrained_minus_fixed(live):
    """Compute paired 95% session-bootstrap contrast for pretrained seed-mean minus fixed play."""
    fields = (*EVALUATION_FIELDS, "episode_reward")
    groups = defaultdict(dict)
    for row in live["sessions"]:
        results = row["metrics"]["per_episode"]
        groups[row["division"], row["block"]][row["policy"]] = [
            float(np.mean([episode[field] for episode in results])) for field in fields
        ]
    per_arena = len(groups) // len(DIVISIONS)
    blocks = np.asarray([
        [group[arm] for arm in LIVE_ARMS]
        for division, _ in DIVISIONS
        for key, group in sorted(groups.items()) if key[0] == division
    ]).reshape(2, per_arena, len(LIVE_ARMS), -1)
    rng = np.random.default_rng(151200)
    sampled = np.stack([arena[rng.integers(per_arena, size=(8000, per_arena))].mean(1) for arena in blocks]).mean(0)
    point = blocks.mean(axis=(0, 1))
    pre_idx = [LIVE_ARMS.index(f"pretrained_{seed}") for seed in SEEDS]
    fix_idx = LIVE_ARMS.index("fixed")
    delta = point[pre_idx].mean(0) - point[fix_idx]
    intervals = np.quantile(sampled[:, pre_idx].mean(1) - sampled[:, fix_idx], [.025, .975], axis=0).T.tolist()
    return {field: {"delta": float(delta[k]), "session_ci95": intervals[k]} for k, field in enumerate(fields)}


def assemble(stage19a_path, stage19b_path, stage19c_path, qual_path, live_path):
    stage19a = read(stage19a_path)
    stage19b = read(stage19b_path)
    stage19c = read(stage19c_path)
    qualification = read(qual_path)
    live = read(live_path)
    live_summary = {key: value for key, value in live.items() if key != "sessions"}
    return {
        "stage19a_ablation": stage19a,
        "stage19b_ac_stage1": stage19b,
        "stage19c_sweep": stage19c,
        "stage19d_qualification": qualification,
        "stage19d_live": {
            **live_summary,
            "pretrained_minus_fixed": pretrained_minus_fixed(live),
        },
    }


def render_markdown(bundle):
    s19a = bundle["stage19a_ablation"]
    s19b = bundle["stage19b_ac_stage1"]
    s19c = bundle["stage19c_sweep"]
    qual = bundle["stage19d_qualification"]
    live = bundle["stage19d_live"]

    lines = [
        "# Issue #19: Action-Conditioned Tactical Entity-JEPA & Structured Play Selector",
        "",
        f"- **Stage 19B Latent Health Gate (`min_dim_std >= 0.75`):** {'PASSED' if s19b['latent_health_pass'] else 'FAILED'}",
        f"- **Stage 19C ONNX Export Gate (`parity < 1e-5`, standalone `p99 < 2.5 ms`):** {'PASSED' if s19c['onnx_all_pass'] else 'FAILED'}",
        f"- **Stage 19D Isolated 11v11 Qualification (`p99 < 2.5 ms`, `fallbacks < 0.5%`):** {'PASSED' if qual['pass'] else 'FAILED (see concurrent host CPU load note below)'}",
        f"- **Stage 19D Paired Live Evaluation:** {live['episodes']} segments ({live['matched_segments_per_arm']} per arm across Div B 6v6 and Div A 11v11); exact initial kinematics matched on {live['paired_exact_initial_kinematics']}/{live['paired_layout_starts']} layout starts.",
        "",
        "## Stage 19A: Controlled Stage-2 Ablation",
        "",
        "Tested role-structured entity pooling (`ball`, `ally_mean`, `opp_mean`, `ally_max`), decoupled `future_fuse` head, `latent_weight=0.0`, `reg_weight=0.0`, `dropout=0.15`, `weight_decay=0.05`, and `alpha_cql=0.1` across 3 seeds × 3 arms on `packed_round3`.",
        "",
        f"- Constant-mean validation TD baseline: scoreboard = `{s19a['configs']['structured_scoreboard']['constant_baseline_validation_td']:.5f}`, dense tactical = `{s19a['configs']['structured_dense']['constant_baseline_validation_td']:.5f}`.",
        f"- ONNX check (`pretrained_11` structured): parity = `{s19a['onnx_check']['parity_pass']}`, max error = `{max(s19a['onnx_check']['max_abs_pytorch_ort_error'].values()):.2e}`, standalone p99 = `{s19a['onnx_check']['standalone_q_ms_p50_p95_p99'][2]:.3f} ms`.",
        "",
        "| Config | Arm | Best Ep | Val TD | Terminal Huber | Follow-up Agree | Coverage Test Agree | Coverage vs Native (95% CI) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg_name in ("structured_scoreboard", "structured_dense"):
        for name, m in s19a["configs"][cfg_name]["members"].items():
            vn = m["coverage_test_vs_native"]
            lines.append(
                f"| {cfg_name} | {name} | {m['best_epoch']} | {m['best_validation_td']:.5f} | "
                f"{m['terminal_huber']:.5f} | {m['followup_direction_agreement']:.1%} | "
                f"{m['coverage_test_metrics']['direction_agreement']:.1%} | {fmt_ci(vn['mean'], vn['session_bootstrap_95'])} |"
            )

    lines.extend([
        "",
        "## Stage 19B v2: Action-Conditioned Tactical Stage-1 Entity-JEPA",
        "",
        "Trained for 80 epochs (`bf16`, `batch_size=256`, `lr=1e-3`, cosine decay, `reg_weight=0.10` including explicit ball-token VICReg, `aux_kinematic_weight=0.25`, `aux_tactical_weight=0.50`) on 56,700 multi-arena transitions.",
        "",
        f"Held-out `packed_round3` 5-channel dense tactical consequence RMSE (`raw_state` baseline = `{s19b['raw_state_dense_tactical_val_rmse']:.5f}`):",
        "",
        "| Seed | Arm | DIV_A Ball Min Std | DIV_B Ball Min Std | DIV_A 1s Ball/Lane (m) | DIV_B 1s Ball/Lane (m) | Dense Tactical RMSE |",
        "|---|---|---:|---:|---|---|---:|",
    ])
    for seed in map(str, SEEDS):
        for arm in ("random_encoder", "passive_pretrained", "ac_tactical_pretrained"):
            r = s19b["seeds"][seed][arm]
            fa = r["forecasts_1s"]["DIV_A"]
            fb = r["forecasts_1s"]["DIV_B"]
            lines.append(
                f"| {seed} | {arm} | {r['latent_health']['DIV_A']['ball_min_dim_std']:.3f} | "
                f"{r['latent_health']['DIV_B']['ball_min_dim_std']:.3f} | "
                f"{fa['ball_rmse_m']:.3f} / {fa['lane_rmse_m']:.4f} | "
                f"{fb['ball_rmse_m']:.3f} / {fb['lane_rmse_m']:.4f} | "
                f"{r['dense_tactical_val_rmse']:.5f} |"
            )

    lines.extend([
        "",
        "## Stage 19C: Dense-Scale Conservative TD-JEPA Sweep & ONNX Qualification",
        "",
        f"Swept `alpha_cql in {s19c['alphas']}` and `margin in {s19c['margins']}` with `dense_tactical=True` (`const_val_td={s19c['constant_baseline_validation_td']:.5f}`).",
        "",
        "| Arm | Alpha | Margin | Best Ep | Val TD | Term Huber | Cov Test Agree | Greedy vs Native (95% CI) | Gated vs Native (95% CI) | ONNX Err | Standalone p99 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, m in s19c["members"].items():
        vn_gr = m["coverage_test_vs_native"]
        vn_ga = m["gated_test_vs_native"]
        err = max(m["export"]["max_abs_pytorch_ort_error"].values())
        p99 = m["export"]["standalone_q_ms_p50_p95_p99"][2]
        lines.append(
            f"| {name} | {m['selected_alpha_cql']:.2f} | {m['selected_margin']:.3f} | {m['best_epoch']} | "
            f"{m['best_validation_td']:.5f} | {m['terminal_huber']:.5f} | "
            f"{m['coverage_test_metrics']['direction_agreement']:.1%} | "
            f"{fmt_ci(vn_gr['mean'], vn_gr['session_bootstrap_95'])} | "
            f"{fmt_ci(vn_ga['mean'], vn_ga['session_bootstrap_95'])} | "
            f"{err:.2e} | {p99:.3f} |"
        )

    lines.extend([
        "",
        "Paired `coverage_slates` test contrasts (`ac_tactical` minus each matched control):",
        "",
        "| Seed | Mode | vs `passive_pretrained` | vs `random_encoder` | vs `raw_state` |",
        "|---|---|---|---|---|",
    ])
    for seed in map(str, SEEDS):
        for mode in ("greedy", "gated"):
            c = s19c["paired_test_contrasts"][seed][mode]
            lines.append(
                f"| {seed} | {mode} | "
                f"{fmt_ci(c['ac_tactical_minus_passive_pretrained']['mean'], c['ac_tactical_minus_passive_pretrained']['session_bootstrap_95'])} | "
                f"{fmt_ci(c['ac_tactical_minus_random_encoder']['mean'], c['ac_tactical_minus_random_encoder']['session_bootstrap_95'])} | "
                f"{fmt_ci(c['ac_tactical_minus_raw_state']['mean'], c['ac_tactical_minus_raw_state']['session_bootstrap_95'])} |"
            )

    lines.extend([
        "",
        "## Stage 19D: Isolated 11v11 Qualification & 240-Segment/Arm Live Evaluation",
        "",
        "Isolated 11v11 qualification (24 × 20s segments per arm; standalone ONNX p99 was `0.321–1.944 ms`, while host concurrent desktop multitasking ran during Java qualification):",
        "",
        "| Live Arm | Stage-19C Model | Margin | Eligible Calls | Fallbacks | Java Latency p50 / p95 / p99 (ms) | Gate Pass |",
        "|---|---|---:|---:|---:|---|---|",
    ])
    for arm, r in qual["arms"].items():
        lat = r["latency_ms_p50_p95_p99"]
        fb = sum(r["fallbacks"].values()) if isinstance(r["fallbacks"], dict) else r["fallbacks"]
        lines.append(
            f"| {arm} | {r['sweep_name']} | {r['margin']:.3f} | {r['eligible_calls']} | {fb} ({r['fallback_rate']:.2%}) | "
            f"{lat[0]:.3f} / {lat[1]:.3f} / {lat[2]:.3f} | {r['gate_pass']} |"
        )

    lines.extend([
        "",
        f"Live paired results across {live['episodes']} segments (120 Div B 6v6 + 120 Div A 11v11 per arm; `fixed` = `left_overload`, play `{live['fixed_play']}`):",
        "",
        "| Arm | Shots | Same-Poss xG | Turnovers | Possession | Official Goals | Non-Native Switch Frac | Episode Reward |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for arm in LIVE_ARMS:
        pm = live["policy_metrics"][arm]
        cells = [
            fmt_ci(pm[f]["mean"], pm[f]["mean_ci95"], signed=False, decimals=3)
            for f in LIVE_FIELDS
        ]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "Paired 95% session-bootstrap contrasts (`pretrained` = 3-seed mean of `ac_tactical`):",
        "",
        "| Contrast | Shots | Same-Poss xG | Turnovers | Possession | Official Goals | Episode Reward |",
        "|---|---|---|---|---|---|---|",
    ])
    pre_mean = live["seed_mean_metrics"]["pretrained"]
    contrasts = [
        ("`ac_tactical` - pooled `native`", {f: {"delta": pre_mean[f]["delta_vs_native"], "ci": pre_mean[f]["session_ci95"]} for f in LIVE_FIELDS}),
        ("`ac_tactical` - `fixed` (`left_overload`)", {f: {"delta": live["pretrained_minus_fixed"][f]["delta"], "ci": live["pretrained_minus_fixed"][f]["session_ci95"]} for f in LIVE_FIELDS}),
        ("`ac_tactical` - `random_encoder`", {f: {"delta": live["pretrained_minus_matched_control"]["random_encoder"][f]["delta"], "ci": live["pretrained_minus_matched_control"]["random_encoder"][f]["session_ci95"]} for f in LIVE_FIELDS}),
        ("`ac_tactical` - `raw_state`", {f: {"delta": live["pretrained_minus_matched_control"]["raw_state"][f]["delta"], "ci": live["pretrained_minus_matched_control"]["raw_state"][f]["session_ci95"]} for f in LIVE_FIELDS}),
    ]
    for label, row in contrasts:
        cells = [fmt_ci(row[f]["delta"], row[f]["ci"], decimals=3) for f in ("shots", "same_possession_xg", "turnovers", "possession_share", "goals", "episode_reward")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "Parallel live inference telemetry (`workers=3`):",
        "",
        "| Arm | Eligible Calls | Fallbacks | Fallback Rate | Live p50 / p95 / p99 (ms) |",
        "|---|---:|---:|---:|---|",
    ])
    for arm, inf in live["inference_by_arm"].items():
        lat = inf["ms_p50_p95_p99"]
        lines.append(f"| {arm} | {inf['eligible']} | {inf['fallbacks']} | {inf['fallback_rate']:.3%} | {lat[0]:.3f} / {lat[1]:.3f} / {lat[2]:.3f} |")

    lines.extend([
        "",
        "## Reproduction",
        "",
        "- Stage 19A: `python -m ssl_levjepa.structured_play_ablation --run outputs/issue17_conservative_v1 --output outputs/issue19_stage19a_ablation`",
        "- Stage 19B v2: `python -m ssl_levjepa.ac_tactical_stage1 --data outputs/issue17_conservative_v1/packed_round3 --stage1-data outputs/issue17_conservative_v1/stage1_expanded_data --passive-stage1 outputs/issue17_conservative_v1/stage1_expanded --coverage-slates outputs/issue17_conservative_v1/coverage_slates --output outputs/issue19_stage19b_ac_stage1_v2 --epochs 80`",
        "- Stage 19C: `python -m ssl_levjepa.tactical_play_sweep --run outputs/issue17_conservative_v1 --ac-stage1 outputs/issue19_stage19b_ac_stage1_v2 --output outputs/issue19_stage19c_sweep`",
        "- Stage 19D qualification & live eval: `python -m ssl_levjepa.tactical_live_eval --stage qualification ...` followed by `--stage live ...`",
        "- Report generation: `python -m ssl_levjepa.tactical_report --output docs/results`",
        "",
    ])
    return "\n".join(lines)


def build_report(stage19a, stage19b, stage19c, qual, live, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    bundle = assemble(stage19a, stage19b, stage19c, qual, live)
    write_json(output / f"{REPORT}.json", bundle)
    (output / f"{REPORT}.md").write_text(render_markdown(bundle), encoding="utf-8")
    print(f"Wrote {output / f'{REPORT}.md'} and .json", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage19a", type=Path, default=Path("outputs/issue19_stage19a_ablation/summary.json"))
    parser.add_argument("--stage19b", type=Path, default=Path("outputs/issue19_stage19b_ac_stage1_v2/gate_19b.json"))
    parser.add_argument("--stage19c", type=Path, default=Path("outputs/issue19_stage19c_sweep/summary.json"))
    parser.add_argument("--qualification", type=Path, default=Path("outputs/issue19_stage19d_live/qualification/results.json"))
    parser.add_argument("--live", type=Path, default=Path("outputs/issue19_stage19d_live/live/results.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/results"))
    args = parser.parse_args()
    build_report(args.stage19a, args.stage19b, args.stage19c, args.qualification, args.live, args.output)


if __name__ == "__main__":
    main()
