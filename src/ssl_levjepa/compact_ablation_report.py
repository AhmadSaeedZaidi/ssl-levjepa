"""Summarize Issue #7 measurements from completed simulator and probe artifacts."""
from argparse import ArgumentParser
import json
from pathlib import Path

from .experiment import checksum, write_json
from .train_entity import SEEDS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def throughput(epochs):
    return sum(row["train"]["windows"] for row in epochs) / sum(row["train"]["seconds"] for row in epochs)


def summarize_latency(run):
    path = run / "full_onnx_latency.json"
    latency = read(path)
    starts = latency["starts"]
    scheduled = latency["scheduled_starts"]
    if (latency["runtime"]["status"] != "completed" or scheduled != 200
            or sorted(row["layout_id"] for row in starts) != list(range(1604, 1804))):
        raise ValueError("Expected the complete registered 200-start live capture")
    eligible = sum(row["eligible"] for row in starts)
    deadlines = sum(row["eligible"] and row["status"] == "deadline" for row in starts)
    failed = sum(row["eligible"] and row["status"] not in {"override", "native_score"} for row in starts)
    p99 = (latency["p50_p95_p99"] or {}).get("latency_ms", [None])[-1]
    rate = failed / eligible if eligible else None
    return {"scheduled": scheduled, "eligible": eligible,
            "timed_counts": latency["timing_sample_counts"], "status_counts": latency["status_counts"],
            "p50_p95_p99_ms": latency["p50_p95_p99"], "model_sha256": latency["model"]["sha256"],
            "source_report_sha256": checksum(path), "wall_seconds": latency["runtime"]["wall_seconds"],
            "eligible_non_scoring_fallbacks": failed, "fallback_rate_per_eligible_start": rate,
            "deadline_fallbacks": deadlines, "deadline_rate_per_eligible_start": deadlines / eligible if eligible else None,
            "gate_pass": p99 is not None and rate is not None and rate < .005 and p99 < 3.5,
            "target_p99_below_2_5ms": p99 is not None and p99 < 2.5,
            "zero_deadline_target": eligible > 0 and deadlines == 0,
            "scope": "Warm development capture with compact random weights and full Java execution timing"}


def summarize(artifacts, replication=None):
    coverage = read(artifacts / "issue7_archived_subset_audit.json")
    subset = read(artifacts / "issue7_legal_subset_pack_v1/verification.json")["splits"]["development"]
    backward_smoke = read(artifacts / "issue7_masked_stage2_backward_smoke.json")
    primary_capture = artifacts / "issue7_compact_live200_v2"
    latency = summarize_latency(primary_capture)
    second = None
    if replication is not None:
        original, repeated = (read(run / "protocol.json") for run in (primary_capture, replication))
        protocol_fields = ("source_sha256", "sumatra_pin", "start_generator", "min_legal", "layout_ids",
                           "full_onnx", "warm_deadline_worker", "warm_decision_path_during_halt",
                           "execution_contract", "synchronous_skills", "lockstep_warmup")
        if (any(original[key] != repeated[key] for key in protocol_fields)
                or latency["model_sha256"] != repeated["full_onnx"]["sha256"]):
            raise ValueError("Latency replication must use the original simulator and inference protocol")
        second = summarize_latency(replication)
    forecast = read(artifacts / "issue7_forecast_all_seeds_v1/report.json")
    controls = read(artifacts / "issue7_random_compact_v1/completed_metrics.json")
    old_ball = forecast["metrics"]["all"]["models"]["kinematic_checkpoint"]["xy_rmse_m"]
    legacy_base = {}
    for seed in SEEDS:
        root = artifacts / "stage1_three_seed_v3" / f"seed_{seed}"
        legacy_base[str(seed)] = {
            "probe": read(root / "probe/metrics.json"),
            "training_windows_per_second": throughput(read(root / "training/epochs.json")),
        }
    by_arm = {}
    for arm, weight in (("pure", 0.), ("aux", .25)):
        runs = {}
        for seed in SEEDS:
            root = artifacts / "issue7_compact_ablation_v1" / f"{arm}_{seed}"
            protocol = read(root / "training/protocol.json")
            epochs = read(root / "training/epochs.json")
            completion = read(root / "training/training_result.json")
            probe = read(root / "probe/metrics.json")
            probe_key = f"{arm}{seed}"
            if (len(epochs) != 12 or completion["steps"] != 3600 or protocol["seed"] != seed
                    or protocol["architecture"]["width"] != 96 or protocol["batch_size"] != 256
                    or protocol["preload"] is not True or protocol["aux_kinematic_weight"] != weight
                    or probe["checkpoint_sha256"] != completion["checkpoint_sha256"]
                    or checksum(root / "training" / completion["final_checkpoint"]) != completion["checkpoint_sha256"]
                    or checksum(root / "probe/metrics.json") != forecast["probe_provenance"][probe_key]["metrics_sha256"]):
                raise ValueError(f"Incomplete or mismatched artifacts for {arm} seed {seed}")
            entity, legacy = (probe["frozen_probes"][name] for name in ("entity", "kinematic"))
            random = controls[str(seed)]
            random_probe = random["frozen_probes"]["entity"]
            latent = probe["context_ball_latent"]
            ball = probe["forecast_ball_1s_rmse_m"]
            lane = entity["lane_rmse_m"]
            runs[str(seed)] = {
                "ball_rmse_m": ball, "lane_rmse_m": lane, "shot_log_loss": entity["shot"]["log_loss"],
                "min_dim_std": latent["min_dim_std"], "effective_rank_fraction": latent["effective_rank"] / latent["width"],
                "training_wall_seconds": completion["wall_seconds"],
                "training_windows_per_second": throughput(epochs),
                "throughput_ratio_vs_archived_base": throughput(epochs) / legacy_base[str(seed)]["training_windows_per_second"],
                "peak_reserved_vram_bytes": max(row["peak_reserved_vram_bytes"] for row in epochs),
                "checkpoint_sha256": completion["checkpoint_sha256"],
                "checks": {"ball_beats_random": ball < random["forecast_ball_1s_rmse_m"],
                           "lane_beats_random": lane < random_probe["lane_rmse_m"],
                           "minimum_std": latent["min_dim_std"] >= .75,
                           "ball_matches_kinematic": ball <= old_ball,
                           "lane_matches_kinematic": lane <= legacy["lane_rmse_m"]},
            }
        by_arm[arm] = {"aux_kinematic_weight": weight, "seeds": runs,
                       "pass": all(all(run["checks"].values()) for run in runs.values())}
    latency_gate = latency["gate_pass"]
    coverage_gate = subset["pairing_pass"] and not subset["legal_assignment_mismatches"] and all(
        coverage["by_family"][family]["subset_retained"] > coverage["by_family"][family]["k5_retained"]
        for family in ("wing_overload", "set_piece_direct"))
    ablation_gate = any(arm["pass"] for arm in by_arm.values())
    return {
        "gates": {"live_latency": latency_gate, "variable_legal_coverage": coverage_gate,
                  "compact_stage1": ablation_gate},
        "stage2_unlocked": bool(latency_gate and coverage_gate and ablation_gate),
        "compact_training": by_arm,
        "comparison": {"kinematic_checkpoint_ball_rmse_m": old_ball,
                       "kinematic_checkpoint_lane_rmse_m": probe["frozen_probes"]["kinematic"]["lane_rmse_m"],
                       "kinematic_checkpoint_shot_log_loss": probe["frozen_probes"]["kinematic"]["shot"]["log_loss"],
                       "random_compact": controls,
                       "archived_base": legacy_base,
                       "ball_forecast_by_motion_regime": forecast["metrics"]},
        "coverage": {"archived": coverage, "fresh_subset_smoke": subset, "masked_backward_smoke": backward_smoke},
        "latency": latency,
        "latency_replication_after_training": second,
        "notes": ["The representation gate is assessed on each seed against its matched random control and the prior kinematic checkpoint.",
                  "Latents are assessed using the registered minimum standard deviation. Effective rank is reported separately.",
                  "The live latency gate counts all eligible non-scoring fallbacks, including errors and busy workers."],
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latency-replication", type=Path, help="Optional second capture on the same schedule and model")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = summarize(args.artifacts, args.latency_replication)
    write_json(args.output, report)
    print(json.dumps({"gates": report["gates"], "stage2_unlocked": report["stage2_unlocked"]}))
