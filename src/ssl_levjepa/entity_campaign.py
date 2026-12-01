"""Run the registered Stage-1 seeds and certify their common validation gate."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from .experiment import checksum, snapshot_sources, write_json
from .train_entity import SEEDS


MAX_VRAM_BYTES = 10_000_000_000


def seed_gate(metrics):
    latent = metrics["context_ball_latent"]
    rank_fraction = latent["effective_rank"] / latent["width"]
    ball_rmse = metrics["forecast_ball_1s_rmse_m"]
    probes = metrics["frozen_probes"]
    new, old = probes["entity"], probes["kinematic"]
    shot_change = new["shot"]["log_loss"] - old["shot"]["log_loss"]
    lane_change = new["lane_rmse_m"] - old["lane_rmse_m"]
    values = (rank_fraction, ball_rmse, latent["min_dim_std"], shot_change, lane_change)
    if not np.isfinite(values).all():
        raise ValueError("A registered gate measurement is nonfinite")
    checks = {"minimum_dim_std": latent["min_dim_std"] > .8, "effective_rank_fraction": rank_fraction > .8,
              "ball_1s_rmse": 0 <= ball_rmse <= .85, "shot_log_loss_improved": shot_change < 0,
              "lane_rmse_improved": lane_change < 0, "full_probe": metrics["diagnostic_shard_limit"] is None}
    return {"seed": metrics["seed"], "pass": all(checks.values()), "checks": checks,
            "rank_fraction": rank_fraction, "min_dim_std": latent["min_dim_std"], "ball_1s_rmse_m": ball_rmse,
            "shot_log_loss_change": shot_change, "lane_rmse_change_m": lane_change}


def read(path):
    return json.loads(path.read_text())


def passed_test_count(path):
    """Require a completed successful unittest run, rather than just a log file."""
    if not path.is_file():
        raise ValueError("Completed passing unit-test evidence is required")
    raw = path.read_bytes()
    # Windows PowerShell 5 redirects native output as UTF-16; Python logs use UTF-8.
    contents = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    counts = re.findall(r"(?m)^Ran ([1-9][0-9]*) tests? in .+$", contents)
    if len(counts) != 1 or contents.rstrip().splitlines()[-1] != "OK":
        raise ValueError("Completed passing unit-test evidence is required")
    return int(counts[0])


def collect_gate(output):
    rows, cohort = {}, None
    campaign = read(output / "protocol.json")
    for seed in SEEDS:
        train = output / f"seed_{seed}" / "training"
        probe = output / f"seed_{seed}" / "probe"
        result, config = read(train / "training_result.json"), read(train / "protocol.json")
        metrics = read(probe / "metrics.json")
        epoch_rows = read(train / "epochs.json")
        checkpoint = train / result["final_checkpoint"]
        evidence = (metrics["source_index_sha256"], metrics["kinematic_checkpoint_sha256"], metrics["train_windows"],
                    metrics["validation_windows"], config["data_verification"]["manifest_sha256"])
        if (config["seed"] != seed or metrics["seed"] != seed or result["checkpoint_sha256"] != checksum(checkpoint)
                or metrics["checkpoint_sha256"] != result["checkpoint_sha256"] or config["smoke"]
                or not config["amp_bf16"] or config["compile_backend"] != campaign["compile_backend"]
                or len(epoch_rows) != config["epochs"] or not (probe / "predictions.npz").is_file()
                or evidence[0] != campaign["probe_index_sha256"] or evidence[1] != campaign["kinematic_checkpoint_sha256"]
                or evidence[4] != campaign["data_manifest_sha256"]):
            raise ValueError(f"Training and validation evidence differ for seed {seed}")
        if cohort is not None and evidence != cohort:
            raise ValueError("The three seeds must use identical data and kinematic controls")
        cohort = evidence
        row = seed_gate(metrics)
        peak = max(entry["peak_reserved_vram_bytes"] for entry in epoch_rows)
        row["checks"]["peak_vram"] = 0 < peak < MAX_VRAM_BYTES
        row["pass"] = all(row["checks"].values())
        row.update(peak_reserved_vram_bytes=peak, training_wall_seconds=result["wall_seconds"],
                   training_checkpoint_sha256=result["checkpoint_sha256"], probe_metrics_sha256=checksum(probe / "metrics.json"))
        rows[str(seed)] = row
    report = {"gate1_pass": all(row["pass"] for row in rows.values()), "seeds": rows,
              "criteria": {"minimum_dim_std_exclusive": .8, "effective_rank_over_width_exclusive": .8,
                           "ball_1s_rmse_m_max": .85, "same_cohort_shot_log_loss_and_lane_rmse": "strictly lower"}}
    write_json(output / "gate1.json", report)
    return report


def logged(module, args, log):
    with log.open("xb") as stream:
        subprocess.run([sys.executable, "-m", module, *map(str, args)], stdout=stream, stderr=subprocess.STDOUT, check=True)


def run(data, source, baseline, output, gate0, smoke, *, batch_size=24, epochs=12, windows=8):
    phase0 = read(gate0 / "phase_zero_metrics.json")
    smoke_config, smoke_result = read(smoke / "protocol.json"), read(smoke / "training_result.json")
    smoke_epochs = read(smoke / "epochs.json")
    source_sha = checksum(source / "dataset_index.json")
    packed = read(data / "manifest.json")
    if not phase0["simulator_checks_pass"]:
        raise ValueError("Completed Phase-0 simulator and test evidence is required")
    test_count = passed_test_count(gate0 / "unit_tests.log")
    if (not smoke_config["smoke"] or not smoke_config["amp_bf16"] or not smoke_config["compile_backend"]
            or len(smoke_epochs) != 2 or smoke_result["wall_seconds"] > 120
            or max(epoch["peak_reserved_vram_bytes"] for epoch in smoke_epochs) >= MAX_VRAM_BYTES
            or smoke_result["checkpoint_sha256"] != checksum(smoke / smoke_result["final_checkpoint"])):
        raise ValueError("A qualified two-epoch RTX 3060 smoke run is required")
    if batch_size != smoke_config["batch_size"]:
        raise ValueError("Full Stage-1 run must use the verified smoke batch size")
    if packed["source_index_sha256"] != source_sha or not packed["complete_simulator_corpus"]:
        raise ValueError("Training and frozen probes require the same complete simulator archive")
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__).with_name(name) for name in ("entity_campaign.py", "entity_probe.py",
               "train_entity.py", "entity_data.py", "ac_ejepa.py", "experiment.py", "layout.py",
               "outcome_training.py", "state_pretraining.py")]
    source_hashes = snapshot_sources(output / "source", sources)
    write_json(output / "protocol.json", {"seeds": SEEDS, "epochs": epochs, "batch_size": batch_size,
                "windows": windows, "compile_backend": smoke_config["compile_backend"],
                "data_manifest_sha256": checksum(data / "manifest.json"), "probe_index_sha256": source_sha,
                "kinematic_checkpoint_sha256": checksum(baseline), "gate0_sha256": checksum(gate0 / "phase_zero_metrics.json"),
                "unit_test_count": test_count, "unit_test_log_sha256": checksum(gate0 / "unit_tests.log"),
                "source_sha256": source_hashes,
                "smoke_checkpoint_sha256": smoke_result["checkpoint_sha256"]})
    for seed in SEEDS:
        directory = output / f"seed_{seed}"
        directory.mkdir()
        training = directory / "training"
        logged("ssl_levjepa.train_entity", ["--data", data, "--output", training, "--seed", seed,
               "--batch-size", batch_size, "--epochs", epochs, "--windows", windows,
               "--compile-backend", smoke_config["compile_backend"]], directory / "training.log")
        result = read(training / "training_result.json")
        logged("ssl_levjepa.entity_probe", ["--source", source, "--checkpoint", training / result["final_checkpoint"],
               "--kinematic-checkpoint", baseline, "--output", directory / "probe"], directory / "probe.log")
    return collect_gate(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gate0", required=True, type=Path)
    parser.add_argument("--smoke", required=True, type=Path)
    args = parser.parse_args()
    print(run(args.data, args.source, args.baseline, args.output, args.gate0, args.smoke))
