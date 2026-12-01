"""Run one-factor offline ablations on the unchanged issue #9 corpus."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from .ac_ejepa import ARCHITECTURE_PRESETS
from .experiment import checksum, write_json
from .support_corpus import verify
from .support_grounding import diagnose
from .train_entity import SEEDS
from .train_support import load_scorer, run as train


FACTORS = {"cf_difference": {"cf_diff_weight": 1.}, "tactical_geometry": {"tactical_features": True},
           "encoder_unfreeze": {"encoder_lr_scale": .05}}
THRESHOLDS = {"defender_disp_m": .65, "lane_open_delta_m": .65, "composite": .58, "same_pos_shot": .58}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gates(pretrained, random):
    # "Clear" means a positive paired 95% lower bound against both perturbations.
    grounded = all(gap["layout_ci95"] is not None and gap["layout_ci95"][0] > 0
                   for case in pretrained["gt_zero_gap"].values() for gap in case.values())
    scores = pretrained["pairwise_concordance"]
    controls = random["pairwise_concordance"]
    targets = {name: scores[name]["score"] is not None and scores[name]["score"] >= threshold
               for name, threshold in THRESHOLDS.items()}
    beats_random = all(scores[name]["score"] is not None and controls[name]["score"] is not None
                       and scores[name]["score"] > controls[name]["score"] for name in THRESHOLDS)
    return {"gate_11a": grounded, "gate_11b": all(targets.values()) and beats_random,
            "target_thresholds_pass": targets, "beats_random_all_targets": beats_random}


def run(root, stage1, baseline, output):
    if output.exists():
        raise FileExistsError(output)
    previous = read(baseline)
    manifest_sha = checksum(root / "manifest.json")
    if previous["corpus_manifest_sha256"] != manifest_sha:
        raise ValueError("Baseline and ablations require an identical corpus")
    verification = verify(root, split_allowlist=("train", "val"))
    if (not verification["pairing_qualified"]
            or [verification["splits"][split]["retained"] for split in ("train", "val")] != [1231, 306]):
        raise ValueError("The original 1,231 train and 306 validation layouts are required")
    manifest = read(root / "manifest.json")
    val = [shard for shard in manifest["shards"] if shard["split"] == "val"]
    output.mkdir()
    write_json(output / "protocol.json", {"factors": FACTORS, "thresholds": THRESHOLDS, "seeds": SEEDS,
                                        "epochs": 8, "batch_size": 16,
                                        "corpus_manifest_sha256": manifest_sha,
                                        "baseline_sha256": checksum(baseline),
                                        "grounding_criterion": "Positive paired 95% lower bounds versus both perturbations for latent and value delta error."})
    torch.set_num_threads(2)
    results = {}
    for factor, options in FACTORS.items():
        rows = {}
        tactical = options.get("tactical_features", False)
        for seed in SEEDS:
            seed_results = {}
            arms = ("pretrained", "random_encoder", "raw_state") if tactical else ("pretrained", "random_encoder")
            for arm in arms:
                name = f"{arm}_{seed}"
                destination = output / f"{factor}_{name}"
                checkpoint = stage1 / f"seed_{seed}/training/epoch_060.pt" if arm == "pretrained" else None
                validation = train(root, destination, arm, seed, checkpoint, preset="compact", **options)
                model = load_scorer("random_encoder" if arm == "pretrained" else arm, seed,
                                    architecture=ARCHITECTURE_PRESETS["compact"], tactical_features=tactical)
                saved = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(saved["model"], strict=True)
                metrics = diagnose(model.cuda(), root, val, torch.device("cuda"), tactical_features=tactical)
                archived = previous["runs"][name]
                if metrics["layout_ids"] != archived["layout_ids"]:
                    raise ValueError("Validation layout order differs from the baseline")
                seed_results[arm] = {**metrics, "checkpoint_sha256": validation["checkpoint_sha256"],
                                     "validation_policy": validation["gate"],
                                     "validation_predictions_sha256": checksum(destination / "predictions_val.npz")}
                print(f"Verified {factor} {name}", flush=True)
            if not tactical:
                seed_results["raw_state"] = {**previous["runs"][f"raw_state_{seed}"],
                                             "scope": "Unchanged archived raw-state control (no latent encoder)"}
            seed_results["gates"] = gates(seed_results["pretrained"], seed_results["random_encoder"])
            rows[str(seed)] = seed_results
        results[factor] = {"by_seed": rows, "live_unlocked": all(row["gates"][key]
                            for row in rows.values() for key in ("gate_11a", "gate_11b"))}
        write_json(output / "partial_results.json", results)
    write_json(output / "results.json", {"factors": results,
               "live_unlocked": any(value["live_unlocked"] for value in results.values()),
               "protocol_sha256": checksum(output / "protocol.json")})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("data", "stage1", "baseline", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.stage1, args.baseline, args.output)
