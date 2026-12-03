"""Train the behavior policies, sweep conservative weights, and select by held-out FQE."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from .entity_data import PLAY_FEATURES
from .experiment import checksum, write_json
from .export_play import export
from .play_fqe import FittedQ, FQE_GAMMA, FQE_ITERATIONS, FQE_RIDGE, MARGINS, evaluate
from .play_learning import PlayValue
from .train_entity import SEEDS
from .train_play import ARMS, BOOTSTRAP_MARGIN, load, load_paired_supervision, run


ALPHAS = (0., .1, .3, 1.)


def selection(candidates):
    """Choose a nonzero-CQL deployment. Alpha zero remains a matched offline ablation."""
    return max((row for row in candidates if row["alpha_cql"] > 0.),
               key=lambda row: (row["fqe_initial_value"], -row["best_validation_td"], row["margin"], -row["alpha_cql"]))


def publication(checkpoint, examples, folder):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    verify_path = folder / "export.json"
    if verify_path.exists():
        report = json.loads(verify_path.read_text(encoding="utf-8"))
    else:
        model = PlayValue.from_checkpoint(saved)
        report = export(model, examples, folder, calls=300)
        report["checkpoint_sha256"] = checksum(checkpoint)
        write_json(verify_path, report)
    if (not report["parity_pass"] or report["checkpoint_sha256"] != checksum(checkpoint)
            or report["model_sha256"] != checksum(folder / "play_selector.onnx")):
        raise ValueError("Selected checkpoint export does not meet the portable parity gate")
    return report


def campaign(data, output, stage1, phase, epochs, decision_boundary=False, raw_skip=False, paired_supervision=None,
             hysteresis_bootstrap=False):
    if not 60 <= epochs <= 100:
        raise ValueError("The full Conservative TD-JEPA schedule is 60–100 epochs")
    if (decision_boundary or raw_skip) and (phase != "final" or decision_boundary and raw_skip):
        raise ValueError("Choose one ablation on the final fixed training corpus")
    if paired_supervision is not None and not raw_skip:
        raise ValueError("Paired supervision extends the matched raw-state plus frozen-encoder comparison")
    if hysteresis_bootstrap and (not raw_skip or paired_supervision is not None):
        raise ValueError("The hysteresis bootstrap ablation uses the raw-state comparison alone")
    metadata = json.loads((stage1 / "gate_17a.json").read_text(encoding="utf-8"))
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_rounds = list(range(1, 4 if phase == "final" else int(phase) + 1))
    if manifest["schema"] != "play-transitions-v2" or sorted({row["round"] for row in manifest["shards"]}) != expected_rounds:
        raise ValueError("The sweep needs every registered cumulative sticky round")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load(data, device)
    paired = load_paired_supervision(paired_supervision, device) if paired_supervision is not None else None
    nuisance = FittedQ(splits["train"], splits["validation"])
    examples = []
    for entry in manifest["shards"]:
        if entry["split"] == "validation" and entry["round"] == 1:
            with np.load(data / entry["file"], allow_pickle=False) as source:
                for tick in (0, 15, 30):
                    examples.append(tuple(torch.from_numpy(source[key][0, tick:tick + 1])
                                          for key in ("history", "valid", "legal")))
    schedule = [(arm, seed) for seed in SEEDS for arm in ARMS] if phase == "final" else [("pretrained", SEEDS[0])]
    alphas = (.1,) if decision_boundary or raw_skip else (ALPHAS if phase == "final" else (.3,))
    ledger = {}
    for arm, seed in schedule:
        use_skip = raw_skip and arm != "raw_state"
        initializer = stage1 / f"seed_{seed}/epoch_{metadata['epochs']:03}.pt" if arm == "pretrained" else None
        stage_hash = checksum(initializer) if initializer is not None else None
        if initializer is not None:
            saved = torch.load(initializer, weights_only=True, map_location="cpu")
            if tuple(saved["features"]) != PLAY_FEATURES or stage_hash != metadata["seeds"][str(seed)]["checkpoint_sha256"]:
                raise ValueError("The conservative play run needs the verified multi-arena Stage-1 checkpoint")
        name = f"{arm}_{seed}"
        candidates = []
        for alpha in alphas:
            key = f"{name}_cql_{alpha}"
            folder = output / "candidates" / key
            checkpoint = folder / "best.pt"
            summary = folder / "training.json"
            trained = (json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else
                       run(data, folder, arm, seed, initializer, epochs=epochs, batch_size=256,
                           alpha_cql=alpha, splits=splits, resume=True, decision_boundary=decision_boundary,
                           raw_skip=use_skip, paired_supervision=paired, hysteresis_bootstrap=hysteresis_bootstrap))
            if (trained["manifest_sha256"] != checksum(manifest_path) or trained["checkpoint_sha256"] != checksum(checkpoint)
                    or trained["alpha_cql"] != alpha or trained["epochs"] != epochs or trained["arm"] != arm or trained["seed"] != seed
                    or trained["stage1_sha256"] != stage_hash
                    or trained.get("training_target") != ("next_free_choice" if decision_boundary else None)
                    or trained.get("representation") != ("raw_plus_frozen_entity" if use_skip else None)
                    or trained.get("paired_supervision") != (paired["protocol"] if paired is not None else None)
                    or trained.get("bootstrap_margin") != (BOOTSTRAP_MARGIN if hysteresis_bootstrap else None)):
                raise ValueError("Candidate checkpoint differs from the registered comparison")
            fqe_path = folder / "fqe.json"
            if fqe_path.exists():
                record = json.loads(fqe_path.read_text(encoding="utf-8"))
                if record["checkpoint_sha256"] != checksum(checkpoint):
                    raise ValueError("Cached FQE refers to a different checkpoint")
            else:
                record = {"checkpoint_sha256": checksum(checkpoint),
                          "margin_evaluation": evaluate(checkpoint, splits["train"], splits["validation"], nuisance)}
                write_json(fqe_path, record)
            candidates.extend({"candidate": key, **trained, **row} for row in record["margin_evaluation"])
            print(f"Verified conservative sweep candidate {key}", flush=True)
        chosen = selection(candidates)
        exported = publication(output / "candidates" / chosen["candidate"] / "best.pt", examples, output / "exports" / name)
        ledger[name] = {"selected": chosen, "validation_sweep": candidates, "export": exported}
        write_json(output / "partial_results.json", ledger)
    gates = {}
    if phase == "final":
        for seed in SEEDS:
            selected = {arm: ledger[f"{arm}_{seed}"]["selected"] for arm in ARMS}
            gates[str(seed)] = {control: {"lower_td": selected["pretrained"]["best_validation_td"] < selected[control]["best_validation_td"],
                                         "higher_fqe": selected["pretrained"]["fqe_initial_value"] > selected[control]["fqe_initial_value"]}
                                for control in ARMS[1:]}
    result = {"phase": phase, "members": ledger, "manifest_sha256": checksum(manifest_path), "gate_17b": gates,
              "pass": all(value for comparisons in gates.values() for pair in comparisons.values() for value in pair.values()) if gates else None,
              "fqe": {"ridge": FQE_RIDGE, "step_discount": FQE_GAMMA, "iterations": FQE_ITERATIONS, "margins": MARGINS,
                      "selection": "Highest held-out FQE among nonzero CQL candidates; then lowest validation TD loss"}}
    if decision_boundary:
        result["comparison"] = "decision_boundary_fixed_alpha"
    if raw_skip:
        result["comparison"] = "raw_plus_frozen_entity_fixed_alpha"
    if paired is not None:
        result["comparison"] = "paired_replay_fixed_alpha"
    if hysteresis_bootstrap:
        result["comparison"] = "hysteresis_bootstrap_fixed_alpha"
    write_json(output / "results.json", result)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("data", "output", "stage1"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--phase", choices=("1", "2", "final"), required=True)
    parser.add_argument("--epochs", type=int, required=True)
    ablations = parser.add_mutually_exclusive_group()
    ablations.add_argument("--decision-boundary", action="store_true",
                           help="Use the next free choice for training with fixed CQL alpha 0.1 and original validation")
    ablations.add_argument("--raw-skip", action="store_true",
                           help="Use raw state plus frozen encoder features with fixed CQL alpha 0.1")
    parser.add_argument("--paired-supervision", type=Path,
                        help="Add training-only paired play advantages to the raw-state comparison")
    parser.add_argument("--hysteresis-bootstrap", action="store_true",
                        help="Use the fixed native-advantage margin on training bootstrap actions")
    campaign(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
