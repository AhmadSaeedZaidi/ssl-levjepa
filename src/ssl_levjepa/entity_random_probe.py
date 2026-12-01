"""Diagnostic frozen probes for random Entity-JEPA initializations.

Use the unchanged entity_probe protocol and archive, on CPU alongside training.
These checkpoints have zero optimizer updates and are explicitly untrained.
They do not replace the registered pretrained-versus-kinematic Gate 1.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from .ac_ejepa import ARCHITECTURE_PRESETS, ActionFreeJEPA
from .entity_data import FEATURES
from .entity_probe import evaluate
from .experiment import checksum, snapshot_sources, write_json
from .train_entity import SEEDS


def run(source, baseline, output, seeds=SEEDS, *, preset="base"):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in SEEDS for seed in seeds):
        raise ValueError("Unique registered seeds required")
    torch.set_num_threads(2)
    architecture = ARCHITECTURE_PRESETS[preset]
    output.mkdir(parents=True, exist_ok=False)
    names = ("entity_random_probe.py", "entity_probe.py", "ac_ejepa.py", "entity_data.py",
             "train_entity.py", "state_pretraining.py", "outcome_training.py")
    hashes = snapshot_sources(output / "source", [Path(__file__).with_name(name) for name in names])
    write_json(output / "protocol.json", {
        "kind": "random_initialization_frozen_probe_diagnostic", "seeds": list(seeds),
        "device": "cpu", "torch_cpu_threads": torch.get_num_threads(), "optimizer_updates": 0,
        "preset": preset, "architecture": architecture,
        "source_index_sha256": checksum(source / "dataset_index.json"),
        "kinematic_checkpoint_sha256": checksum(baseline), "source_sha256": hashes,
        "selection": "All fixed seeds reported; train/validation only. No new gate or model selection."})
    measurements = {}
    for seed in seeds:
        directory = output / f"seed_{seed}"
        directory.mkdir()
        torch.manual_seed(seed)
        model = ActionFreeJEPA(len(FEATURES), **architecture)
        checkpoint = directory / "initialization.pt"
        with checkpoint.open("xb") as stream:
            torch.save({"model": model.state_dict(), "seed": seed, "features": FEATURES,
                        "epoch": 0, "optimizer_updates": 0, "trained": False,
                        "kind": "random_initialization", "architecture": architecture}, stream)
        del model
        measurements[str(seed)] = evaluate(source, checkpoint, baseline, directory / "probe", device="cpu")
        write_json(output / "completed_metrics.json", measurements)
        print(json.dumps({"seed": seed, "metrics": measurements[str(seed)]}), flush=True)
    return measurements


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--preset", choices=ARCHITECTURE_PRESETS, default="base")
    args = parser.parse_args()
    run(args.source, args.baseline, args.output, args.seeds, preset=args.preset)
