"""Train and export issue #9 Stage-2 policies after both input gates pass."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .export_support import run as export
from .support_controls import select_corpus
from .train_entity import SEEDS
from .train_support import run as train


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(stage1, collection, output):
    gate = read(stage1 / "gate1.json")
    corpus = collection / "packed"
    qualification = read(collection / "qualification.json")
    if not gate["gate1_pass"] or not qualification["pilot_corpus_pass"]:
        raise ValueError("Stage 2 requires passing compact representation and paired corpus gates")
    if qualification["corpus_manifest_sha256"] != checksum(corpus / "manifest.json"):
        raise ValueError("The packed corpus does not match its qualification")
    output.mkdir(parents=True, exist_ok=False)
    fixed = select_corpus(corpus, output / "fixed_control.json")
    by_seed = {}
    validation_ids = None
    for seed in SEEDS:
        checkpoint = stage1 / f"seed_{seed}/training/epoch_060.pt"
        if checksum(checkpoint) != gate["by_seed"][str(seed)]["checkpoint_sha256"]:
            raise ValueError(f"Stage-1 checkpoint changed for seed {seed}")
        rows = {}
        for arm in ("pretrained", "random_encoder", "raw_state"):
            directory = output / f"{arm}_{seed}"
            directory.mkdir()
            args = (corpus, directory / "training", arm, seed, checkpoint if arm == "pretrained" else None)
            train(corpus, directory / "smoke", arm, seed, args[-1], preset="compact", smoke=True)
            validation = train(*args, preset="compact")
            predictions = directory / "training/predictions_val.npz"
            with np.load(predictions, allow_pickle=False) as saved:
                slate = (saved["layout_id"], saved["legal"], saved["labels"])
            if validation_ids is None:
                validation_ids = slate
            if any(not np.array_equal(a, b) for a, b in zip(validation_ids, slate, strict=True)):
                raise ValueError("Learned arms must share the same validation layouts and labels")
            bundle = directory / "export"
            exported = export(corpus, bundle, arm, training=directory / "training",
                              entity_slots=13, intra_threads=2)
            if not exported["max_abs_pytorch_ort_error"] < 1e-5:
                raise ValueError(f"PyTorch/ONNX parity failed for {arm} seed {seed}")
            rows[arm] = {"validation": validation, "predictions_sha256": checksum(predictions),
                         "export_manifest_sha256": checksum(bundle / "export.json"),
                         "onnx_max_abs_error": exported["max_abs_pytorch_ort_error"]}
        pretrained = rows["pretrained"]["validation"]["gate"]
        random = rows["random_encoder"]["validation"]["gate"]
        rows["pretrained_vs_random_on_val"] = {
            key: pretrained[key] - random[key] if pretrained[key] is not None and random[key] is not None else None
            for key in ("pairwise_win_rate", "same_possession_shot_gain", "turnover_change", "xg_proxy_gain")}
        by_seed[str(seed)] = rows
    report = {"by_seed": by_seed, "fixed_action": fixed["selected_fixed_action"],
              "gate1_sha256": checksum(stage1 / "gate1.json"),
              "collection_qualification_sha256": checksum(collection / "qualification.json"),
              "fixed_control_sha256": checksum(output / "fixed_control.json"),
              "scope": "Model and gate selection on validation layouts. Live evaluation uses separate policies and starts."}
    write_json(output / "validation_and_exports.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("stage1", "collection", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.stage1, args.collection, args.output)
