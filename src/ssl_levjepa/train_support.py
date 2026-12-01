"""Fit the registered off-ball scorers and tune native-relative gates on validation layouts."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .ac_ejepa import ARCHITECTURE_PRESETS, HORIZONS_MS, EntityEncoder, checkpoint_architecture
from .entity_data import FEATURES
from .experiment import checksum, write_json
from .support_corpus import ACTION_FEATURES, TACTICAL_ACTION_FEATURES, enrich_action_descriptors, target_windows, verify
from .support_learning import (CounterfactualJEPA, HEAD_FIELDS, RawStateSupportMLP, gated_choice,
                               outcome_objective, outcome_values, tactical_value)
from .support_outcomes import OUTCOME_FIELDS
from .train_entity import SEEDS


ARMS = ("pretrained", "random_encoder", "raw_state")
DELTAS_GAIN = (.0, .02, .04, .08, .16)
DELTAS_RISK = (.0, .01, .025, .05)


def load_scorer(arm, seed, checkpoint=None, *, architecture=None, tactical_features=False, train_encoder=False):
    if arm not in ARMS or (arm == "pretrained") != (checkpoint is not None):
        raise ValueError("Only the pretrained arm requires a Stage-1 checkpoint")
    action_width = len(TACTICAL_ACTION_FEATURES if tactical_features else ACTION_FEATURES)
    if arm == "raw_state":
        return RawStateSupportMLP(len(FEATURES), action_width)
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["seed"] != seed or tuple(saved["features"]) != FEATURES:
            raise ValueError("Stage-1 checkpoint seed or feature schema differs from the registered arm")
        saved_architecture = checkpoint_architecture(saved)
        if architecture is not None and architecture != saved_architecture:
            raise ValueError("Requested architecture differs from the Stage-1 checkpoint")
        architecture = saved_architecture
    architecture = architecture or ARCHITECTURE_PRESETS["base"]
    encoder = EntityEncoder(len(FEATURES), **architecture)
    if checkpoint is not None:
        encoder.load_state_dict({name.removeprefix("encoder."): value for name, value in saved["model"].items()
                                 if name.startswith("encoder.")}, strict=True)
    scorer = CounterfactualJEPA(encoder, action_width, heads=architecture["heads"], train_encoder=train_encoder)
    scorer.architecture = dict(architecture)
    return scorer


def batches(root, shards, batch_size, device, random=None, latent_targets=False, *, include_legal=False,
            tactical_features=False):
    order = range(len(shards)) if random is None else random.permutation(len(shards))
    for index in order:
        shard = shards[index]
        with np.load(root / shard["file"], allow_pickle=False) as data:
            arrays = {key: data[key] for key in ("layout_id", "family_id", "history", "valid", "opponent",
                                                  "actions", "controlled", "outcomes")}
            arrays["history"] = arrays["history"][:, 0]
            if include_legal:
                arrays["legal"] = data["legal"] if "legal" in data else np.ones(arrays["outcomes"].shape[:2], dtype=bool)
            if latent_targets:
                arrays["target_prefix"], arrays["future"] = data["target_prefix"], data["future"]
        schedule = np.arange(shard["layouts"]) if random is None else random.permutation(shard["layouts"])
        for offset in range(0, len(schedule), batch_size):
            rows = schedule[offset:offset + batch_size]
            def tensor(key):
                return torch.from_numpy(arrays[key][rows]).to(device)
            inputs = (tensor("history").float(), *(tensor(key) for key in ("valid", "opponent", "actions", "controlled")))
            if tactical_features:
                history, valid, opponent, actions, controlled = inputs
                inputs = history, valid, opponent, enrich_action_descriptors(*inputs), controlled
            windows = None
            if latent_targets:
                windows = target_windows(arrays["target_prefix"][rows], arrays["future"][rows], HORIZONS_MS)
                windows = torch.from_numpy(windows).to(device, dtype=torch.float32)
            item = inputs, tensor("outcomes"), windows, arrays["layout_id"][rows], arrays["family_id"][rows]
            yield (*item, tensor("legal")) if include_legal else item


def decision_metrics(predictions, labels, actions, legal=None):
    shot_col = OUTCOME_FIELDS.index("same_pos_shot")
    risk_col = OUTCOME_FIELDS.index("turnover")
    xg_col = OUTCOME_FIELDS.index("xg_proxy")
    changes = labels[torch.arange(len(actions)), actions] - labels[:, 0]
    observed_values = tactical_value(labels[..., [OUTCOME_FIELDS.index(name) for name in HEAD_FIELDS]])
    score = tactical_value(predictions)
    informative = (observed_values[:, :, None] - observed_values[:, None, :]) > .01
    if legal is not None:
        informative &= legal[:, :, None] & legal[:, None, :]
    score_diff = score[:, :, None] - score[:, None, :]
    concordance = ((score_diff > 0).float() + .5 * (score_diff == 0))[informative]
    return {"eligible_layouts": len(actions), "overrides": int(actions.count_nonzero()),
            "same_possession_shot_gain": float(changes[:, shot_col].mean()),
            "turnover_change": float(changes[:, risk_col].mean()), "xg_proxy_gain": float(changes[:, xg_col].mean()),
            "informative_pairs": int(informative.sum()),
            "pairwise_win_rate": float(concordance.mean()) if concordance.numel() else None}


def tune_validation_gate(predictions, labels, legal=None):
    if legal is None:
        legal = torch.ones(predictions.shape[:2], dtype=torch.bool)
    fallback = torch.zeros(len(predictions), dtype=torch.long)
    best = {"native_only": True, "minimum_gain": None, "maximum_extra_risk": None,
            **decision_metrics(predictions, labels, fallback, legal)}
    best_key = (0., 0., 0., 0)
    rows = []
    for gain in DELTAS_GAIN:
        for risk in DELTAS_RISK:
            actions = gated_choice(predictions, legal, gain, risk)
            item = {"native_only": False, "minimum_gain": gain, "maximum_extra_risk": risk,
                    **decision_metrics(predictions, labels, actions, legal)}
            rows.append(item)
            key = (item["same_possession_shot_gain"], item["xg_proxy_gain"], -item["turnover_change"], -item["overrides"])
            if item["turnover_change"] <= 0 and key > best_key:
                best_key, best, fallback = key, item, actions
    return best, rows, fallback


@torch.no_grad()
def validation_predictions(model, root, shards, batch_size, device, *, tactical_features=False):
    model.eval()
    result = {key: [] for key in ("layout_id", "family_id", "logits", "labels", "legal")}
    for inputs, labels, _, layouts, families, legal in batches(
            root, shards, batch_size, device, include_legal=True, tactical_features=tactical_features):
        logits = model.scorer(*inputs)[1] if isinstance(model, CounterfactualJEPA) else model(*inputs)
        for name, value in zip(result, (layouts, families, logits.cpu().numpy(), labels.cpu().numpy(), legal.cpu().numpy()), strict=True):
            result[name].append(value)
    return {name: np.concatenate(values) for name, values in result.items()}


def run(root, output, arm, seed, checkpoint, *, epochs=8, batch_size=16, compile_backend=None,
        smoke=False, preset=None, tactical_features=False, cf_diff_weight=0., encoder_lr_scale=0.):
    if seed not in SEEDS or min(epochs, batch_size) < 1:
        raise ValueError("Invalid seed, epoch or batch count")
    if (not math.isfinite(cf_diff_weight) or cf_diff_weight < 0 or not 0 <= encoder_lr_scale <= 1
            or (arm == "raw_state" and (cf_diff_weight or encoder_lr_scale))):
        raise ValueError("Invalid latent-loss or encoder learning-rate options")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["development_only"]:
        raise ValueError("Development rollouts are reserved for engineering checks")
    splits = ("train", "val")
    report = verify(root, split_allowlist=splits)
    if (not report["pairing_qualified"] or any(report["splits"].get(split, {}).get("retained", 0) == 0 for split in splits)
            or not any(shard["split"] == "locked_test" for shard in manifest["shards"])):
        raise ValueError("Stage 2 requires a qualified train/validation corpus and a separate locked test split")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The registered campaign runs on CUDA with BF16 support")
    device = torch.device("cuda")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    model = load_scorer(arm, seed, checkpoint, tactical_features=tactical_features,
                        train_encoder=encoder_lr_scale > 0,
                        architecture=ARCHITECTURE_PRESETS[preset] if preset else None).to(device)
    architecture = getattr(model, "architecture", None)
    encoder = list(model.scorer.encoder.parameters()) if encoder_lr_scale else []
    encoder_ids = {id(parameter) for parameter in encoder}
    groups = [{"params": [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]}]
    if encoder:
        groups.append({"params": encoder, "lr": .0003 * encoder_lr_scale})
    optimizer = torch.optim.AdamW(groups, lr=.0003, weight_decay=.01)
    use_jepa = isinstance(model, CounterfactualJEPA)
    forward = torch.compile(model, backend=compile_backend, fullgraph=True) if compile_backend else model
    training, validation = ([shard for shard in manifest["shards"] if shard["split"] == split] for split in splits)
    if smoke:
        training, validation, epochs = training[:1], validation[:1], 2
    protocol = {"arm": arm, "seed": seed, "epochs": epochs, "batch_size": batch_size,
                "architecture": architecture, "tactical_features": tactical_features,
                "cf_diff_weight": cf_diff_weight, "encoder_lr_scale": encoder_lr_scale,
                "corpus_manifest_sha256": checksum(manifest_path), "verified_training_splits": report,
                "stage1_sha256": checksum(checkpoint) if checkpoint else None, "compile_backend": compile_backend,
                "learning_rate": .0003, "weight_decay": .01, "accelerator": torch.cuda.get_device_name(),
                "amp": "bf16", "gate_tuning_split": "val", "gate_gain_candidates": DELTAS_GAIN,
                "gate_risk_candidates": DELTAS_RISK, "gate_max_observed_turnover_change": 0., "smoke_only": smoke,
                "loaded_shards": {"train": [entry["file"] for entry in training],
                                  "val": [entry["file"] for entry in validation]}}
    write_json(output / "protocol.json", protocol)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    best_loss, best_epoch = float("inf"), None
    history = []
    for epoch in range(1, epochs + 1):
        epoch_start = perf_counter()
        model.train()
        train_loss, samples = 0., 0
        for inputs, labels, windows, _, _, legal in batches(
                root, training, batch_size, device, random, use_jepa, include_legal=True,
                tactical_features=tactical_features):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if use_jepa:
                    loss, _ = forward(*inputs, windows, labels, legal, cf_diff_weight=cf_diff_weight)
                else:
                    loss, _ = outcome_objective(forward(*inputs), labels, legal)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite Stage-2 objective")
            loss.backward()
            optimizer.step()
            if encoder:
                model.update_target(.996)
            train_loss += float(loss.detach()) * len(labels)
            samples += len(labels)
        predictions = validation_predictions(model, root, validation, batch_size, device, tactical_features=tactical_features)
        logits, labels = (torch.from_numpy(predictions[key]) for key in ("logits", "labels"))
        score, _ = outcome_objective(logits, labels, torch.from_numpy(predictions["legal"]))
        score = float(score)
        peak = torch.cuda.max_memory_reserved()
        metrics = {"epoch": epoch, "train_loss": train_loss / samples, "val_value_rank_loss": score,
                   "elapsed_seconds": perf_counter() - epoch_start, "train_layouts": samples, "peak_reserved_bytes": peak}
        if peak >= 10_000_000_000 or not np.isfinite(score):
            raise RuntimeError("Stage-2 epoch exceeded the VRAM limit or produced invalid validation loss")
        history.append(metrics)
        write_json(output / "epochs.json", history)
        print(metrics, flush=True)
        if score < best_loss:
            best_loss, best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "seed": seed, "arm": arm,
                        "architecture": architecture, "tactical_features": tactical_features}, output / ".best.pt.partial")
            (output / ".best.pt.partial").replace(output / "best.pt")
            best_predictions = predictions
    values = outcome_values(torch.from_numpy(best_predictions["logits"]))
    labels = torch.from_numpy(best_predictions["labels"])
    gate, search, choices = tune_validation_gate(values, labels, torch.from_numpy(best_predictions["legal"]))
    with (output / "predictions_val.npz").open("xb") as stream:
        np.savez_compressed(stream, **best_predictions, choices=choices.numpy())
    result = {"best_epoch": best_epoch, "best_validation_loss": best_loss, "seconds": perf_counter() - started,
              "checkpoint_sha256": checksum(output / "best.pt"), "gate": gate, "grid": search,
              "selection_split": "val", "prediction_fields": HEAD_FIELDS, "label_fields": OUTCOME_FIELDS,
              "smoke_only": smoke}
    write_json(output / "validation.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--preset", choices=ARCHITECTURE_PRESETS)
    parser.add_argument("--tactical-features", action="store_true")
    parser.add_argument("--cf-diff-weight", type=float, default=0.)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--compile-backend", choices=("aot_eager", "inductor"))
    parser.add_argument("--smoke", action="store_true", help="Use one train shard and one validation shard for two epochs")
    args = parser.parse_args()
    print(run(args.data, args.output, args.arm, args.seed, args.checkpoint, epochs=args.epochs,
              batch_size=args.batch_size, compile_backend=args.compile_backend, smoke=args.smoke, preset=args.preset,
              tactical_features=args.tactical_features, cf_diff_weight=args.cf_diff_weight,
              encoder_lr_scale=args.encoder_lr_scale))
