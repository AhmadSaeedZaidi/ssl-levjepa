"""Paired action grounding diagnostics on fixed validation layouts."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from .experiment import checksum, write_json
from .support_corpus import ACTION_FEATURES, enrich_action_descriptors, verify
from .support_learning import HEAD_FIELDS, LABEL_INDEX, outcome_values, tactical_value
from .train_entity import SEEDS
from .train_support import batches, load_scorer


def perturb_descriptors(descriptors, legal):
    """Preserve the native reference and never shuffle illegal candidates into the slate."""
    zero = descriptors.clone()
    zero[:, 1:, :3] = 0
    shuffled = descriptors.clone()
    for index, slate in enumerate(legal):
        alternatives = torch.where(slate[1:])[0] + 1
        shuffled[index, alternatives] = descriptors[index, alternatives.roll(1)]
    return zero, shuffled


def candidate_diagnostics(predicted, target, values, observed, valid, legal):
    """Return one observation per layout so alternative count does not weight the result."""
    pair = legal[:, 1:] & legal[:, :1]
    present = pair[:, :, None, None] & valid[:, None, None, :]
    p = predicted[:, 1:].float() - predicted[:, :1].float()
    t = target[:, 1:].float() - target[:, :1].float()
    mask = present.expand_as(p[..., 0])

    def latent_mse(delta):
        return (delta.square().sum(-1).masked_fill(~mask, 0).sum((1, 2, 3))
                / mask.sum((1, 2, 3)).clamp_min(1))

    value_delta = values[:, 1:] - values[:, :1]
    label_delta = observed[:, 1:] - observed[:, :1]
    count = pair.sum(1).clamp_min(1)
    total = legal.sum(1).clamp_min(1)
    mean = values.masked_fill(~legal, 0).sum(1) / total
    return {
        "latent_delta_sq_l2": latent_mse(p),
        "target_delta_sq_l2": latent_mse(t),
        "latent_delta_error": latent_mse(p - t),
        "value_delta_error": ((value_delta - label_delta).square().masked_fill(~pair, 0).sum(1) / count),
        "value_spread": (((values - mean[:, None]).square().masked_fill(~legal, 0).sum(1) / total).sqrt()),
    }


def concordance(scores, targets, legal, margin):
    """Count each informative legal pair once, awarding half credit for ties."""
    pairs = ((targets[:, :, None] - targets[:, None, :]) > margin) & legal[:, :, None] & legal[:, None, :]
    gap = scores[:, :, None] - scores[:, None, :]
    return float(((gap > 0).float() + .5 * (gap == 0))[pairs].sum()), int(pairs.sum())


def paired_gap(deltas):
    rng = np.random.default_rng(110047)
    if not len(deltas):
        return {"mean": None, "layout_ci95": None, "layouts": 0}
    draws = rng.integers(len(deltas), size=(4000, len(deltas)))
    return {"mean": float(deltas.mean()), "layout_ci95": np.quantile(deltas[draws].mean(1), [.025, .975]).tolist(),
            "layouts": len(deltas)}


@torch.inference_mode()
def diagnose(model, root, shards, device, *, tactical_features=False):
    from .support_learning import CounterfactualJEPA

    model.eval()
    jepa = isinstance(model, CounterfactualJEPA)
    cases = ("true", "zero_offsets", "shuffled_alternatives")
    results = {name: {} for name in cases}
    rankings = {key: [0., 0] for key in ("defender_disp_m", "lane_open_delta_m", "same_pos_shot", "composite")}
    layout_ids, shufflable = [], []
    for inputs, labels, windows, ids, _, legal in batches(
            root, shards, 16, device, latent_targets=jepa, include_legal=True, tactical_features=tactical_features):
        history, valid, opponent, descriptors, controlled = inputs
        layout_ids.extend(ids.tolist())
        shufflable.extend((legal[:, 1:].sum(1) >= 2).cpu().tolist())
        truth = labels[..., LABEL_INDEX].float()
        observed = tactical_value(truth)
        if jepa:
            batch, actions, horizons, ticks, entities, features = windows.shape
            target, _ = model.target(windows.reshape(-1, ticks, entities, features),
                                     valid.repeat_interleave(actions * horizons, dim=0))
            target = target.reshape(batch, actions, horizons, entities, -1)
            zero, shuffled = perturb_descriptors(descriptors, legal)
            if tactical_features:
                zero = enrich_action_descriptors(history, valid, opponent, zero[..., :len(ACTION_FEATURES)], controlled)
            values = (descriptors, zero, shuffled)
        else:
            values = (descriptors,)
        for name, candidate in zip(cases[:len(values)], values, strict=True):
            state = history, valid, opponent, candidate, controlled
            if jepa:
                prediction, logits = model.scorer(*state)
            else:
                logits = model(*state)
            scores = outcome_values(logits)
            value = tactical_value(scores)
            if jepa:
                batch_stats = candidate_diagnostics(prediction, target, value, observed, valid, legal)
                for field, data in batch_stats.items():
                    results[name].setdefault(field, []).extend(data.cpu().tolist())
            if name == "true":
                for field, totals in rankings.items():
                    column = HEAD_FIELDS.index(field) if field != "composite" else None
                    a, b = (value, observed) if column is None else (scores[..., column], truth[..., column])
                    hit, count = concordance(a, b, legal, .01 if column is None else 1e-6)
                    totals[0] += hit
                    totals[1] += count
    report = {"layout_ids": layout_ids,
              "pairwise_concordance": {name: {"score": hits / count if count else None, "pairs": count}
                                      for name, (hits, count) in rankings.items()}}
    if not jepa:
        return report
    report["conditions"] = {name: {key: float(np.mean(values)) for key, values in fields.items()}
                            for name, fields in results.items()}
    for condition in report["conditions"].values():
        for name in ("latent_delta_sq_l2", "target_delta_sq_l2"):
            condition[name.replace("sq_l2", "rms_l2")] = condition[name] ** .5
    report["gt_zero_gap"] = {}
    for name in cases[1:]:
        mask = np.asarray(shufflable) if name == "shuffled_alternatives" else np.ones(len(layout_ids), dtype=bool)
        report["gt_zero_gap"][name] = {
            field: paired_gap((np.asarray(results[name][field]) - np.asarray(results["true"][field]))[mask])
            for field in ("latent_delta_error", "value_delta_error")}
    return report


def baseline(root, training, output):
    verified = verify(root, split_allowlist=("val",))
    if verified["splits"]["val"]["retained"] != 306:
        raise ValueError("The pilot's 306 fixed validation layouts are required")
    manifest = json.loads((root / "manifest.json").read_text())
    shards = [shard for shard in manifest["shards"] if shard["split"] == "val"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    result = {}
    for seed in SEEDS:
        for arm in ("pretrained", "random_encoder", "raw_state"):
            name = f"{arm}_{seed}"
            model_path = training / name / "training/best.pt"
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
            build_arm = "random_encoder" if arm == "pretrained" else arm
            from .ac_ejepa import ARCHITECTURE_PRESETS
            model = load_scorer(build_arm, seed, architecture=ARCHITECTURE_PRESETS["compact"])
            model.load_state_dict(checkpoint["model"], strict=True)
            result[name] = diagnose(model.to(device), root, shards, device)
            result[name]["checkpoint_sha256"] = checksum(model_path)
    write_json(output, {"runs": result, "corpus_manifest_sha256": checksum(root / "manifest.json"),
                        "scope": "Original PR #10 checkpoints. Positive gaps mean intact descriptors reduce error."})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("data", "training", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    baseline(args.data, args.training, args.output)
