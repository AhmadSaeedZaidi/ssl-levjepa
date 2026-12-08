"""Controlled Stage-19A ablation for structured entity pooling, decoupled heads, and dense rewards."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .conservative_replay import CHECKS
from .conservative_slate import (coverage_interval, probe_metrics, read_qualified_slates,
                                 ridge_predictions, selected_return)
from .experiment import checksum, write_json
from .export_play import export
from .play_data import CONSERVATIVE_REWARD_WEIGHTS, source_episodes, transitions
from .play_learning import PLAYS, PlayValue, load_stage1, pooled_play_state, structured_entity_pool
from .train_entity import SEEDS
from .train_play import ARMS, N_STEP, batch, load, run


RIDGE_ALPHAS = (.1, 1., 10., 50., 100.)
ABLATION_KWARGS = {
    "epochs": 40,
    "batch_size": 256,
    "alpha_cql": .1,
    "structured_pool": True,
    "decoupled_heads": True,
    "dropout": .15,
    "weight_decay": .05,
    "latent_weight": 0.,
    "reg_weight": 0.,
}


def ridge_with_alpha(features, target, train, alpha):
    """Dual ridge regression with an explicit L2 regularization weight."""
    center = features[train].mean(axis=0)
    scale = features[train].std(axis=0).clip(min=1e-3)
    normed = ((features - center) / scale).clip(-6., 6.) / np.sqrt(features.shape[1])
    basis = normed[train]
    labels = target[train]
    mean = labels.mean(axis=0)
    dual = np.linalg.solve(basis @ basis.T + alpha * np.eye(len(basis)), labels - mean)
    return (normed @ basis.T) @ dual + mean


def constant_baseline_td(splits):
    mean = splits["train"]["returns"].mean()
    target = splits["validation"]["returns"]
    return float(F.smooth_l1_loss(torch.full_like(target, mean), target).item())


def best_epoch_metrics(folder):
    epochs = json.loads((folder / "epochs.json").read_text(encoding="utf-8"))
    best = min(epochs, key=lambda row: row["validation"]["td"])
    return {
        "best_epoch": best["epoch"],
        "total_epochs": len(epochs),
        "best_validation_td": best["validation"]["td"],
        "last_validation_td": epochs[-1]["validation"]["td"],
        "train_td_at_best": best["train"]["td"],
        "train_cql_at_best": best["train"].get("cql"),
        "train_latent_at_best": best["train"].get("latent"),
    }


def load_followup_pairs(followup_dir):
    result = json.loads((followup_dir / "results.json").read_text(encoding="utf-8"))
    evidence, histories, valids, legals = [], [], [], []
    for session in result["sessions"]:
        folder = followup_dir / session["capture"]
        if checksum(folder / "episodes.jsonl") != session["trace_sha256"]:
            raise ValueError(f"Changed follow-up trace at {folder}")
        traces = list(source_episodes(folder))
        outcomes = session["per_episode_outcomes"]
        for row, trace, native, branch in zip(session["comparisons"], traces[::2], outcomes[::2], outcomes[1::2], strict=True):
            play = PLAYS.index(row["branch_play"])
            if (not play or not row["first_play_legal_in_both"] or not row["exact_history"]
                    or not all(row[f"same_{key}"] for key in CHECKS)):
                continue
            data, _ = transitions(trace, reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
            histories.append(data["history"][0])
            valids.append(data["valid"][0])
            legals.append(data["legal"][0])
            evidence.append({"play": play, "return_delta": branch["return"] - native["return"]})
    return {
        "history": torch.as_tensor(np.stack(histories)),
        "valid": torch.as_tensor(np.stack(valids)),
        "legal": torch.as_tensor(np.stack(legals)),
        "evidence": evidence,
    }


@torch.inference_mode()
def evaluate_model(checkpoint, splits, followup, coverage, device):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = PlayValue.from_checkpoint(saved).eval().to(device)
    validation = splits["validation"]
    episode, tick = (validation["discount"] == 0).nonzero(as_tuple=True)
    indexes = episode * validation["action"].shape[1] + tick
    history, valid, legal, actions, _, _, targets, _, _, _, _ = batch(validation, indexes, None)
    eligible = (validation["legal"][episode, tick].sum(dim=1) > 1) & (validation["hold_before"][episode, tick] == 0)
    q_term = model(history, valid, legal)[0].gather(-1, actions[:, None]).flatten()
    error = F.smooth_l1_loss(q_term.float(), targets.float(), reduction="none")

    q_follow = model(followup["history"].to(device), followup["valid"].to(device), followup["legal"].to(device))[0].cpu().numpy()
    diffs = np.asarray([q_follow[i, row["play"]] - q_follow[i, 0] for i, row in enumerate(followup["evidence"])])
    deltas = np.asarray([row["return_delta"] for row in followup["evidence"]])
    informative = np.abs(deltas) > .01
    signs = np.sign(diffs[informative])
    followup_agree = float(np.where(signs == 0, .5, signs == np.sign(deltas[informative])).mean())

    test_mask = coverage["masks"]["test"]
    q_cov = model(coverage["history"][test_mask].to(device), coverage["valid"][test_mask].to(device),
                  coverage["legal"][test_mask].to(device))[0].cpu().numpy()
    pred_cov = q_cov[:, 1:] - q_cov[:, :1]
    cov_metrics = probe_metrics(pred_cov, coverage["target"][test_mask])
    full_pred = np.zeros_like(coverage["target"])
    full_pred[test_mask] = pred_cov
    ret = selected_return(full_pred, coverage["target"])
    return {
        "terminal_huber": float(error.mean().item()),
        "terminal_free_choice_huber": float(error[eligible].mean().item()) if eligible.any() else None,
        "followup_informative_pairs": int(informative.sum()),
        "followup_direction_agreement": followup_agree,
        "coverage_test_metrics": cov_metrics,
        "coverage_test_selected_return": ret,
        "coverage_test_vs_native": coverage_interval(ret, coverage["rows"], test_mask),
        "coverage_test_vs_play_mean": coverage_interval(ret - coverage["play_mean_ret"], coverage["rows"], test_mask),
    }


@torch.inference_mode()
def coverage_ridge_baselines(coverage, stage1_dir, device):
    rows = coverage["rows"]
    train, val, test = (coverage["masks"][split] for split in ("train", "validation", "test"))
    target = coverage["target"]
    history, valid = coverage["history"].to(device), coverage["valid"].to(device)
    raw = pooled_play_state(coverage["history"], coverage["valid"]).numpy().astype(float)

    def tune(features):
        best = None
        for alpha in RIDGE_ALPHAS:
            pred = ridge_with_alpha(features, target, train, alpha)
            val_m = probe_metrics(pred[val], target[val])
            if best is None or val_m["rmse"] < best["val_rmse"]:
                test_m = probe_metrics(pred[test], target[test])
                ret = selected_return(pred, target)
                best = {
                    "alpha": alpha,
                    "val_rmse": val_m["rmse"],
                    "test_rmse": test_m["rmse"],
                    "test_direction_agreement": test_m["direction_agreement"],
                    "test_vs_native": coverage_interval(ret, rows, test),
                    "test_vs_play_mean": coverage_interval(ret - coverage["play_mean_ret"], rows, test),
                }
        return best

    results = {
        "play_mean": {
            "val_rmse": probe_metrics(coverage["play_mean_pred"][val], target[val])["rmse"],
            "test_rmse": probe_metrics(coverage["play_mean_pred"][test], target[test])["rmse"],
            "test_direction_agreement": probe_metrics(coverage["play_mean_pred"][test], target[test])["direction_agreement"],
            "test_vs_native": coverage_interval(coverage["play_mean_ret"], rows, test),
        },
        "raw_state": tune(raw),
    }
    gate = json.loads((stage1_dir / "gate_17a.json").read_text(encoding="utf-8"))
    for seed in SEEDS:
        ckpt = stage1_dir / f"seed_{seed}" / f"epoch_{gate['epochs']:03}.pt"
        torch.manual_seed(seed)
        enc = PlayValue().backbone.eval().to(device)
        r_ent, r_scene = enc(history, valid)
        r_struct = structured_entity_pool(r_ent, history, valid)
        results[f"random_scene_{seed}"] = tune(r_scene.cpu().numpy().astype(float))
        results[f"random_structured_{seed}"] = tune(r_struct.cpu().numpy().astype(float))
        load_stage1(enc, ckpt, seed)
        enc.to(device)
        p_ent, p_scene = enc(history, valid)
        p_struct = structured_entity_pool(p_ent, history, valid)
        results[f"pretrained_scene_{seed}"] = tune(p_scene.cpu().numpy().astype(float))
        results[f"pretrained_structured_{seed}"] = tune(p_struct.cpu().numpy().astype(float))
    return results


def train_member(data, out_dir, arm, seed, stage1_ckpt, splits, freeze_encoder, dense_tactical):
    summary_path = out_dir / "training.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = run(
            data, out_dir, arm, seed, stage1_ckpt, splits=splits, resume=out_dir.exists(),
            freeze_encoder=freeze_encoder and arm != "raw_state", dense_tactical=dense_tactical,
            **ABLATION_KWARGS,
        )
    return {**summary, **best_epoch_metrics(out_dir)}


def run_ablation(run_dir, output):
    run_dir, output = Path(run_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = run_dir / "packed_round3"
    stage1_dir = run_dir / "stage1_expanded"
    gate = json.loads((stage1_dir / "gate_17a.json").read_text(encoding="utf-8"))
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cov_rows = read_qualified_slates(run_dir / "coverage_slates")
    masks = {split: np.asarray([row["split"] == split for row in cov_rows]) for split in ("train", "validation", "test")}
    target = np.asarray([row["target"] for row in cov_rows], dtype=float)
    play_mean_pred = np.broadcast_to(target[masks["train"]].mean(axis=0), target.shape)
    coverage = {
        "rows": cov_rows,
        "masks": masks,
        "target": target,
        "history": torch.from_numpy(np.stack([row["history"] for row in cov_rows])).float(),
        "valid": torch.from_numpy(np.stack([row["valid"] for row in cov_rows])),
        "legal": torch.from_numpy(np.stack([row["legal"] for row in cov_rows])),
        "play_mean_pred": play_mean_pred,
        "play_mean_ret": selected_return(play_mean_pred, target),
    }
    followup = load_followup_pairs(run_dir / "warmup_replay/follow_up")
    splits_scoreboard = load(data, device, dense_tactical=False)
    splits_dense = load(data, device, dense_tactical=True)

    # Diagnostic on Seed 11: freeze_encoder=True vs False (scoreboard rewards)
    diag = {}
    ckpt11 = stage1_dir / f"seed_11/epoch_{gate['epochs']:03}.pt"
    for frozen in (True, False):
        tag = "frozen" if frozen else "unfrozen"
        folder = output / f"diagnostic_seed11_{tag}"
        trained = train_member(data, folder, "pretrained", 11, ckpt11, splits_scoreboard, frozen, False)
        ev = evaluate_model(folder / "best.pt", splits_scoreboard, followup, coverage, device)
        ret = ev.pop("coverage_test_selected_return")
        diag[tag] = {**trained, **ev, "selected_return": ret.tolist()}
        print(f"[Diagnostic seed11 {tag}] best_ep={trained['best_epoch']} val_td={trained['best_validation_td']:.5f} "
              f"cov_agree={ev['coverage_test_metrics']['direction_agreement']:.3f}", flush=True)
    choose_frozen = diag["frozen"]["best_validation_td"] <= diag["unfrozen"]["best_validation_td"]
    diag["selected_freeze_encoder"] = choose_frozen

    configs = {}
    for cfg_name, dense, splits in (("structured_scoreboard", False, splits_scoreboard),
                                    ("structured_dense", True, splits_dense)):
        const_td = constant_baseline_td(splits)
        members = {}
        raw_returns = {}
        for seed in SEEDS:
            ckpt = stage1_dir / f"seed_{seed}/epoch_{gate['epochs']:03}.pt"
            for arm in ARMS:
                name = f"{arm}_{seed}"
                folder = output / cfg_name / name
                trained = train_member(data, folder, arm, seed, ckpt if arm == "pretrained" else None,
                                       splits, choose_frozen, dense)
                ev = evaluate_model(folder / "best.pt", splits, followup, coverage, device)
                raw_returns[name] = ev.pop("coverage_test_selected_return")
                members[name] = {
                    "arm": arm, "seed": seed, "freeze_encoder": choose_frozen and arm != "raw_state",
                    "best_epoch": trained["best_epoch"], "total_epochs": trained["total_epochs"],
                    "best_validation_td": trained["best_validation_td"],
                    "last_validation_td": trained["last_validation_td"],
                    "train_td_at_best": trained["train_td_at_best"],
                    "wall_seconds": trained["wall_seconds"],
                    **ev,
                }
                print(f"[{cfg_name} {name}] best_ep={trained['best_epoch']} val_td={trained['best_validation_td']:.5f} "
                      f"(const={const_td:.5f}) term_huber={ev['terminal_huber']:.5f} "
                      f"cov_agree={ev['coverage_test_metrics']['direction_agreement']:.3f} "
                      f"cov_ret={ev['coverage_test_vs_native']['mean']:+.3f}", flush=True)
        contrasts = {}
        for seed in SEEDS:
            pre_ret = raw_returns[f"pretrained_{seed}"]
            contrasts[str(seed)] = {
                f"pretrained_minus_{ctrl}": coverage_interval(pre_ret - raw_returns[f"{ctrl}_{seed}"],
                                                             cov_rows, masks["test"])
                for ctrl in ("raw_state", "random_encoder")
            }
        configs[cfg_name] = {
            "dense_tactical": dense,
            "freeze_encoder": choose_frozen,
            "constant_baseline_validation_td": const_td,
            "members": members,
            "coverage_test_paired_contrasts": contrasts,
        }

    # ONNX parity and standalone latency check on structured_scoreboard pretrained_11
    onnx_dir = output / "onnx_check"
    if (onnx_dir / "export.json").exists():
        onnx_report = json.loads((onnx_dir / "export.json").read_text(encoding="utf-8"))
    else:
        saved = torch.load(output / "structured_scoreboard/pretrained_11/best.pt", weights_only=True, map_location="cpu")
        model = PlayValue.from_checkpoint(saved).eval()
        examples = [
            (coverage["history"][i:i + 1], coverage["valid"][i:i + 1], coverage["legal"][i:i + 1])
            for i in range(3)
        ]
        onnx_report = export(model, examples, onnx_dir, calls=400)

    summary = {
        "protocol": ABLATION_KWARGS,
        "freeze_diagnostic": {k: {kk: vv for kk, vv in v.items() if kk != "selected_return"}
                              if isinstance(v, dict) else v for k, v in diag.items()},
        "configs": configs,
        "coverage_ridge_tuned": coverage_ridge_baselines(coverage, stage1_dir, device),
        "onnx_check": onnx_report,
    }
    write_json(output / "summary.json", summary)
    print(f"Wrote {output / 'summary.json'}", flush=True)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/issue17_conservative_v1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/issue19_stage19a_ablation"))
    args = parser.parse_args()
    run_ablation(args.run, args.output)


if __name__ == "__main__":
    main()
