"""Stage-19C dense-scale conservative TD-JEPA sweep across 4 matched arms and 3 seeds."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from .conservative_slate import coverage_interval, probe_metrics, read_qualified_slates, selected_return
from .experiment import checksum, write_json
from .export_play import export
from .play_learning import PlayValue, gated_play
from .structured_play_ablation import best_epoch_metrics, constant_baseline_td, evaluate_model, load_followup_pairs
from .train_entity import SEEDS
from .train_play import load, run


SWEEP_ARMS = ("ac_tactical", "passive_pretrained", "random_encoder", "raw_state")
DENSE_ALPHAS = (0., .01, .03)
SWEEP_MARGINS = (0., .005, .015, .03, .06)
SWEEP_KWARGS = {
    "epochs": 25,
    "batch_size": 256,
    "structured_pool": True,
    "decoupled_heads": True,
    "dropout": .15,
    "weight_decay": .05,
    "latent_weight": 0.,
    "reg_weight": 0.,
    "dense_tactical": True,
}


def margin_selected_return(q_values, legal, target, margin):
    choices = gated_play(q_values, legal, torch.zeros(len(q_values), dtype=torch.long), margin).cpu().numpy()
    outcomes = np.pad(target, ((0, 0), (1, 0)))
    return outcomes[np.arange(len(choices)), choices], choices


def select_validation_margin(q_val, legal_val, target_val):
    evaluations = []
    for margin in SWEEP_MARGINS:
        ret, choices = margin_selected_return(q_val, legal_val, target_val, margin)
        overrides = int((choices != 0).sum())
        non_native_rate = float((choices != 0).mean())
        evaluations.append({
            "margin": margin,
            "val_selected_return": float(ret.mean()),
            "val_overrides": overrides,
            "val_non_native_rate": non_native_rate,
        })
    eligible = [row for row in evaluations if row["val_overrides"] > 0 and row["val_non_native_rate"] <= .85]
    if not eligible:
        eligible = [row for row in evaluations if row["val_overrides"] > 0] or evaluations
    chosen = max(eligible, key=lambda row: (row["val_selected_return"], -row["margin"]))
    return chosen, evaluations


def run_sweep(run_dir, ac_stage1_dir, output, *, data=None, attack_balanced=False):
    run_dir, ac_stage1_dir, output = Path(run_dir), Path(ac_stage1_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = data if data is not None else run_dir / "packed_round3"
    passive_stage1_dir = run_dir / "stage1_expanded"
    ac_gate = json.loads((ac_stage1_dir / "gate_19b.json").read_text(encoding="utf-8"))
    passive_gate = json.loads((passive_stage1_dir / "gate_17a.json").read_text(encoding="utf-8"))

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    protocol = dict(SWEEP_KWARGS)
    if attack_balanced:
        protocol.update(dense_tactical=False, attack_balanced=True)
    splits = load(data, device, dense_tactical=protocol["dense_tactical"], attack_balanced=attack_balanced)
    const_val_td = constant_baseline_td(splits)
    followup = load_followup_pairs(run_dir / "warmup_replay/follow_up")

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

    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    examples = []
    for entry in manifest["shards"]:
        if entry["split"] == "validation" and entry["round"] == 1:
            with np.load(data / entry["file"], allow_pickle=False) as source:
                for tick in (0, 15, 30):
                    examples.append(tuple(torch.from_numpy(source[key][0, tick:tick + 1])
                                          for key in ("history", "valid", "legal")))
        if len(examples) >= 6:
            break

    val_mask = masks["validation"]
    test_mask = masks["test"]
    val_hist, val_valid, val_legal = (coverage[k][val_mask].to(device) for k in ("history", "valid", "legal"))
    test_hist, test_valid, test_legal = (coverage[k][test_mask].to(device) for k in ("history", "valid", "legal"))

    members = {}
    alpha_zero_ablation = {}
    greedy_test_returns = {}
    gated_test_returns = {}

    for seed in SEEDS:
        ac_ckpt = ac_stage1_dir / f"seed_{seed}/epoch_{ac_gate['epochs']:03}.pt"
        passive_ckpt = passive_stage1_dir / f"seed_{seed}/epoch_{passive_gate['epochs']:03}.pt"
        for arm_label in SWEEP_ARMS:
            model_arm = "pretrained" if arm_label in ("ac_tactical", "passive_pretrained") else arm_label
            stage1_ckpt = ac_ckpt if arm_label == "ac_tactical" else passive_ckpt if arm_label == "passive_pretrained" else None
            name = f"{arm_label}_{seed}"
            candidates = []
            for alpha in DENSE_ALPHAS:
                cand_name = f"{name}_cql_{alpha}"
                cand_dir = output / "candidates" / cand_name
                summary_path = cand_dir / "training.json"
                if summary_path.exists() and not attack_balanced:
                    trained = json.loads(summary_path.read_text(encoding="utf-8"))
                else:
                    trained = run(
                        data, cand_dir, model_arm, seed, stage1_ckpt,
                        alpha_cql=alpha, splits=splits, resume=attack_balanced or cand_dir.exists(), **protocol,
                    )
                ep_stats = best_epoch_metrics(cand_dir)
                candidates.append({"candidate": cand_name, "alpha_cql": alpha, "dir": cand_dir, **trained, **ep_stats})

            zero_cand = next(row for row in candidates if row["alpha_cql"] == 0.)
            alpha_zero_ablation[name] = {
                "best_epoch": zero_cand["best_epoch"],
                "best_validation_td": zero_cand["best_validation_td"],
                "last_validation_td": zero_cand["last_validation_td"],
            }
            selected = min((row for row in candidates if row["alpha_cql"] > 0.),
                           key=lambda row: (row["best_validation_td"], row["alpha_cql"]))
            ckpt_path = Path(selected["dir"]) / "best.pt"
            saved = torch.load(ckpt_path, weights_only=True, map_location="cpu")
            model = PlayValue.from_checkpoint(saved).eval().to(device)
            with torch.inference_mode():
                q_val = model(val_hist, val_valid, val_legal)[0].cpu()
                q_test = model(test_hist, test_valid, test_legal)[0].cpu()

            chosen_margin, margin_sweep = select_validation_margin(q_val, coverage["legal"][val_mask], target[val_mask])
            gated_ret_test, gated_choices_test = margin_selected_return(
                q_test, coverage["legal"][test_mask], target[test_mask], chosen_margin["margin"],
            )
            full_gated = np.zeros(len(cov_rows))
            full_gated[test_mask] = gated_ret_test
            gated_test_returns[name] = full_gated

            ev = evaluate_model(ckpt_path, splits, followup, coverage, device)
            greedy_ret_full = ev.pop("coverage_test_selected_return")
            greedy_test_returns[name] = greedy_ret_full
            greedy_choices_test = gated_play(
                q_test, coverage["legal"][test_mask], torch.zeros(len(q_test), dtype=torch.long), 0.,
            ).numpy()

            export_dir = output / "exports" / name
            export_json = export_dir / "export.json"
            if export_json.exists():
                export_report = json.loads(export_json.read_text(encoding="utf-8"))
            else:
                export_report = export(PlayValue.from_checkpoint(saved).eval(), examples, export_dir, calls=300)
                export_report["checkpoint_sha256"] = checksum(ckpt_path)
                write_json(export_json, export_report)
            if (not export_report["parity_pass"] or export_report["standalone_q_ms_p50_p95_p99"][2] >= 2.5
                    or checksum(export_dir / "play_selector.onnx") != export_report["model_sha256"]
                    or checksum(ckpt_path) != export_report["checkpoint_sha256"]):
                raise ValueError(f"ONNX export failed parity or 2.5 ms p99 latency for {name}")

            members[name] = {
                "arm": arm_label,
                "seed": seed,
                "selected_alpha_cql": selected["alpha_cql"],
                "selected_margin": chosen_margin["margin"],
                "best_epoch": selected["best_epoch"],
                "total_epochs": selected["total_epochs"],
                "best_validation_td": selected["best_validation_td"],
                "last_validation_td": selected["last_validation_td"],
                "train_td_at_best": selected["train_td_at_best"],
                "checkpoint_sha256": checksum(ckpt_path),
                "margin_validation_sweep": margin_sweep,
                "greedy_test_non_native_rate": float((greedy_choices_test != 0).mean()),
                "gated_test_non_native_rate": float((gated_choices_test != 0).mean()),
                "gated_test_vs_native": coverage_interval(full_gated, cov_rows, test_mask),
                "gated_test_vs_play_mean": coverage_interval(full_gated - coverage["play_mean_ret"], cov_rows, test_mask),
                "export": export_report,
                "candidates_summary": [{
                    "candidate": row["candidate"], "alpha_cql": row["alpha_cql"],
                    "best_epoch": row["best_epoch"], "best_validation_td": row["best_validation_td"],
                    "last_validation_td": row["last_validation_td"],
                } for row in candidates],
                **ev,
            }
            print(
                f"[19C {name}] alpha={selected['alpha_cql']} margin={chosen_margin['margin']} "
                f"ep={selected['best_epoch']} val_td={selected['best_validation_td']:.5f} (const={const_val_td:.5f}) "
                f"term={ev['terminal_huber']:.5f} fu={ev['followup_direction_agreement']:.3f} "
                f"cov_agree={ev['coverage_test_metrics']['direction_agreement']:.3f} "
                f"greedy={ev['coverage_test_vs_native']['mean']:+.3f} "
                f"gated={members[name]['gated_test_vs_native']['mean']:+.3f} "
                f"p99={export_report['standalone_q_ms_p50_p95_p99'][2]:.3f}ms",
                flush=True,
            )

    contrasts = {}
    for seed in SEEDS:
        seed_contrasts = {}
        for mode_name, ret_map in (("greedy", greedy_test_returns), ("gated", gated_test_returns)):
            ac_ret = ret_map[f"ac_tactical_{seed}"]
            seed_contrasts[mode_name] = {
                f"ac_tactical_minus_{ctrl}": coverage_interval(ac_ret - ret_map[f"{ctrl}_{seed}"], cov_rows, test_mask)
                for ctrl in ("passive_pretrained", "random_encoder", "raw_state")
            }
        contrasts[str(seed)] = seed_contrasts

    summary = {
        "protocol": protocol,
        "transition_manifest_sha256": checksum(data / "manifest.json"),
        "alphas": list(DENSE_ALPHAS),
        "margins": list(SWEEP_MARGINS),
        "constant_baseline_validation_td": const_val_td,
        "alpha_zero_ablation": alpha_zero_ablation,
        "members": members,
        "paired_test_contrasts": contrasts,
        "onnx_all_pass": all(
            m["export"]["parity_pass"] and m["export"]["standalone_q_ms_p50_p95_p99"][2] < 2.5
            for m in members.values()
        ),
    }
    write_json(output / "summary.json", summary)
    print(f"Wrote {output / 'summary.json'} (onnx_all_pass={summary['onnx_all_pass']})", flush=True)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/issue17_conservative_v1"))
    parser.add_argument("--ac-stage1", type=Path, default=Path("outputs/issue19_stage19b_ac_stage1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/issue19_stage19c_sweep"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--attack-balanced", action="store_true")
    args = parser.parse_args()
    run_sweep(args.run, args.ac_stage1, args.output, data=args.data, attack_balanced=args.attack_balanced)


if __name__ == "__main__":
    main()
