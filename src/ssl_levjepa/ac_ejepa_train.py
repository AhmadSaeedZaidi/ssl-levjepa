"""Stage-1 (action-free) and Stage-2 (action-conditioned) training CLI for AC-EJEPA."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .ac_ejepa import (
    ACTION_DIM,
    ACEJEPAConfig,
    ActionConditionedEntityJEPA,
    RawStateScorer,
    SUPPORT_ACTIONS,
    composite_tactical_reward,
    jepa_latent_loss,
    latent_health_metrics,
    mirror_state,
    pairwise_counterfactual_ranking_loss,
    vicreg_regularization,
)
from .counterfactual_data import CounterfactualDataset, verify_counterfactual_corpus
from .experiment import write_json
from .state_pretraining import CONTEXT, ENTITIES, INPUTS, save_checkpoint


def _amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def stage1_step(
    model: ActionConditionedEntityJEPA,
    obs_ctx: torch.Tensor,
    obs_fut_windows: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    lambda_reg: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single Stage-1 action-free Entity-JEPA step (EMA latent prediction + VICReg)."""
    out = model(obs_ctx, valid_mask, action=None)
    bsz, horizons, steps, num_e, feat = obs_fut_windows.shape
    with torch.no_grad():
        flat_fut = obs_fut_windows.reshape(bsz * horizons, steps, num_e, feat)
        flat_mask = valid_mask[:, None, :].expand(bsz, horizons, num_e).reshape(bsz * horizons, num_e)
        z_tgt = model.encode_target(flat_fut, flat_mask).reshape(bsz, horizons, num_e, -1)

    loss_jepa = jepa_latent_loss(out["z_pred"], z_tgt, valid_mask)
    loss_reg = vicreg_regularization(out["z_ctx"], valid_mask)
    total = loss_jepa + lambda_reg * loss_reg
    health = latent_health_metrics(out["z_ctx"], valid_mask)
    return total, {
        "loss": float(total.detach().item()),
        "jepa": float(loss_jepa.detach().item()),
        "reg": float(loss_reg.detach().item()),
        **health,
    }


def stage2_step(
    model: ActionConditionedEntityJEPA | RawStateScorer,
    batch_data: dict[str, torch.Tensor],
    *,
    lambda_jepa: float = 0.5,
    lambda_reg: float = 0.05,
    lambda_val: float = 1.0,
    lambda_rank: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Single Stage-2 paired counterfactual post-training step (JEPA + value + pairwise ranking)."""
    obs_hist = batch_data["obs_hist"]                # (B, K, T, E, F)
    obs_fut_win = batch_data["obs_fut_windows"]      # (B, K, H, T, E, F)
    valid_mask = batch_data["valid_mask"]            # (B, K, E)
    actions = batch_data["actions"]                  # (B, K, Da)
    actor_index = batch_data["actor_index"]          # (B, K)
    outcomes = batch_data["outcomes"]                # (B, K, 8)
    xg_proxy = batch_data["xg_proxy"]                # (B, K)

    bsz, k, steps, num_e, feat = obs_hist.shape
    flat_hist = obs_hist.reshape(bsz * k, steps, num_e, feat)
    flat_mask = valid_mask.reshape(bsz * k, num_e)
    flat_act = actions.reshape(bsz * k, -1)
    flat_actor = actor_index.reshape(bsz * k)

    out = model(flat_hist, flat_mask, action=flat_act, actor_index=flat_actor)

    # Binary outcomes: [executed, pass_completed, shot_2_5s, same_pos_shot, turnover] -> indices (0, 1, 2, 3, 5)
    bin_targets = outcomes[..., [0, 1, 2, 3, 5]].reshape(bsz * k, 5)
    cont_targets = torch.stack((xg_proxy, outcomes[..., 6], outcomes[..., 7]), dim=-1).reshape(bsz * k, 3)
    rewards = composite_tactical_reward(outcomes, xg_proxy)  # (B, K)

    loss_bin = F.binary_cross_entropy_with_logits(out["binary_logits"].float(), bin_targets)
    loss_cont = F.huber_loss(out["cont_preds"].float(), cont_targets, delta=0.5)
    loss_val_scalar = F.huber_loss(out["value"].float(), rewards.reshape(bsz * k), delta=0.5)
    loss_value = loss_bin + 0.5 * loss_cont + loss_val_scalar

    pred_values = out["value"].float().reshape(bsz, k)
    loss_rank = pairwise_counterfactual_ranking_loss(pred_values, rewards)

    total = lambda_val * loss_value + lambda_rank * loss_rank
    metrics = {
        "value_loss": float(loss_value.detach().item()),
        "rank_loss": float(loss_rank.detach().item()),
    }

    if isinstance(model, ActionConditionedEntityJEPA):
        horizons = obs_fut_win.shape[2]
        with torch.no_grad():
            flat_fut = obs_fut_win.reshape(bsz * k * horizons, steps, num_e, feat)
            fut_mask = flat_mask[:, None, :].expand(bsz * k, horizons, num_e).reshape(bsz * k * horizons, num_e)
            z_tgt = model.encode_target(flat_fut, fut_mask).reshape(bsz * k, horizons, num_e, -1)
        loss_jepa = jepa_latent_loss(out["z_pred"], z_tgt, flat_mask)
        loss_reg = vicreg_regularization(out["z_ctx"], flat_mask)
        total = total + lambda_jepa * loss_jepa + lambda_reg * loss_reg
        metrics["jepa_loss"] = float(loss_jepa.detach().item())
        metrics["reg_loss"] = float(loss_reg.detach().item())

    metrics["loss"] = float(total.detach().item())
    return total, metrics


def build_variant(variant: str, cfg: ACEJEPAConfig, checkpoint: Path | None, device: torch.device) -> nn.Module:
    """Construct matched experimental variants: pretrained, random_encoder, or raw_state."""
    if variant == "raw_state":
        return RawStateScorer(cfg).to(device)
    model = ActionConditionedEntityJEPA(cfg).to(device)
    if variant == "pretrained":
        if checkpoint is None:
            raise ValueError("variant='pretrained' requires a Stage-1 checkpoint")
        state = torch.load(checkpoint, weights_only=True, map_location=device)
        model.load_state_dict(state["model"], strict=False)
    elif variant == "random_encoder":
        model.freeze_encoder()
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return model


def train_stage2(
    dataset_root: Path,
    output: Path,
    *,
    variant: str = "pretrained",
    checkpoint: Path | None = None,
    seeds: list[int] = [11, 29, 47],
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 3e-4,
    encoder_lr_scale: float = 0.0,
    d_model: int = 192,
    device_name: str = "cuda",
    compile_model: bool = False,
) -> list[dict]:
    """Train Stage-2 counterfactual scorer across seeds with strict corpus verification."""
    verify_counterfactual_corpus(dataset_root)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    amp_dtype = _amp_dtype(device)
    use_amp = device.type == "cuda"
    use_scaler = use_amp and amp_dtype == torch.float16

    train_ds = CounterfactualDataset(dataset_root, "train", mirror_prob=0.5)
    val_ds = CounterfactualDataset(dataset_root, "validation", mirror_prob=0.0)
    output.mkdir(parents=True, exist_ok=True)
    cfg = ACEJEPAConfig(d_model=d_model)
    summaries = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        seed_dir = output / f"{variant}_seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        model = build_variant(variant, cfg, checkpoint, device)
        if isinstance(model, ActionConditionedEntityJEPA):
            if encoder_lr_scale <= 0.0:
                model.freeze_encoder()
                param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
            else:
                model.unfreeze_encoder()
                enc_ids = {id(p) for p in model.context_encoder.parameters()}
                param_groups = [
                    {"params": [p for p in model.parameters() if p.requires_grad and id(p) in enc_ids],
                     "lr": lr * encoder_lr_scale},
                    {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids],
                     "lr": lr},
                ]
        else:
            param_groups = [{"params": model.parameters(), "lr": lr}]

        train_model = torch.compile(model) if (compile_model and hasattr(torch, "compile")) else model
        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        best_val = float("inf")
        history = []
        for epoch in range(1, epochs + 1):
            t0 = perf_counter()
            train_model.train()
            tr_losses = []
            for batch_data in train_loader:
                batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch_data.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    loss, _ = stage2_step(train_model, batch_dev)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                if isinstance(model, ActionConditionedEntityJEPA) and encoder_lr_scale > 0.0:
                    model.update_target_encoder(momentum=0.996)
                tr_losses.append(float(loss.detach().item()))

            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch_data in val_loader:
                    batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch_data.items()}
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        vloss, _ = stage2_step(model, batch_dev)
                    val_losses.append(float(vloss.item()))

            mean_tr = float(np.mean(tr_losses))
            mean_val = float(np.mean(val_losses))
            history.append({"epoch": epoch, "train_loss": mean_tr, "val_loss": mean_val, "seconds": perf_counter() - t0})
            if mean_val < best_val:
                best_val = mean_val
                save_checkpoint(
                    seed_dir / "best.pt",
                    {"model": model.state_dict(), "config": cfg.to_dict(), "variant": variant, "seed": seed, "epoch": epoch},
                )
        write_json(seed_dir / "history.json", history)
        summaries.append({"variant": variant, "seed": seed, "best_val_loss": best_val})
    write_json(output / f"{variant}_summary.json", summaries)
    return summaries


def run_smoke(device_name: str = "cpu") -> dict[str, float]:
    """Fast synthetic end-to-end smoke check (Stage-1 + Stage-2 + mirror symmetry)."""
    device = torch.device(device_name)
    cfg = ACEJEPAConfig(d_model=64, n_heads=4, encoder_layers=2, predictor_layers=1)
    model = ActionConditionedEntityJEPA(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    bsz, k, horizons = 4, len(SUPPORT_ACTIONS), len(cfg.horizons)
    obs_ctx = torch.randn(bsz, CONTEXT, ENTITIES, INPUTS, device=device)
    obs_ctx[:, :, 1:7, 9] = 1.0
    obs_ctx[:, :, 7:, 9] = -1.0
    obs_fut = torch.randn(bsz, horizons, CONTEXT, ENTITIES, INPUTS, device=device)
    mask = torch.ones(bsz, ENTITIES, dtype=torch.bool, device=device)

    opt.zero_grad()
    loss1, m1 = stage1_step(model, mirror_state(obs_ctx), obs_fut, mask)
    loss1.backward()
    opt.step()
    model.update_target_encoder(0.99)

    batch_s2 = {
        "obs_hist": obs_ctx[:, None].expand(bsz, k, -1, -1, -1).contiguous(),
        "obs_fut_windows": obs_fut[:, None].expand(bsz, k, -1, -1, -1, -1).contiguous(),
        "valid_mask": mask[:, None].expand(bsz, k, -1).contiguous(),
        "actions": torch.randn(bsz, k, ACTION_DIM, device=device),
        "actor_index": torch.ones(bsz, k, dtype=torch.long, device=device),
        "outcomes": torch.rand(bsz, k, 8, device=device).round(),
        "xg_proxy": torch.rand(bsz, k, device=device),
    }
    opt.zero_grad()
    loss2, m2 = stage2_step(model, batch_s2)
    loss2.backward()
    opt.step()
    return {"stage1_loss": m1["loss"], "stage1_rank": m1["effective_rank"], "stage2_loss": m2["loss"]}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke", help="Run a fast synthetic Stage-1 + Stage-2 check")
    smoke.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    s2 = sub.add_parser("stage2", help="Train Stage-2 AC-EJEPA on a verified counterfactual corpus")
    s2.add_argument("--dataset", required=True, type=Path)
    s2.add_argument("--output", required=True, type=Path)
    s2.add_argument("--variant", choices=("pretrained", "random_encoder", "raw_state"), default="pretrained")
    s2.add_argument("--checkpoint", type=Path)
    s2.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    s2.add_argument("--epochs", type=int, default=40)
    s2.add_argument("--batch-size", type=int, default=64)
    s2.add_argument("--lr", type=float, default=3e-4)
    s2.add_argument("--encoder-lr-scale", type=float, default=0.0)
    s2.add_argument("--d-model", type=int, default=192)
    s2.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    s2.add_argument("--compile", action="store_true")

    args = parser.parse_args()
    if args.command == "smoke":
        print(run_smoke(args.device))
    else:
        train_stage2(
            args.dataset,
            args.output,
            variant=args.variant,
            checkpoint=args.checkpoint,
            seeds=args.seeds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            encoder_lr_scale=args.encoder_lr_scale,
            d_model=args.d_model,
            device_name=args.device,
            compile_model=args.compile,
        )


if __name__ == "__main__":
    main()
