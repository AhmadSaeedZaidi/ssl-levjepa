"""Action-conditioned tactical Stage-1 Entity-JEPA pretraining and qualification."""
from argparse import ArgumentParser
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ac_ejepa import (ARCHITECTURE_PRESETS, CONTEXT, EntityEncoder, KINEMATIC_TARGET_CHANNELS,
                       ema_momentum, masked_variance_covariance, variance_covariance)
from .conservative_slate import coverage_interval, probe_metrics, read_qualified_slates, selected_return
from .entity_data import HORIZON_TICKS, PLAY_FEATURES, mirror_batch
from .entity_probe import ridge
from .experiment import checksum, write_json
from .multi_arena_stage1 import label_future
from .play_data import CONSERVATIVE_REWARD_WEIGHTS, DENSE_TACTICAL_REWARD_WEIGHTS
from .play_learning import PLAYS, PlayValue, load_stage1, pooled_play_state, structured_entity_pool
from .structured_play_ablation import RIDGE_ALPHAS, load_followup_pairs, ridge_with_alpha
from .train_entity import SEEDS, latent_statistics, learning_rate_at_step


TACTICAL_CHANNELS = 5  # progression, lane_gain, shot_xg, turnover, opponent_shot
HORIZONS = (1, 3)      # +500 ms, +1500 ms decision ticks
MAX_TICK = 27          # t in 0..26 ensures t+3 <= 29 < 31 states and t+2 < 30 rewards
GAMMA = .97
MIRROR_ACTIONS = (0, 1, 3, 2, 4, 5)


class ActionConditionedPlayJEPA(nn.Module):
    """Multi-arena Stage-1 Entity-JEPA conditioned on the executed Sumatra play."""

    def __init__(self, features=len(PLAY_FEATURES), *, width=96, heads=4, layers=3, feedforward=256):
        super().__init__()
        self.encoder = EntityEncoder(features, width=width, heads=heads, layers=layers, feedforward=feedforward)
        self.target_encoder = deepcopy(self.encoder).requires_grad_(False)
        self.play_embed = nn.Embedding(len(PLAYS), width)
        self.horizon_embed = nn.Embedding(len(HORIZONS), width)
        self.predictor = nn.Sequential(nn.Linear(4 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.kinematic_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(KINEMATIC_TARGET_CHANNELS)))
        self.future_tactical = nn.Sequential(
            nn.LayerNorm(4 * width), nn.Linear(4 * width, width), nn.GELU(), nn.Linear(width, TACTICAL_CHANNELS),
        )
        self.current_tactical = nn.Sequential(
            nn.LayerNorm(5 * width), nn.Linear(5 * width, width), nn.GELU(), nn.Linear(width, TACTICAL_CHANNELS),
        )

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def forward(self, history, valid, action):
        entities, scene = self.encoder(history, valid)
        play_emb = self.play_embed(action)
        batch, count, _ = entities.shape
        play_grid = play_emb[:, None, None].expand(batch, len(HORIZONS), count, -1)
        horizon_grid = self.horizon_embed.weight[None, :, None].expand(batch, -1, count, -1)
        source = entities[:, None].expand(-1, len(HORIZONS), -1, -1)
        scene_grid = scene[:, None, None].expand_as(source)
        pred = self.predictor(torch.cat((source, scene_grid, play_grid, horizon_grid), dim=-1))
        pred = pred.masked_fill(~valid[:, None, :, None], 0.)
        future_pool = structured_entity_pool(pred[:, 1], history, valid)
        current_pool = structured_entity_pool(entities, history, valid)
        future_tactical_pred = self.future_tactical(future_pool)
        current_tactical_pred = self.current_tactical(torch.cat((current_pool, play_emb), dim=-1))
        return pred, entities, scene, future_tactical_pred, current_tactical_pred

    @torch.no_grad()
    def targets(self, future_windows, valid):
        batch, horizons, ticks, count, features = future_windows.shape
        if horizons != len(HORIZONS):
            raise ValueError(f"Expected {len(HORIZONS)} future horizons, got {horizons}")
        mask = valid[:, None].expand(-1, horizons, -1).reshape(batch * horizons, count)
        target, _ = self.target_encoder(future_windows.reshape(batch * horizons, ticks, count, features), mask)
        return target.reshape(batch, horizons, count, -1)

    @torch.no_grad()
    def update_target(self, momentum):
        if not 0 <= momentum <= 1:
            raise ValueError("Invalid EMA momentum")
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters(), strict=True):
            target.lerp_(online, 1 - momentum)


def ac_tactical_loss(model, pred, target, entities, scene, future_windows, valid,
                     future_tactical_pred, current_tactical_pred, dense_targets, *,
                     reg_weight=.10, aux_kinematic_weight=.25, aux_tactical_weight=.50):
    """Joint JEPA latent, VICReg, kinematic decode, and 5-channel dense tactical loss."""
    pred_error = F.smooth_l1_loss(
        F.layer_norm(pred.float(), (pred.shape[-1],)),
        F.layer_norm(target.detach().float(), (target.shape[-1],)),
        reduction="none",
    )
    weights = valid[:, None, :, None].expand_as(pred_error)
    latent_loss = (pred_error * weights).sum() / weights.sum().clamp_min(1)

    entity_var, entity_cov = masked_variance_covariance(entities, valid)
    scene_var, scene_cov = variance_covariance(scene)
    ball_var, ball_cov = variance_covariance(entities[:, 0])
    variance = entity_var + scene_var + ball_var
    covariance = entity_cov + scene_cov + ball_cov

    decoded = model.kinematic_head(pred.float())
    truth = future_windows[:, :, -1, :, list(KINEMATIC_TARGET_CHANNELS)].float()
    per_entity = F.smooth_l1_loss(decoded, truth, reduction="none", beta=.10).mean(dim=-1)
    kin_weights = valid[:, None, :].float().expand_as(per_entity).clone()
    kin_weights[:, :, 0] *= 2.0
    kinematic_loss = (per_entity * kin_weights).sum() / kin_weights.sum().clamp_min(1.)

    tactical_loss = (
        .5 * F.smooth_l1_loss(future_tactical_pred.float(), dense_targets.float(), beta=.25)
        + .5 * F.smooth_l1_loss(current_tactical_pred.float(), dense_targets.float(), beta=.25)
    )
    total = (
        latent_loss
        + reg_weight * (variance + .04 * covariance)
        + aux_kinematic_weight * kinematic_loss
        + aux_tactical_weight * tactical_loss
    )
    return total, {
        "latent": latent_loss.detach(),
        "variance": variance.detach(),
        "covariance": covariance.detach(),
        "kinematic": kinematic_loss.detach(),
        "tactical": tactical_loss.detach(),
    }


def mirror_ac_batch(history, future_windows, action, reflection):
    """Apply matched pitch centerline reflection across context, future windows, and play action."""
    history, future_windows = mirror_batch(history, future_windows, reflection)
    mirror_map = torch.tensor(MIRROR_ACTIONS, device=action.device, dtype=action.dtype)
    action = torch.where(reflection, mirror_map[action], action)
    return history, future_windows, action


def load_ac_transitions(data, device):
    """Load packed_round3 episodes into compact device tensors preserving session splits."""
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["schema"] != "play-transitions-v2"
            or manifest.get("reward_term_fields") != list(CONSERVATIVE_REWARD_WEIGHTS)):
        raise ValueError("Action-conditioned Stage-1 requires play-transitions-v2 shards with reward_terms")
    discounts = np.asarray([1., GAMMA, GAMMA ** 2], dtype=np.float32)[:, None]
    splits = {name: {"history": [], "valid": [], "action": [], "dense_targets": [], "division": []}
              for name in ("train", "validation")}
    sessions, episodes = set(), set()
    for shard in manifest["shards"]:
        split = shard["split"]
        path = data / shard["file"]
        identities = shard["episode_ids"]
        if (split not in splits or shard["name"] in sessions or len(set(identities)) != len(identities)
                or episodes.intersection(identities) or checksum(path) != shard["sha256"]):
            raise ValueError(f"Invalid action-conditioned training shard {shard['name']}")
        sessions.add(shard["name"])
        episodes.update(identities)
        with np.load(path, allow_pickle=False) as source:
            if source["episode_id"].tolist() != identities:
                raise ValueError(f"Action-conditioned training shard episode IDs changed for {shard['name']}")
            hist = source["history"].astype(np.float16)
            valid = source["valid"]
            action = source["action"][:, :MAX_TICK]
            terms = source["reward_terms"][:, :, :TACTICAL_CHANNELS]
        targets = np.stack([
            (terms[:, t:t + 3] * discounts[None]).sum(axis=1) for t in range(MAX_TICK)
        ], axis=1).astype(np.float32)
        bucket = splits[split]
        bucket["history"].append(hist)
        bucket["valid"].append(valid)
        bucket["action"].append(action)
        bucket["dense_targets"].append(targets)
        bucket["division"].extend([shard["division"]] * len(hist))
    result = {}
    for split, bucket in splits.items():
        result[split] = {
            "history": torch.from_numpy(np.concatenate(bucket["history"], axis=0)).to(device),
            "valid": torch.from_numpy(np.concatenate(bucket["valid"], axis=0)).to(device),
            "action": torch.from_numpy(np.concatenate(bucket["action"], axis=0)).to(device),
            "dense_targets": torch.from_numpy(np.concatenate(bucket["dense_targets"], axis=0)).to(device),
            "division": bucket["division"],
        }
    return result, checksum(manifest_path)


def train_seed(data, output, seed, *, splits=None, manifest_sha=None, epochs=60, batch_size=256,
               lr=1e-3, weight_decay=.01, reg_weight=.10, aux_kinematic_weight=.25, aux_tactical_weight=.50):
    if seed not in SEEDS or epochs < 1 or batch_size < 2:
        raise ValueError("Invalid AC Stage-1 seed, epochs, or batch size")
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "training_result.json"
    final_ckpt = output / f"epoch_{epochs:03d}.pt"
    if result_path.exists() and final_ckpt.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    if splits is None:
        splits, manifest_sha = load_ac_transitions(data, device)
    arch = ARCHITECTURE_PRESETS["compact"]
    torch.manual_seed(seed)
    model = ActionConditionedPlayJEPA(len(PLAY_FEATURES), **arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext()

    n_train = splits["train"]["action"].numel()
    steps_per_epoch = (n_train + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_epoch
    step = 0
    started = perf_counter()
    epochs_logged = []

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, epochs + 1):
        epoch_started = perf_counter()
        metrics = {}
        for split_name in ("train", "validation"):
            training = split_name == "train"
            rows = splits[split_name]
            n_items = rows["action"].numel()
            order = torch.randperm(n_items, device=device) if training else torch.arange(n_items, device=device)
            model.train(training)
            total_loss = 0.
            samples = 0
            term_totals = {"latent": 0., "variance": 0., "covariance": 0., "kinematic": 0., "tactical": 0.}
            ball_latents = []
            for idx in order.split(batch_size):
                if len(idx) < 2:
                    continue
                ep, tick = idx // MAX_TICK, idx % MAX_TICK
                h_t = rows["history"][ep, tick].float()
                v_t = rows["valid"][ep, tick]
                a_t = rows["action"][ep, tick]
                fut = torch.stack((rows["history"][ep, tick + HORIZONS[0]],
                                   rows["history"][ep, tick + HORIZONS[1]]), dim=1).float()
                dense_y = rows["dense_targets"][ep, tick]
                if training:
                    reflect = torch.rand(len(idx), device=device) < .5
                    h_t, fut, a_t = mirror_ac_batch(h_t, fut, a_t, reflect)
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training):
                    with amp():
                        pred, entities, scene, fut_tac, cur_tac = model(h_t, v_t, a_t)
                        target = model.targets(fut, v_t)
                    loss, terms = ac_tactical_loss(
                        model, pred, target, entities, scene, fut, v_t, fut_tac, cur_tac, dense_y,
                        reg_weight=reg_weight, aux_kinematic_weight=aux_kinematic_weight,
                        aux_tactical_weight=aux_tactical_weight,
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss in AC Stage-1 {split_name} epoch {epoch}")
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate_at_step(lr, step, total_steps, True)
                    optimizer.step()
                    step += 1
                    model.update_target(ema_momentum(step, total_steps))
                else:
                    ball_latents.append(entities[:, 0].detach().float().cpu())
                bs = len(idx)
                samples += bs
                total_loss += loss.item() * bs
                for key in term_totals:
                    term_totals[key] += float(terms[key]) * bs
            metrics[split_name] = {
                "samples": samples,
                "loss": total_loss / samples,
                "loss_terms": {k: v / samples for k, v in term_totals.items()},
            }
            if ball_latents:
                metrics[split_name]["ball_latent"] = latent_statistics(torch.cat(ball_latents))
        metrics["epoch"] = epoch
        metrics["lr"] = optimizer.param_groups[0]["lr"]
        metrics["epoch_seconds"] = perf_counter() - epoch_started
        epochs_logged.append(metrics)
        write_json(output / "epochs.json", epochs_logged)
        print(
            f"[AC-Stage1 seed={seed} ep={epoch:02d}/{epochs}] "
            f"tr={metrics['train']['loss']:.4f} val={metrics['validation']['loss']:.4f} "
            f"(lat={metrics['validation']['loss_terms']['latent']:.4f}, "
            f"kin={metrics['validation']['loss_terms']['kinematic']:.4f}, "
            f"tac={metrics['validation']['loss_terms']['tactical']:.4f}, "
            f"ball_std={metrics['validation']['ball_latent']['min_dim_std']:.3f}) "
            f"({metrics['epoch_seconds']:.1f}s)",
            flush=True,
        )

    payload = {
        "model": model.state_dict(),
        "features": list(PLAY_FEATURES),
        "seed": seed,
        "epoch": epochs,
        "architecture": arch,
        "manifest_sha256": manifest_sha,
        "stage1_type": "ac_tactical_play_jepa",
    }
    tmp_ckpt = output / f".epoch_{epochs:03d}.pt.partial"
    torch.save(payload, tmp_ckpt)
    tmp_ckpt.replace(final_ckpt)
    summary = {
        "seed": seed,
        "epochs": epochs,
        "checkpoint": str(final_ckpt),
        "checkpoint_sha256": checksum(final_ckpt),
        "wall_seconds": perf_counter() - started,
        "final_train": epochs_logged[-1]["train"],
        "final_validation": epochs_logged[-1]["validation"],
        "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved() if cuda else 0,
    }
    write_json(result_path, summary)
    return summary


@torch.inference_mode()
def encoder_forecast_features(data, entries, encoder, device):
    """Read out [ball_token, opp_mean_token] directly from EntityEncoder for apples-to-apples probes."""
    features, targets = [], []
    for entry in entries:
        with np.load(data / entry["file"], allow_pickle=False) as source:
            state, masks, fields = (source[key] for key in ("state", "valid", "field_size_m"))
        grid = np.linspace(0, state.shape[1] - CONTEXT - HORIZON_TICKS[-1], 8, dtype=np.int64)
        ids, starts = np.repeat(np.arange(len(state)), len(grid)), np.tile(grid, len(state))
        for offset in range(0, len(ids), 128):
            ep, start = ids[offset:offset + 128], starts[offset:offset + 128]
            history = state[ep[:, None], start[:, None] + np.arange(CONTEXT)]
            mask = torch.from_numpy(masks[ep]).to(device)
            entities, _ = encoder(torch.from_numpy(history).float().to(device), mask)
            opponent = torch.from_numpy(history[:, -1, :, 20] > .5).to(device) & mask
            opp_mean = (entities * opponent[..., None]).sum(1) / opponent.sum(1, keepdim=True).clamp_min(1)
            features.append(torch.cat((entities[:, 0], opp_mean), dim=-1).cpu().numpy())
            actual = state[ep, start + CONTEXT - 1 + HORIZON_TICKS[-1]]
            targets.append(label_future(actual, fields[ep], masks[ep]))
    return np.concatenate(features), np.concatenate(targets)


@torch.inference_mode()
def encode_transitions(rows, encoder, device, *, raw=False):
    """Extract frozen features + action one-hot for dense tactical consequence probes."""
    n_ep, _, _, n_ent, _ = rows["history"].shape
    h_flat = rows["history"][:, :MAX_TICK].reshape(n_ep * MAX_TICK, CONTEXT, n_ent, len(PLAY_FEATURES))
    v_flat = rows["valid"][:, :MAX_TICK].reshape(n_ep * MAX_TICK, n_ent)
    a_flat = rows["action"].reshape(n_ep * MAX_TICK)
    feats, ball_tokens, scene_tokens = [], [], []
    for h_b, v_b in zip(h_flat.split(512), v_flat.split(512), strict=True):
        h_f = h_b.float()
        if raw:
            feats.append(pooled_play_state(h_f, v_b).cpu())
        else:
            ent, scn = encoder(h_f, v_b)
            feats.append(structured_entity_pool(ent, h_f, v_b).cpu())
            ball_tokens.append(ent[:, 0].cpu())
            scene_tokens.append(scn.cpu())
    x = torch.cat(feats, dim=0)
    action_oh = F.one_hot(a_flat.cpu(), len(PLAYS)).float()
    x_with_action = torch.cat((x, action_oh), dim=-1).numpy().astype(np.float64)
    y = rows["dense_targets"].reshape(n_ep * MAX_TICK, TACTICAL_CHANNELS).cpu().numpy().astype(np.float64)
    ball = torch.cat(ball_tokens, dim=0) if ball_tokens else None
    scene = torch.cat(scene_tokens, dim=0) if scene_tokens else None
    return x_with_action, y, ball, scene


@torch.inference_mode()
def world_model_scores(model, history, valid):
    """Score all six plays zero-shot by weighting the 5 predicted dense tactical terms."""
    weights = torch.tensor(
        [DENSE_TACTICAL_REWARD_WEIGHTS[name] for name in list(CONSERVATIVE_REWARD_WEIGHTS)[:TACTICAL_CHANNELS]],
        dtype=torch.float32,
        device=history.device,
    )
    scores = []
    for play_idx in range(len(PLAYS)):
        action = torch.full((len(history),), play_idx, dtype=torch.long, device=history.device)
        _, _, _, fut_tac, cur_tac = model(history, valid, action)
        scores.append((.5 * (fut_tac + cur_tac)) @ weights)
    return torch.stack(scores, dim=-1)


@torch.inference_mode()
def qualify_ac_stage1(splits, stage1_data, passive_stage1, ac_stage1_dir, coverage_slates_dir, epochs, device,
                      *, followup_dir=None):
    stage1_manifest = json.loads((stage1_data / "manifest.json").read_text(encoding="utf-8"))
    passive_gate = json.loads((passive_stage1 / "gate_17a.json").read_text(encoding="utf-8"))
    cov_rows = read_qualified_slates(coverage_slates_dir)
    cov_masks = {split: np.asarray([row["split"] == split for row in cov_rows]) for split in ("train", "validation", "test")}
    cov_target = np.asarray([row["target"] for row in cov_rows], dtype=float)
    cov_hist = torch.from_numpy(np.stack([row["history"] for row in cov_rows])).float().to(device)
    cov_valid = torch.from_numpy(np.stack([row["valid"] for row in cov_rows])).to(device)
    cov_play_mean_pred = np.broadcast_to(cov_target[cov_masks["train"]].mean(axis=0), cov_target.shape)
    cov_play_mean_ret = selected_return(cov_play_mean_pred, cov_target)
    followup = load_followup_pairs(followup_dir) if followup_dir is not None and followup_dir.exists() else None

    val_divisions = np.repeat(np.asarray(splits["validation"]["division"]), MAX_TICK)

    def tune_cov(features):
        best = None
        for alpha in RIDGE_ALPHAS:
            pred = ridge_with_alpha(features, cov_target, cov_masks["train"], alpha)
            val_m = probe_metrics(pred[cov_masks["validation"]], cov_target[cov_masks["validation"]])
            if best is None or val_m["rmse"] < best["val_rmse"]:
                test_m = probe_metrics(pred[cov_masks["test"]], cov_target[cov_masks["test"]])
                ret = selected_return(pred, cov_target)
                best = {
                    "alpha": alpha,
                    "val_rmse": val_m["rmse"],
                    "test_rmse": test_m["rmse"],
                    "test_direction_agreement": test_m["direction_agreement"],
                    "test_vs_native": coverage_interval(ret, cov_rows, cov_masks["test"]),
                    "test_vs_play_mean": coverage_interval(ret - cov_play_mean_ret, cov_rows, cov_masks["test"]),
                }
        return best

    # Raw state baseline for dense tactical probe and coverage_slates
    raw_tr_x, raw_tr_y, _, _ = encode_transitions(splits["train"], None, device, raw=True)
    raw_va_x, raw_va_y, _, _ = encode_transitions(splits["validation"], None, device, raw=True)
    raw_pred = ridge(raw_tr_x, raw_tr_y, raw_va_x)
    raw_tac_rmse = float(np.sqrt(np.square(raw_pred - raw_va_y).mean()))
    raw_cov = pooled_play_state(cov_hist.cpu(), cov_valid.cpu()).numpy().astype(float)

    seeds_report = {}
    for seed in SEEDS:
        seed_report = {}
        ac_ckpt = ac_stage1_dir / f"seed_{seed}" / f"epoch_{epochs:03d}.pt"
        pas_ckpt = passive_stage1 / f"seed_{seed}" / f"epoch_{passive_gate['epochs']:03d}.pt"
        encoders = {}

        for arm_name, ckpt in (("random_encoder", None), ("passive_pretrained", pas_ckpt), ("ac_tactical_pretrained", ac_ckpt)):
            torch.manual_seed(seed)
            enc = PlayValue().backbone.eval().to(device)
            if ckpt is not None:
                load_stage1(enc, ckpt, seed)
                enc.to(device)
            encoders[arm_name] = enc

            # 1. Latent health on packed_round3 validation (Div A & Div B)
            tr_x, tr_y, _, _ = encode_transitions(splits["train"], enc, device)
            va_x, va_y, va_ball, va_scene = encode_transitions(splits["validation"], enc, device)
            tac_pred = ridge(tr_x, tr_y, va_x)
            tac_rmse = float(np.sqrt(np.square(tac_pred - va_y).mean()))
            tac_per_ch = np.sqrt(np.square(tac_pred - va_y).mean(axis=0)).tolist()

            health = {}
            for div in ("DIV_A", "DIV_B"):
                m = val_divisions == div
                b_stats = latent_statistics(va_ball[m])
                s_stats = latent_statistics(va_scene[m])
                health[div] = {
                    "ball_min_dim_std": b_stats["min_dim_std"],
                    "ball_effective_rank": b_stats["effective_rank"],
                    "scene_min_dim_std": s_stats["min_dim_std"],
                    "scene_effective_rank": s_stats["effective_rank"],
                }

            # 2. 1s ball & lane forecast RMSE on stage1_expanded_data
            forecasts = {}
            for div in ("DIV_A", "DIV_B"):
                tr_entries = [e for e in stage1_manifest["shards"] if e["division"] == div and e["split"] == "train"]
                va_entries = [e for e in stage1_manifest["shards"] if e["division"] == div and e["split"] == "validation"]
                fx_tr, fy_tr = encoder_forecast_features(stage1_data, tr_entries, enc, device)
                fx_va, fy_va = encoder_forecast_features(stage1_data, va_entries, enc, device)
                f_pred = ridge(fx_tr, fy_tr, fx_va)
                f_err = np.square(f_pred - fy_va)
                forecasts[div] = {
                    "ball_rmse_m": float(np.sqrt(f_err[:, :2].sum(-1).mean())),
                    "lane_rmse_m": float(np.sqrt(f_err[:, 2].mean())),
                }

            # 3. coverage_slates validation-tuned Ridge probe
            cov_ent, _ = enc(cov_hist, cov_valid)
            cov_struct = structured_entity_pool(cov_ent, cov_hist, cov_valid).cpu().numpy().astype(float)

            seed_report[arm_name] = {
                "checkpoint_sha256": checksum(ckpt) if ckpt is not None else None,
                "latent_health": health,
                "forecasts_1s": forecasts,
                "dense_tactical_val_rmse": tac_rmse,
                "dense_tactical_val_rmse_by_channel": tac_per_ch,
                "coverage_ridge_structured": tune_cov(cov_struct),
            }

        ac_model = ActionConditionedPlayJEPA(len(PLAY_FEATURES), **ARCHITECTURE_PRESETS["compact"]).eval().to(device)
        ac_model.load_state_dict(torch.load(ac_ckpt, weights_only=True, map_location="cpu")["model"], strict=True)
        test_mask = cov_masks["test"]
        q_cov_wm = world_model_scores(ac_model, cov_hist[test_mask], cov_valid[test_mask]).cpu().numpy()
        pred_cov_wm = q_cov_wm[:, 1:] - q_cov_wm[:, :1]
        full_wm = np.zeros_like(cov_target)
        full_wm[test_mask] = pred_cov_wm
        wm_ret = selected_return(full_wm, cov_target)
        wm_report = {
            "coverage_test_metrics": probe_metrics(pred_cov_wm, cov_target[test_mask]),
            "coverage_test_vs_native": coverage_interval(wm_ret, cov_rows, test_mask),
            "coverage_test_vs_play_mean": coverage_interval(wm_ret - cov_play_mean_ret, cov_rows, test_mask),
        }
        if followup is not None:
            q_fu = world_model_scores(ac_model, followup["history"].to(device), followup["valid"].to(device)).cpu().numpy()
            diffs = np.asarray([q_fu[i, row["play"]] - q_fu[i, 0] for i, row in enumerate(followup["evidence"])])
            deltas = np.asarray([row["return_delta"] for row in followup["evidence"]])
            informative = np.abs(deltas) > .01
            signs = np.sign(diffs[informative])
            wm_report["followup_informative_pairs"] = int(informative.sum())
            wm_report["followup_direction_agreement"] = float(
                np.where(signs == 0, .5, signs == np.sign(deltas[informative])).mean()
            )
        seed_report["world_model_zero_shot"] = wm_report

        ac = seed_report["ac_tactical_pretrained"]
        rnd = seed_report["random_encoder"]
        pas = seed_report["passive_pretrained"]
        seed_report["checks"] = {
            "min_dim_std_ge_075": all(ac["latent_health"][d]["ball_min_dim_std"] >= .75 for d in ("DIV_A", "DIV_B")),
            "beats_random_1s_forecasts": all(
                ac["forecasts_1s"][d][k] < rnd["forecasts_1s"][d][k]
                for d in ("DIV_A", "DIV_B") for k in ("ball_rmse_m", "lane_rmse_m")
            ),
            "beats_all_dense_tactical_rmse": (
                ac["dense_tactical_val_rmse"] < rnd["dense_tactical_val_rmse"]
                and ac["dense_tactical_val_rmse"] < pas["dense_tactical_val_rmse"]
                and ac["dense_tactical_val_rmse"] < raw_tac_rmse
            ),
        }
        seeds_report[str(seed)] = seed_report

    return {
        "epochs": epochs,
        "raw_state_dense_tactical_val_rmse": raw_tac_rmse,
        "coverage_baselines": {
            "play_mean": {
                "val_rmse": probe_metrics(cov_play_mean_pred[cov_masks["validation"]], cov_target[cov_masks["validation"]])["rmse"],
                "test_rmse": probe_metrics(cov_play_mean_pred[cov_masks["test"]], cov_target[cov_masks["test"]])["rmse"],
                "test_direction_agreement": probe_metrics(cov_play_mean_pred[cov_masks["test"]], cov_target[cov_masks["test"]])["direction_agreement"],
                "test_vs_native": coverage_interval(cov_play_mean_ret, cov_rows, cov_masks["test"]),
            },
            "raw_state": tune_cov(raw_cov),
        },
        "seeds": seeds_report,
        "latent_health_pass": all(row["checks"]["min_dim_std_ge_075"] for row in seeds_report.values()),
    }


def campaign(data, stage1_data, passive_stage1, coverage_slates, output, *, epochs=60, batch_size=256,
             followup=None):
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    splits, manifest_sha = load_ac_transitions(data, device)
    for seed in SEEDS:
        train_seed(data, output / f"seed_{seed}", seed, splits=splits, manifest_sha=manifest_sha,
                   epochs=epochs, batch_size=batch_size)
    followup_dir = data.parent / "warmup_replay/follow_up" if followup is None else followup
    gate = qualify_ac_stage1(splits, stage1_data, passive_stage1, output, coverage_slates, epochs, device,
                             followup_dir=followup_dir)
    write_json(output / "gate_19b.json", gate)
    print(f"Wrote {output / 'gate_19b.json'} (latent_health_pass={gate['latent_health_pass']})", flush=True)
    return gate


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--stage1-data", type=Path, required=True)
    parser.add_argument("--passive-stage1", type=Path, required=True)
    parser.add_argument("--coverage-slates", type=Path, required=True)
    parser.add_argument("--followup", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    campaign(args.data, args.stage1_data, args.passive_stage1, args.coverage_slates,
             args.output, epochs=args.epochs, batch_size=args.batch_size, followup=args.followup)


if __name__ == "__main__":
    main()
