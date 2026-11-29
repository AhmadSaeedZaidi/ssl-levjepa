"""Action-Conditioned, Value-Guided Entity-JEPA (AC-EJEPA) for RoboCup SSL tactical planning."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .state_pretraining import CONTEXT, ENTITIES, INPUTS

# Default future horizons in 20 Hz ticks: 250 ms, 500 ms, 1000 ms.
JEPA_HORIZONS: tuple[int, ...] = (5, 10, 20)

# Support-run action space:
# [5-dim action_type one-hot, target_dx_norm, target_dy_norm, target_speed_norm]
SUPPORT_ACTIONS: tuple[str, ...] = (
    "native",
    "stretch_wide",
    "cut_behind_defender",
    "check_to_ball",
    "weak_side_pocket",
)
ACTION_DIM: int = len(SUPPORT_ACTIONS) + 3
NUM_BINARY_OUTCOMES: int = 5   # executed, pass_completed, shot_2.5s, same_pos_shot, turnover
NUM_CONT_OUTCOMES: int = 3     # xg_proxy, defender_disp_m, lane_open_delta_m

# Channels in canonical INPUTS=10 tensor that negate under y -> -y pitch reflection:
# 1: y, 4: vy, 6: sin(heading)
STATE_MIRROR_INDICES: tuple[int, ...] = (1, 4, 6)
# Channel in ACTION_DIM=8 vector that negates under y -> -y reflection:
# index len(SUPPORT_ACTIONS) + 1 == 6 (target_dy_norm)
ACTION_MIRROR_INDEX: int = len(SUPPORT_ACTIONS) + 1


@dataclass(frozen=True)
class ACEJEPAConfig:
    context_frames: int = CONTEXT
    entities: int = ENTITIES
    input_dim: int = INPUTS
    action_dim: int = ACTION_DIM
    d_model: int = 192
    n_heads: int = 6
    encoder_layers: int = 3
    predictor_layers: int = 2
    horizons: tuple[int, ...] = JEPA_HORIZONS
    dropout: float = 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["horizons"] = list(self.horizons)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ACEJEPAConfig":
        normalized = dict(data)
        if "horizons" in normalized:
            normalized["horizons"] = tuple(normalized["horizons"])
        return cls(**normalized)


def mirror_state(state: Tensor) -> Tensor:
    """Apply exact longitudinal pitch reflection (y -> -y) to canonical state tensors.

    Works on shapes (..., E, F) where F >= 7 follows state_pretraining.INPUTS layout.
    """
    mirrored = state.clone()
    mirrored[..., list(STATE_MIRROR_INDICES)] = -mirrored[..., list(STATE_MIRROR_INDICES)]
    return mirrored


def mirror_action(action: Tensor) -> Tensor:
    """Apply exact longitudinal pitch reflection (y -> -y) to candidate action vectors."""
    mirrored = action.clone()
    mirrored[..., ACTION_MIRROR_INDEX] = -mirrored[..., ACTION_MIRROR_INDEX]
    return mirrored


def pairwise_distance_bias(xy: Tensor, proj: nn.Linear) -> Tensor:
    """Compute per-head additive attention bias from entity-to-entity Euclidean distances.

    Args:
        xy: (B, E, 2) normalized entity positions at the latest context tick.
        proj: Linear(2, n_heads) mapping [dist, exp(-dist)] -> head biases.
    Returns:
        (B, n_heads, E, E) additive attention bias.
    """
    diff = xy[:, :, None, :] - xy[:, None, :, :]
    dist = torch.sqrt(diff.square().sum(dim=-1).clamp_min(1e-6))
    feats = torch.stack((dist, torch.exp(-dist)), dim=-1)
    return proj(feats).permute(0, 3, 1, 2)


class DistanceBiasedTransformerLayer(nn.Module):
    """Pre-LN Transformer block with pairwise spatial distance bias and strict padding masking."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dist_proj = nn.Linear(2, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.attn_dropout = dropout

    def forward(self, x: Tensor, valid_mask: Tensor, xy: Tensor) -> Tensor:
        bsz, num_e, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, num_e, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, E, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        bias = pairwise_distance_bias(xy, self.dist_proj)  # (B, H, E, E)
        # Mask out padded key positions with -inf (safe across fp16/bf16/fp32).
        key_invalid = ~valid_mask[:, None, None, :]  # (B, 1, 1, E)
        attn_bias = bias.masked_fill(key_invalid, float("-inf"))
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.attn_dropout if self.training else 0.0
        )
        attn = attn.transpose(1, 2).reshape(bsz, num_e, dim)
        x = x + self.out_proj(attn)
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1)


class EntityJEPAEncoder(nn.Module):
    """Causal temporal + distance-biased set-attention encoder over structured RoboCup entities."""

    def __init__(self, cfg: ACEJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.temporal = nn.Sequential(
            nn.Conv1d(cfg.input_dim, cfg.d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.temporal_proj = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )
        self.layers = nn.ModuleList(
            [DistanceBiasedTransformerLayer(cfg.d_model, cfg.n_heads, cfg.dropout) for _ in range(cfg.encoder_layers)]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def forward(self, state: Tensor, valid_mask: Tensor) -> Tensor:
        """Encode (B, T, E, F) canonical state -> (B, E, d_model) entity latents."""
        bsz, steps, num_e, feat_dim = state.shape
        # (B * E, F, T)
        seq = state.permute(0, 2, 3, 1).reshape(bsz * num_e, feat_dim, steps)
        conv = self.temporal(seq)  # (B * E, D, T)
        pooled = torch.cat((conv[:, :, -1], conv.mean(dim=-1)), dim=-1)
        tokens = self.temporal_proj(pooled).reshape(bsz, num_e, self.cfg.d_model)
        tokens = tokens * valid_mask.unsqueeze(-1)

        xy = state[:, -1, :, :2]
        for layer in self.layers:
            tokens = layer(tokens, valid_mask, xy)
        return self.final_norm(tokens) * valid_mask.unsqueeze(-1)


class StackelbergPredictor(nn.Module):
    """Action-conditioned latent predictor with leader-follower (attacker -> opponent -> board) attention."""

    def __init__(self, cfg: ACEJEPAConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.action_embed = nn.Sequential(
            nn.Linear(cfg.action_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        # Stage A: opponents react to [action_token, ball, controlled_agent]
        self.opp_cross_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.opp_norm1 = nn.LayerNorm(d)
        self.opp_ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        # Stage B: full board evolution conditioned on updated opponent tokens
        self.board_layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d,
                    nhead=cfg.n_heads,
                    dim_feedforward=2 * d,
                    dropout=cfg.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(cfg.predictor_layers)
            ]
        )
        self.horizon_heads = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d)) for _ in cfg.horizons]
        )

    def forward(
        self,
        z_ctx: Tensor,
        valid_mask: Tensor,
        action: Tensor | None,
        opponent_mask: Tensor,
        actor_index: Tensor | None = None,
    ) -> Tensor:
        """Predict future entity latents for all horizons.

        Args:
            z_ctx: (B, E, D) context entity latents.
            valid_mask: (B, E) boolean mask of active entities.
            action: Optional (B, action_dim) candidate action vector (zeros for Stage-1 passive pretraining).
            opponent_mask: (B, E) boolean mask identifying defending/opponent robots.
            actor_index: Optional (B,) integer slot index of the controlled support robot (0..E-1).
        Returns:
            (B, H, E, D) predicted future entity latents across len(horizons).
        """
        bsz, num_e, d = z_ctx.shape
        if action is None:
            action = torch.zeros((bsz, self.cfg.action_dim), device=z_ctx.device, dtype=z_ctx.dtype)
        act_token = self.action_embed(action).unsqueeze(1)  # (B, 1, D)

        # Build Stackelberg context: [action_token, ball_token, controlled_robot_token]
        ball_token = z_ctx[:, 0:1, :]
        if actor_index is not None:
            idx = actor_index.clamp(0, num_e - 1).view(bsz, 1, 1).expand(bsz, 1, d)
            actor_token = z_ctx.gather(dim=1, index=idx)
            leader_kv = torch.cat((act_token, ball_token, actor_token), dim=1)
        else:
            leader_kv = torch.cat((act_token, ball_token), dim=1)

        # Stage A: opponent tokens react to the leader's committed action.
        q_opp = self.opp_norm1(z_ctx)
        opp_delta, _ = self.opp_cross_attn(q_opp, leader_kv, leader_kv, need_weights=False)
        opp_gate = (opponent_mask & valid_mask).unsqueeze(-1).to(z_ctx.dtype)
        h = z_ctx + opp_gate * opp_delta
        h = h + opp_gate * self.opp_ffn(h)

        # Stage B: full board evolution with action token prepended.
        seq = torch.cat((act_token, h), dim=1)  # (B, 1 + E, D)
        pad_mask = torch.cat(
            (torch.zeros((bsz, 1), device=valid_mask.device, dtype=torch.bool), ~valid_mask), dim=1
        )
        for layer in self.board_layers:
            seq = layer(seq, src_key_padding_mask=pad_mask)
        evolved = seq[:, 1:, :] * valid_mask.unsqueeze(-1)

        # Residual multi-horizon latent predictions
        preds = [z_ctx + head(evolved) for head in self.horizon_heads]
        return torch.stack(preds, dim=1) * valid_mask[:, None, :, None]


class TacticalValueHead(nn.Module):
    """Attention-pooled value & tactical outcome head operating on predicted future JEPA latents."""

    def __init__(self, cfg: ACEJEPAConfig):
        super().__init__()
        d = cfg.d_model
        h_count = len(cfg.horizons)
        self.entity_gate = nn.Linear(d, 1)
        self.trunk = nn.Sequential(
            nn.LayerNorm(h_count * d),
            nn.Linear(h_count * d, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.GELU(),
        )
        self.binary_head = nn.Linear(d, NUM_BINARY_OUTCOMES)
        self.cont_head = nn.Linear(d, NUM_CONT_OUTCOMES)
        self.value_head = nn.Linear(d, 1)

    def forward(self, z_pred: Tensor, valid_mask: Tensor) -> dict[str, Tensor]:
        """Pool (B, H, E, D) future latents -> tactical predictions and scalar value."""
        bsz, horizons, num_e, d = z_pred.shape
        logits = self.entity_gate(z_pred).squeeze(-1)  # (B, H, E)
        logits = logits.masked_fill(~valid_mask[:, None, :], float("-inf"))
        weights = torch.softmax(logits, dim=-1).unsqueeze(-1)
        pooled = (z_pred * weights).sum(dim=2).reshape(bsz, horizons * d)
        feat = self.trunk(pooled)
        return {
            "binary_logits": self.binary_head(feat),
            "cont_preds": self.cont_head(feat),
            "value": self.value_head(feat).squeeze(-1),
        }


class ActionConditionedEntityJEPA(nn.Module):
    """Full Action-Conditioned Entity-JEPA with EMA target encoder, Stackelberg predictor, and value head."""

    def __init__(self, cfg: ACEJEPAConfig | None = None):
        super().__init__()
        self.cfg = cfg or ACEJEPAConfig()
        self.context_encoder = EntityJEPAEncoder(self.cfg)
        self.target_encoder = EntityJEPAEncoder(self.cfg)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for param in self.target_encoder.parameters():
            param.requires_grad_(False)
        self.predictor = StackelbergPredictor(self.cfg)
        self.value_head = TacticalValueHead(self.cfg)
        # Lightweight diagnostic kinematic probe head (for Stage-1 monitoring only)
        self.kinematic_probe = nn.Sequential(nn.LayerNorm(self.cfg.d_model), nn.Linear(self.cfg.d_model, 4))

    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.996) -> None:
        """Exponential moving average update of target encoder weights."""
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters(), strict=True):
            p_tgt.data.mul_(momentum).add_(p_ctx.data, alpha=1.0 - momentum)

    def freeze_encoder(self) -> None:
        for param in self.context_encoder.parameters():
            param.requires_grad_(False)

    def unfreeze_encoder(self) -> None:
        for param in self.context_encoder.parameters():
            param.requires_grad_(True)

    @staticmethod
    def infer_opponent_mask(state: Tensor, valid_mask: Tensor) -> Tensor:
        """Infer opponent slots from canonical state channel 9 (team_sign == -1 for defenders)."""
        team_sign = state[:, -1, :, 9]
        opp = (team_sign < -0.5) & valid_mask
        opp[:, 0] = False  # slot 0 is always the ball
        return opp

    def encode_context(self, state: Tensor, valid_mask: Tensor) -> Tensor:
        return self.context_encoder(state, valid_mask)

    @torch.no_grad()
    def encode_target(self, state: Tensor, valid_mask: Tensor) -> Tensor:
        return self.target_encoder(state, valid_mask)

    def forward(
        self,
        state: Tensor,
        valid_mask: Tensor,
        action: Tensor | None = None,
        actor_index: Tensor | None = None,
    ) -> dict[str, Tensor]:
        z_ctx = self.encode_context(state, valid_mask)
        opp_mask = self.infer_opponent_mask(state, valid_mask)
        z_pred = self.predictor(z_ctx, valid_mask, action, opp_mask, actor_index=actor_index)
        value_out = self.value_head(z_pred, valid_mask)
        return {"z_ctx": z_ctx, "z_pred": z_pred, **value_out}

    @torch.inference_mode()
    def score_candidates(
        self,
        state: Tensor,
        valid_mask: Tensor,
        actions: Tensor,
        actor_index: Tensor | None = None,
        mirror_average: bool = False,
    ) -> dict[str, Tensor]:
        """Score K candidate actions for a single state in one batched forward pass.

        Args:
            state: (1, T, E, F) or (T, E, F) canonical history.
            valid_mask: (1, E) or (E,) boolean mask.
            actions: (K, action_dim) candidate action vectors (index 0 must be native Sumatra).
            actor_index: Optional (K,) controlled robot slot indices.
            mirror_average: If True, average predictions across original & y-reflected inputs for exact symmetry.
        """
        if state.ndim == 3:
            state = state.unsqueeze(0)
        if valid_mask.ndim == 1:
            valid_mask = valid_mask.unsqueeze(0)
        k = actions.shape[0]
        if mirror_average:
            state_pair = torch.cat((state, mirror_state(state)), dim=0)
            mask_pair = valid_mask.expand(2, -1)
            z_pair = self.encode_context(state_pair, mask_pair)  # (2, E, D)
            opp_pair = self.infer_opponent_mask(state_pair, mask_pair)

            z_exp = torch.cat((z_pair[0:1].expand(k, -1, -1), z_pair[1:2].expand(k, -1, -1)), dim=0)
            m_exp = valid_mask.expand(2 * k, -1)
            opp_exp = torch.cat((opp_pair[0:1].expand(k, -1), opp_pair[1:2].expand(k, -1)), dim=0)
            act_exp = torch.cat((actions, mirror_action(actions)), dim=0)
            idx_exp = torch.cat((actor_index, actor_index), dim=0) if actor_index is not None else None

            z_pred = self.predictor(z_exp, m_exp, act_exp, opp_exp, actor_index=idx_exp)
            out = self.value_head(z_pred, m_exp)
            probs = torch.sigmoid(out["binary_logits"]).reshape(2, k, -1).mean(dim=0)
            cont = out["cont_preds"].reshape(2, k, -1).mean(dim=0)
            val = out["value"].reshape(2, k).mean(dim=0)
            return {"value": val, "binary_probs": probs, "cont_preds": cont}

        z_ctx = self.encode_context(state, valid_mask).expand(k, -1, -1)
        opp_mask = self.infer_opponent_mask(state, valid_mask).expand(k, -1)
        m_exp = valid_mask.expand(k, -1)
        z_pred = self.predictor(z_ctx, m_exp, actions, opp_mask, actor_index=actor_index)
        out = self.value_head(z_pred, m_exp)
        return {
            "value": out["value"],
            "binary_probs": torch.sigmoid(out["binary_logits"]),
            "cont_preds": out["cont_preds"],
        }


class RawStateScorer(nn.Module):
    """Matched raw-state MLP control (no JEPA encoder or latent prediction)."""

    def __init__(self, cfg: ACEJEPAConfig | None = None):
        super().__init__()
        self.cfg = cfg or ACEJEPAConfig()
        flat_in = self.cfg.entities * self.cfg.input_dim + self.cfg.action_dim
        d = self.cfg.d_model
        self.net = nn.Sequential(
            nn.Linear(flat_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.GELU(),
        )
        self.binary_head = nn.Linear(d, NUM_BINARY_OUTCOMES)
        self.cont_head = nn.Linear(d, NUM_CONT_OUTCOMES)
        self.value_head = nn.Linear(d, 1)

    def forward(
        self,
        state: Tensor,
        valid_mask: Tensor,
        action: Tensor | None = None,
        actor_index: Tensor | None = None,
    ) -> dict[str, Tensor]:
        del actor_index
        bsz = state.shape[0]
        last = (state[:, -1] * valid_mask.unsqueeze(-1)).reshape(bsz, -1)
        if action is None:
            action = torch.zeros((bsz, self.cfg.action_dim), device=state.device, dtype=state.dtype)
        feat = self.net(torch.cat((last, action), dim=-1))
        return {
            "binary_logits": self.binary_head(feat),
            "cont_preds": self.cont_head(feat),
            "value": self.value_head(feat).squeeze(-1),
        }


def jepa_latent_loss(
    z_pred: Tensor,
    z_target: Tensor,
    valid_mask: Tensor,
    ball_weight: float = 2.0,
) -> Tensor:
    """Cosine + Smooth-L1 loss between predicted and EMA target entity latents."""
    pred_n = F.normalize(z_pred.float(), dim=-1)
    tgt_n = F.normalize(z_target.detach().float(), dim=-1)
    per_entity = F.smooth_l1_loss(pred_n, tgt_n, reduction="none", beta=0.25).mean(dim=-1) + (
        1.0 - (pred_n * tgt_n).sum(dim=-1)
    )
    weights = valid_mask[:, None, :].float().expand_as(per_entity).clone()
    weights[:, :, 0] *= ball_weight
    return (per_entity * weights).sum() / weights.sum().clamp_min(1.0)


def vicreg_regularization(z: Tensor, valid_mask: Tensor, gamma: float = 1.0, eps: float = 1e-4) -> Tensor:
    """Variance + covariance regularization to prevent representation collapse."""
    flat = z[valid_mask].float()  # (M, D)
    if flat.shape[0] < 2:
        return z.new_zeros(())
    std = torch.sqrt(flat.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(gamma - std).mean()

    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(flat.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.square().sum() / flat.shape[1]
    return var_loss + 0.04 * cov_loss


def pairwise_counterfactual_ranking_loss(
    values: Tensor,
    rewards: Tensor,
    margin: float = 0.05,
    beta: float = 2.0,
) -> Tensor:
    """Pairwise logistic ranking loss across K counterfactual actions from the same layout.

    Args:
        values: (B, K) predicted tactical values for the K candidate actions.
        rewards: (B, K) realized composite tactical rewards for the same K actions.
    """
    val_diff = values[:, :, None] - values[:, None, :]      # (B, K, K)
    rew_diff = rewards[:, :, None] - rewards[:, None, :]    # (B, K, K)
    active = rew_diff > margin
    if not bool(active.any()):
        return values.new_zeros(())
    weights = rew_diff[active].clamp_min(margin)
    losses = F.softplus(-beta * val_diff[active])
    return (losses * weights).sum() / weights.sum().clamp_min(1e-6)


def composite_tactical_reward(outcomes: Tensor, xg_proxy: Tensor) -> Tensor:
    """Compute scalar tactical reward from canonical counterfactual outcomes.

    outcomes columns:
      0: executed, 1: pass_completed, 2: shot_2.5s, 3: same_pos_shot,
      4: goal, 5: turnover, 6: defender_disp_m, 7: lane_open_delta_m
    """
    return (
        1.0 * outcomes[..., 3]
        + 0.5 * xg_proxy
        + 1.5 * outcomes[..., 4]
        - 0.35 * outcomes[..., 5]
        + 0.10 * outcomes[..., 7].clamp(-1.0, 2.0)
    )


@torch.no_grad()
def latent_health_metrics(z: Tensor, valid_mask: Tensor) -> dict[str, float]:
    """Measure latent spread and effective rank to detect collapse during pretraining."""
    flat = z[valid_mask].float()
    if flat.shape[0] < 2:
        return {"min_dim_std": 0.0, "mean_dim_std": 0.0, "effective_rank": 0.0}
    std = flat.std(dim=0, unbiased=False)
    centered = flat - flat.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(centered)
    probs = (svals / svals.sum().clamp_min(1e-8)).clamp_min(1e-12)
    entropy = -(probs * probs.log()).sum().item()
    return {
        "min_dim_std": float(std.min().item()),
        "mean_dim_std": float(std.mean().item()),
        "effective_rank": float(math.exp(entropy)),
    }


def select_support_action(
    values: Sequence[float] | np.ndarray,
    turnover_probs: Sequence[float] | np.ndarray,
    *,
    gain_margin: float = 0.05,
    turnover_tolerance: float = 0.04,
) -> int:
    """Safety-gated action selector (index 0 is always native Sumatra)."""
    vals = np.asarray(values, dtype=np.float64)
    risks = np.asarray(turnover_probs, dtype=np.float64)
    if vals.ndim != 1 or risks.shape != vals.shape or len(vals) == 0:
        raise ValueError("values and turnover_probs must be matching non-empty 1D sequences")
    feasible = np.where(risks - risks[0] <= turnover_tolerance)[0]
    if len(feasible) == 0:
        return 0
    best = int(feasible[np.argmax(vals[feasible])])
    if best != 0 and vals[best] - vals[0] >= gain_margin:
        return best
    return 0


class _ONNXScorerWrapper(nn.Module):
    """Thin static-signature wrapper for clean ONNX export of batched candidate scoring."""

    def __init__(self, model: ActionConditionedEntityJEPA):
        super().__init__()
        self.model = model

    def forward(self, state: Tensor, valid_mask: Tensor, actions: Tensor, actor_index: Tensor) -> tuple[Tensor, Tensor]:
        out = self.model.score_candidates(state, valid_mask, actions, actor_index=actor_index, mirror_average=False)
        return out["value"], out["binary_probs"]


def export_scorer_onnx(model: ActionConditionedEntityJEPA, output_path: Path, num_candidates: int = len(SUPPORT_ACTIONS)) -> Path:
    """Export batched candidate scorer to ONNX for <2 ms live inference."""
    model.eval()
    wrapper = _ONNXScorerWrapper(model).eval()
    cfg = model.cfg
    dummy_state = torch.zeros(1, cfg.context_frames, cfg.entities, cfg.input_dim)
    dummy_mask = torch.ones(1, cfg.entities, dtype=torch.bool)
    dummy_actions = torch.zeros(num_candidates, cfg.action_dim)
    dummy_actor = torch.ones(num_candidates, dtype=torch.long)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_state, dummy_mask, dummy_actions, dummy_actor),
        str(output_path),
        input_names=["state", "valid_mask", "actions", "actor_index"],
        output_names=["value", "binary_probs"],
        dynamic_axes={"actions": {0: "num_candidates"}, "actor_index": {0: "num_candidates"},
                      "value": {0: "num_candidates"}, "binary_probs": {0: "num_candidates"}},
        opset_version=17,
    )
    return output_path
