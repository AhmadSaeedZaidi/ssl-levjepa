"""Structured-state Entity-JEPA components; no video encoder or simulator dependency.

The feature width is explicit: dataset preparation owns canonical coordinates and
causal timestamps. The first two channels must be normalized field x/y. Entity
ordering is arbitrary but must remain aligned across the context and targets.
"""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F


CONTEXT = 16
HORIZONS_MS = (250, 500, 1000)
ARCHITECTURE_PRESETS = {
    "base": {"width": 192, "heads": 6, "layers": 3, "feedforward": 512},
    "compact": {"width": 96, "heads": 4, "layers": 3, "feedforward": 256},
}
KINEMATIC_TARGET_CHANNELS = (0, 1, 3, 4)  # x_field, y_field, vx_mps, vy_mps


def checkpoint_architecture(checkpoint):
    """Read model dimensions, retaining compatibility with older base checkpoints."""
    config = checkpoint.get("architecture")
    if config is None:
        return dict(ARCHITECTURE_PRESETS["base"])
    return {"width": config["width"], "heads": config["heads"],
            "layers": config.get("spatial_layers", config.get("layers")),
            "feedforward": config["feedforward"]}


class CausalEntityTemporal(nn.Module):
    """Two left-padded convolutions process each entity's real observation history."""

    def __init__(self, features, width=192):
        super().__init__()
        # Receptive field 5 + 4*3 = 17 covers all sixteen context ticks.
        self.first = nn.Conv1d(features, width, kernel_size=5)
        self.second = nn.Conv1d(width, width, kernel_size=5, dilation=3)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, state):
        batch, ticks, entities, features = state.shape
        x = state.permute(0, 2, 3, 1).reshape(batch * entities, features, ticks)
        x = F.gelu(self.norm1(self.first(F.pad(x, (4, 0))).transpose(1, 2)))
        update = self.second(F.pad(x.transpose(1, 2), (12, 0))).transpose(1, 2)
        x = self.norm2(x + F.gelu(update))
        return x.reshape(batch, entities, ticks, -1).transpose(1, 2)

    def last(self, state):
        """Evaluate just the first-layer positions used by the final dilated convolution."""
        batch, ticks, entities, features = state.shape
        x = state.permute(0, 2, 3, 1).reshape(batch * entities, features, ticks)
        x = F.conv1d(F.pad(x, (4, 0))[..., 3:], self.first.weight, self.first.bias, stride=3)
        x = F.gelu(self.norm1(x.transpose(1, 2)))
        update = F.conv1d(x.transpose(1, 2), self.second.weight, self.second.bias).squeeze(-1)
        return self.norm2(x[:, -1] + F.gelu(update)).reshape(batch, entities, -1)


class DistanceSetLayer(nn.Module):
    """Pre-LN set attention with a learned nonpositive pairwise distance bias."""

    def __init__(self, width=192, heads=6, feedforward=512):
        super().__init__()
        if width % heads:
            raise ValueError("Attention width must be divisible by its number of heads")
        self.heads = heads
        self.head_width = width // heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.distance_scale = nn.Parameter(torch.zeros(heads))
        self.feedforward = nn.Sequential(nn.Linear(width, feedforward), nn.GELU(), nn.Linear(feedforward, width))

    def forward(self, entities, positions, valid):
        batch, count, width = entities.shape
        qkv = self.qkv(self.norm1(entities)).reshape(batch, count, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        delta = positions[:, :, None] - positions[:, None, :]
        # Epsilon avoids an undefined sqrt derivative on the self-attention diagonal.
        distance = torch.sqrt(delta.square().sum(-1) + 1e-8)
        bias = -F.softplus(self.distance_scale)[None, :, None, None] * distance[:, None]
        bias = bias.masked_fill(~valid[:, None, None, :], float("-inf"))
        update = F.scaled_dot_product_attention(query, key, value, attn_mask=bias, dropout_p=0.)
        update = update.transpose(1, 2).reshape(batch, count, width)
        entities = entities + self.project(update)
        entities = entities + self.feedforward(self.norm2(entities))
        return entities.masked_fill(~valid[:, :, None], 0.)


class EntityEncoder(nn.Module):
    """Sixteen observations -> per-entity latents and a masked scene readout."""

    def __init__(self, features, width=192, heads=6, layers=3, feedforward=512):
        super().__init__()
        self.width = width
        self.features = features
        self.temporal = CausalEntityTemporal(features, width)
        self.spatial = nn.ModuleList([DistanceSetLayer(width, heads, feedforward) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)

    def forward(self, state, valid):
        if state.shape[1] != CONTEXT or state.shape[-1] != self.features:
            raise ValueError("Entity-JEPA requires sixteen observations and the configured feature schema")
        entities = self.temporal.last(state)
        positions = state[:, -1, :, :2]
        for layer in self.spatial:
            entities = layer(entities, positions, valid)
        entities = self.norm(entities).masked_fill(~valid[:, :, None], 0.)
        scene = entities.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return entities, scene


def ema_momentum(step, total_steps):
    if total_steps < 1 or not 0 <= step <= total_steps:
        raise ValueError("EMA schedule requires a valid step and positive total steps")
    return .996 + (.9995 - .996) * (1 - math.cos(math.pi * step / total_steps)) / 2


class ActionFreeJEPA(nn.Module):
    """Stage-1 EMA latent prediction; target windows are supplied only to the loss."""

    def __init__(self, features, width=192, heads=6, layers=3, feedforward=512, aux_kinematic=False):
        super().__init__()
        self.encoder = EntityEncoder(features, width, heads, layers, feedforward)
        self.target_encoder = deepcopy(self.encoder).requires_grad_(False)
        self.horizon = nn.Embedding(len(HORIZONS_MS), width)
        self.predictor = nn.Sequential(nn.Linear(3 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.kinematic_head = (
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(KINEMATIC_TARGET_CHANNELS)))
            if aux_kinematic else None
        )

    def kinematic_auxiliary_loss(self, predicted, target_windows, valid):
        """Optional Stage-1 auxiliary Smooth-L1 decode of future (x, y, vx, vy) from predicted latents."""
        if self.kinematic_head is None:
            raise ValueError("kinematic_auxiliary_loss requires aux_kinematic=True")
        decoded = self.kinematic_head(predicted.float())  # (B, H, E, 4)
        truth = target_windows[:, :, -1, :, list(KINEMATIC_TARGET_CHANNELS)].float()
        per_entity = F.smooth_l1_loss(decoded, truth, reduction="none", beta=0.10).mean(dim=-1)
        weights = valid[:, None, :].float().expand_as(per_entity).clone()
        weights[:, :, 0] *= 2.0
        return (per_entity * weights).sum() / weights.sum().clamp_min(1.0)

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def forward(self, history, valid):
        entities, scene = self.encoder(history, valid)
        horizons = self.horizon.weight[None, :, None].expand(history.shape[0], -1, entities.shape[1], -1)
        source = entities[:, None].expand(-1, len(HORIZONS_MS), -1, -1)
        scene = scene[:, None, None].expand_as(source)
        predictions = self.predictor(torch.cat([source, scene, horizons], dim=-1))
        return predictions, entities

    @torch.no_grad()
    def targets(self, future_windows, valid):
        batch, horizons, ticks, entities, features = future_windows.shape
        if horizons != len(HORIZONS_MS):
            raise ValueError("All three declared target horizons are required")
        mask = valid[:, None].expand(-1, horizons, -1).reshape(batch * horizons, entities)
        target, _ = self.target_encoder(future_windows.reshape(batch * horizons, ticks, entities, features), mask)
        return target.reshape(batch, horizons, entities, -1)

    @torch.no_grad()
    def update_target(self, momentum):
        if not 0 <= momentum <= 1:
            raise ValueError("Invalid EMA momentum")
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters(), strict=True):
            target.lerp_(online, 1 - momentum)


def variance_covariance(samples):
    """VICReg terms across independent samples; call on scenes and valid entities."""
    samples = samples.float()
    if len(samples) < 2:
        raise ValueError("Anti-collapse regularization requires at least two samples")
    centered = samples - samples.mean(0)
    covariance = centered.T @ centered / (len(samples) - 1)
    variance = F.relu(1 - torch.sqrt(covariance.diagonal() + 1e-4)).mean()
    off_diagonal = covariance - torch.diag_embed(covariance.diagonal())
    return variance, off_diagonal.square().sum() / samples.shape[-1]


def masked_variance_covariance(entities, valid):
    """Keep tensor shapes static for compilation while excluding padded tokens."""
    samples = entities.float().flatten(0, 1)
    weights = valid.flatten().float()[:, None]
    count = weights.sum()
    mean = (samples * weights).sum(0) / count.clamp_min(1)
    centered = (samples - mean) * weights
    covariance = centered.T @ centered / (count - 1).clamp_min(1)
    diagonal = covariance.diagonal()
    variance = F.relu(1 - torch.sqrt(diagonal + 1e-4)).mean()
    off_diagonal = covariance - torch.diag_embed(diagonal)
    return variance, off_diagonal.square().sum() / samples.shape[-1]


def pretraining_loss(predicted, target, entities, valid, regularization=.05):
    """Normalized latent prediction plus scene/entity anti-collapse penalties.

    The scene penalty prevents an encoder from satisfying token-level variance
    solely by assigning fixed embeddings to entity types across every episode.
    """
    prediction_error = F.smooth_l1_loss(F.layer_norm(predicted.float(), (predicted.shape[-1],)),
                                      F.layer_norm(target.detach().float(), (target.shape[-1],)), reduction="none")
    weights = valid[:, None, :, None].expand_as(prediction_error)
    latent = (prediction_error * weights).sum() / weights.sum().clamp_min(1)
    scene = (entities * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
    entity_variance, entity_covariance = masked_variance_covariance(entities, valid)
    scene_variance, scene_covariance = variance_covariance(scene)
    variance = entity_variance + scene_variance
    covariance = entity_covariance + scene_covariance
    total = latent + regularization * (variance + .04 * covariance)
    return total, {"latent": latent, "variance": variance, "covariance": covariance}


BINARY_OUTCOMES = ("shot", "same_possession_shot", "turnover", "pass_completed", "executed")
CONTINUOUS_OUTCOMES = ("xg_proxy", "defender_displacement_m", "lane_opening_delta_m")


def shared_candidate_attention(module, query, candidates, key_valid=None):
    """Exact MHA with one query projection shared across candidate actions.

    Query is [B,E,D], keys/values are [B,K,S,D]. Parameter names and the
    attention computation match the existing zero-dropout MultiheadAttention.
    """
    batch, count, width = query.shape
    actions, sources = candidates.shape[1:3]
    heads, depth = module.num_heads, width // module.num_heads
    weight, bias = module.in_proj_weight, module.in_proj_bias
    projected_query = F.linear(query, weight[:width], None if bias is None else bias[:width])
    projected_query = projected_query.reshape(batch, count, heads, depth).transpose(1, 2)
    projected_query = projected_query[:, None].expand(-1, actions, -1, -1, -1).flatten(0, 1)
    projected_kv = F.linear(candidates, weight[width:], None if bias is None else bias[width:])
    projected_kv = projected_kv.reshape(batch, actions, sources, 2, heads, depth)
    key, value = projected_kv.permute(3, 0, 1, 4, 2, 5).unbind(0)
    mask = None if key_valid is None else key_valid[:, None].expand(-1, actions, -1).reshape(batch * actions, 1, 1, sources)
    update = F.scaled_dot_product_attention(projected_query, key.flatten(0, 1), value.flatten(0, 1),
                                          attn_mask=mask, dropout_p=0.)
    update = update.transpose(1, 2).reshape(batch, actions, count, width)
    return module.out_proj(update)


class CandidateValueJEPA(nn.Module):
    """Score K actions after a shared context encode and two stages of entity interaction."""

    def __init__(self, encoder, action_features, heads=6):
        super().__init__()
        width = encoder.width
        self.encoder = encoder
        self.action = nn.Sequential(nn.Linear(action_features + width, width), nn.GELU(), nn.Linear(width, width))
        self.to_opponents = nn.MultiheadAttention(width, heads, batch_first=True)
        self.to_board = nn.MultiheadAttention(width, heads, batch_first=True)
        self.context_interaction = nn.MultiheadAttention(width, heads, batch_first=True)
        self.query_norm = nn.LayerNorm(width)
        self.reaction_norm = nn.LayerNorm(width)
        self.future = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(HORIZONS_MS) * width))
        self.pool_score = nn.Linear(width, 1)
        self.value = nn.Sequential(nn.Linear(width, width), nn.GELU(),
                                   nn.Linear(width, len(BINARY_OUTCOMES) + len(CONTINUOUS_OUTCOMES)))

    def forward(self, history, valid, opponent, descriptors, controlled):
        """
        Inputs are [B,T,E,F], [B,E] masks, [B,K,A] descriptors and [B,K]
        controlled slots. The caller validates legal actions, allied slots and a
        nonempty opponent roster. Returns [B,K,H,E,D] latents and [B,K,O] outputs.
        """
        future, values, _ = self.predict(history, valid, opponent, descriptors, controlled)
        return future, values

    def predict(self, history, valid, opponent, descriptors, controlled):
        """Return the shared context too, for online anti-collapse regularization."""
        entities, _ = self.encoder(history, valid)
        return self.predict_encoded(entities, valid, opponent, descriptors, controlled)

    def predict_encoded(self, entities, valid, opponent, descriptors, controlled):
        """Evaluate actions against a supplied causal context, without encoding it again.

        This exact factorization changes neither parameters nor training outputs.
        Live callers must bind a cached context to its history and entity masks.
        """
        batch, count, width = entities.shape
        candidates = descriptors.shape[1]
        controlled_token = entities.gather(1, controlled[:, :, None].expand(-1, -1, width))
        action_token = self.action(torch.cat((descriptors, controlled_token), -1))
        ball = entities[:, :1].expand(-1, candidates, -1)
        driving_tokens = torch.stack((action_token, controlled_token, ball), dim=2)
        board = entities[:, None].expand(-1, candidates, -1, -1).flatten(0, 1)
        defenders = opponent & valid
        context = self.query_norm(entities)
        reaction = shared_candidate_attention(self.to_opponents, context, driving_tokens).flatten(0, 1)
        neighbor, _ = self.context_interaction(context, context, context, key_padding_mask=~valid,
                                                need_weights=False)
        reaction = self.reaction_norm(board + reaction + neighbor.repeat_interleave(candidates, dim=0))
        response = shared_candidate_attention(self.to_board, context,
                                              reaction.reshape(batch, candidates, count, width), defenders).flatten(0, 1)
        future = self.future(board + response).reshape(batch, candidates, count, len(HORIZONS_MS), width).transpose(2, 3)
        future = future.masked_fill(~valid[:, None, None, :, None], 0.)
        weights = self.pool_score(future).squeeze(-1).masked_fill(~valid[:, None, None, :], float("-inf"))
        weights = weights.flatten(2).softmax(-1).reshape(batch, candidates, len(HORIZONS_MS), count)
        pooled = (weights[..., None] * future).sum(dim=(2, 3))
        return future, self.value(pooled), entities


def counterfactual_difference_loss(predicted, target, valid, legal):
    """Match non-native action deltas against a stopped native-relative target."""
    prediction = predicted.float()
    truth = target.detach().float()
    error = F.smooth_l1_loss(prediction[:, 1:] - prediction[:, :1],
                             truth[:, 1:] - truth[:, :1], reduction="none").mean(dim=-1)
    pair = legal[:, 1:] & legal[:, :1]
    mask = (pair[:, :, None, None] & valid[:, None, None, :]).expand_as(error)
    return error.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def counterfactual_ranking(predicted, observed, legal, margin=.01, beta=1.):
    """Rank only valid alternatives with distinguishable rewards within an identical start."""
    predicted_gap = predicted[:, :, None] - predicted[:, None, :]
    observed_gap = observed[:, :, None] - observed[:, None, :]
    pairs = (observed_gap > margin) & legal[:, :, None] & legal[:, None, :]
    losses = F.softplus(-beta * predicted_gap).masked_fill(~pairs, 0.)
    return losses.sum() / pairs.sum().clamp_min(1)
