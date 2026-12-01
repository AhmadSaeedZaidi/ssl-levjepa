"""Losses and candidate scoring for matched, state-only support decisions."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .ac_ejepa import (BINARY_OUTCOMES, CONTEXT, CandidateValueJEPA, counterfactual_difference_loss,
                      counterfactual_ranking, masked_variance_covariance)
from .entity_data import FEATURES
from .support_outcomes import OUTCOME_FIELDS


N_BINARY = len(BINARY_OUTCOMES)
HEAD_FIELDS = ("shot_2.5s", "same_pos_shot", "turnover", "pass_completed", "executed",
               "xg_proxy", "defender_disp_m", "lane_open_delta_m")
LABEL_INDEX = tuple(OUTCOME_FIELDS.index(name) for name in HEAD_FIELDS)
TURNOVER_INDEX = HEAD_FIELDS.index("turnover")


def outcome_values(logits):
    """Convert logits into probabilities and continuous quantities in label units."""
    logits = logits.float()
    return torch.cat((logits[..., :N_BINARY + 1].sigmoid(), logits[..., N_BINARY + 1:]), dim=-1)


def tactical_value(outcomes):
    """Shot, geometric shot quality, turnover cost and lane opening, in that order of intent."""
    same_possession = outcomes[..., HEAD_FIELDS.index("same_pos_shot")]
    shot_quality = outcomes[..., HEAD_FIELDS.index("xg_proxy")]
    turnover = outcomes[..., TURNOVER_INDEX]
    lane_opening = outcomes[..., HEAD_FIELDS.index("lane_open_delta_m")].clamp(-1., 1.)
    return same_possession + .5 * shot_quality - .35 * turnover + .1 * lane_opening


def outcome_objective(logits, labels, legal, rank_weight=1.):
    labels = labels[..., LABEL_INDEX].detach().float()
    logits = logits.float()
    probability_and_value = outcome_values(logits)
    binary = F.binary_cross_entropy_with_logits(logits[..., :N_BINARY], labels[..., :N_BINARY], reduction="none")
    continuous = F.smooth_l1_loss(probability_and_value[..., N_BINARY:], labels[..., N_BINARY:], reduction="none")
    per_action = binary.mean(dim=-1) + continuous.mean(dim=-1)
    value = per_action.masked_fill(~legal, 0.).sum() / legal.sum().clamp_min(1)
    rank = counterfactual_ranking(tactical_value(probability_and_value), tactical_value(labels), legal)
    return value + rank_weight * rank, {"value": value, "rank": rank}


def gated_choice(outcomes, legal, minimum_gain, maximum_extra_risk):
    """Choose a legal alternative only when its gain and risk clear native-relative gates."""
    score = tactical_value(outcomes)
    chosen = score.masked_fill(~legal, float("-inf")).argmax(dim=-1, keepdim=True)
    gain = (score.gather(-1, chosen) - score[..., :1]).squeeze(-1)
    turnover = outcomes[..., TURNOVER_INDEX]
    extra_risk = (turnover.gather(-1, chosen) - turnover[..., :1]).squeeze(-1)
    return torch.where(legal[..., 0] & (gain >= minimum_gain) & (extra_risk <= maximum_extra_risk),
                       chosen.squeeze(-1), 0)


def reaction_weights(history, valid, opponent, controlled):
    """Use physical predecision distances to give the relevant entities 1.5x weight."""
    delta_columns = [FEATURES.index("ball_dx_m"), FEATURES.index("ball_dy_m")]
    positions = history[:, -1, :, delta_columns].float()
    controlled_positions = positions.gather(1, controlled[..., None].expand(-1, -1, 2))
    distance_sq = (positions[:, None] - controlled_positions[:, :, None]).square().sum(dim=-1)
    defenders = valid & opponent
    nearest = distance_sq.masked_fill(~defenders[:, None], float("inf")).topk(2, largest=False).indices
    important = torch.zeros_like(distance_sq, dtype=torch.bool).scatter_(2, nearest, True) & defenders[:, None]
    important = important.scatter_(2, controlled[..., None], True)
    important[..., 0] = True
    return (1. + .5 * important) * valid[:, None]


class RawStateSupportMLP(nn.Module):
    """Supervised control with the same causal frames, candidates and outcome heads."""

    def __init__(self, features, action_features, width=128):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(CONTEXT * features, width), nn.GELU(), nn.Linear(width, width))
        self.value = nn.Sequential(nn.LayerNorm(4 * width + action_features),
                                   nn.Linear(4 * width + action_features, width), nn.GELU(),
                                   nn.Linear(width, len(HEAD_FIELDS)))

    def forward(self, history, valid, opponent, descriptors, controlled):
        entities = self.embed(history.transpose(1, 2).flatten(2))
        ball = entities[:, 0]
        allies = valid[:, 1:] & ~opponent[:, 1:]
        friendly = (entities[:, 1:] * allies[..., None]).sum(dim=1) / allies.sum(dim=1, keepdim=True).clamp_min(1)
        rival_mask = valid & opponent
        rivals = (entities * rival_mask[..., None]).sum(dim=1) / rival_mask.sum(dim=1, keepdim=True).clamp_min(1)
        shared = torch.cat((ball, friendly, rivals), dim=-1)[:, None].expand(-1, descriptors.shape[1], -1)
        runner = entities.gather(1, controlled[..., None].expand(-1, -1, entities.shape[-1]))
        return self.value(torch.cat((shared, runner, descriptors), dim=-1))


class CounterfactualJEPA(nn.Module):
    """Train a candidate predictor with a frozen or low-LR encoder and an EMA target."""

    def __init__(self, encoder, action_features, *, heads=6, train_encoder=False):
        super().__init__()
        self.scorer = CandidateValueJEPA(encoder.requires_grad_(train_encoder), action_features, heads)
        self.target = deepcopy(encoder).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.target.eval()
        return self

    @torch.no_grad()
    def update_target(self, momentum):
        if not 0 <= momentum <= 1:
            raise ValueError("Invalid EMA momentum")
        for target, source in zip(self.target.parameters(), self.scorer.encoder.parameters(), strict=True):
            target.lerp_(source, 1 - momentum)

    def forward(self, history, valid, opponent, descriptors, controlled, windows, labels, legal,
                regularization=.05, value_weight=1., rank_weight=1., cf_diff_weight=0.):
        prediction, logits, context = self.scorer.predict(history, valid, opponent, descriptors, controlled)
        batch, actions, horizons, ticks, entities, features = windows.shape
        with torch.no_grad():
            presence = valid.repeat_interleave(actions * horizons, dim=0)
            target, _ = self.target(windows.reshape(-1, ticks, entities, features), presence)
            target = target.reshape(batch, actions, horizons, entities, -1)
        width = prediction.shape[-1]
        error = F.smooth_l1_loss(F.layer_norm(prediction.float(), (width,)),
                                 F.layer_norm(target.float(), (width,)), reduction="none").mean(dim=-1)
        weights = (reaction_weights(history, valid, opponent, controlled) * legal[..., None])[:, :, None]
        latent = (error * weights).sum() / weights.expand_as(error).sum().clamp_min(1.)
        variance, covariance = masked_variance_covariance(context, valid)
        _, outcome_terms = outcome_objective(logits, labels, legal)
        loss = (latent + regularization * (variance + .04 * covariance)
                + value_weight * outcome_terms["value"] + rank_weight * outcome_terms["rank"])
        if cf_diff_weight:
            delta_loss = counterfactual_difference_loss(prediction, target, valid, legal)
            loss = loss + cf_diff_weight * delta_loss
            outcome_terms["cf_diff"] = delta_loss
        return loss, {"latent": latent, "variance": variance, "covariance": covariance, **outcome_terms}
