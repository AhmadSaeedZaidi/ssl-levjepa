"""State-only action values and next-step latents for the six Sumatra plays."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .ac_ejepa import ARCHITECTURE_PRESETS, EntityEncoder, checkpoint_architecture, masked_variance_covariance
from .entity_data import FEATURES, PLAY_FEATURES


PLAYS = ("native_auto", "central_attack", "left_overload", "right_overload", "press_shoot", "possession_recycle")
INVALID_Q = -1e6


def load_stage1(backbone, checkpoint, seed):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if checkpoint_architecture(saved) != ARCHITECTURE_PRESETS["compact"] or saved["seed"] != seed:
        raise ValueError("Play initialization requires the matching compact Stage-1 checkpoint")
    state = {name.removeprefix("encoder."): value for name, value in saved["model"].items() if name.startswith("encoder.")}
    first = state["temporal.first.weight"]
    features = tuple(saved.get("features", ()))
    if features == FEATURES and first.shape[1] == len(FEATURES):
        state["temporal.first.weight"] = F.pad(first, (0, 0, 0, len(PLAY_FEATURES) - len(FEATURES)))
    elif features != PLAY_FEATURES or first.shape[1] != len(PLAY_FEATURES):
        raise ValueError("Stage 1 must use the registered legacy or multi-arena feature contract")
    backbone.load_state_dict(state, strict=True)


def conservative_penalty(q, legal, logged_action, decision_mask=None):
    """CQL over the legal action support with a differentiable logged-action term."""
    values = q.float().masked_fill(~legal, -torch.inf)
    logged = values.gather(-1, logged_action.unsqueeze(-1)).squeeze(-1)
    losses = values.logsumexp(-1) - logged
    if decision_mask is None:
        return losses.mean()
    return (losses * decision_mask).sum() / decision_mask.sum().clamp_min(1)


def gated_play(q, legal, current, margin):
    """Mirror Java's legal argmax and advantage threshold on an active or native reference."""
    values = q.float().masked_fill(~legal, -torch.inf)
    best = values.argmax(-1)
    valid_current = (current >= 0) & (current < values.shape[-1])
    safe_current = current.clamp(0, values.shape[-1] - 1)
    valid_current &= legal.gather(-1, safe_current.unsqueeze(-1)).squeeze(-1)
    reference = torch.where(valid_current, safe_current, 0)
    advantage = values.gather(-1, best.unsqueeze(-1)) - values.gather(-1, reference.unsqueeze(-1))
    return torch.where(advantage.squeeze(-1) >= margin, best, reference)


def pooled_play_state(history, valid):
    """Common raw representation for the raw control and independent fitted-Q evaluation."""
    history = history.masked_fill(~valid[:, None, :, None], 0.)
    features = []
    for state in (history[:, -1], history.mean(1)):
        for membership in (18, 19, 20):
            weights = state[..., membership:membership + 1]
            features.append((state * weights).sum(1) / weights.sum(1).clamp_min(1.))
    return torch.cat(features, dim=-1)


class PlayValue(nn.Module):
    """One shared state encode, then one Q value and pooled latent per play."""
    def __init__(self, raw=False, raw_skip=False):
        super().__init__()
        if raw and raw_skip:
            raise ValueError("The raw-state bypass requires an entity encoder")
        width = ARCHITECTURE_PRESETS["compact"]["width"]
        self.raw_skip = raw_skip
        self.backbone = None if raw else EntityEncoder(len(PLAY_FEATURES), **ARCHITECTURE_PRESETS["compact"])
        self.raw = (nn.Sequential(nn.Linear(6 * len(PLAY_FEATURES), width), nn.GELU(), nn.LayerNorm(width))
                    if raw or raw_skip else None)
        self.play = nn.Embedding(len(PLAYS), 16)
        self.fuse = nn.Sequential(nn.Linear(width + 16, width), nn.GELU())
        self.q = nn.Linear(width, 1)
        self.future = nn.Linear(width, width)

    @classmethod
    def from_checkpoint(cls, saved):
        model = cls(raw=saved["arm"] == "raw_state", raw_skip=saved.get("raw_skip", False))
        model.load_state_dict(saved["online"], strict=True)
        return model

    def encode(self, history, valid):
        if self.backbone is not None:
            return self.backbone(history.masked_fill(~valid[:, None, :, None], 0.), valid)
        return None, self.raw(pooled_play_state(history, valid))

    def predict(self, scene, legal_plays, history=None, valid=None):
        play = self.play.weight[None].expand(scene.shape[0], -1, -1)
        hidden = self.fuse(torch.cat((scene[:, None].expand(-1, len(PLAYS), -1), play), dim=-1))
        value = hidden
        if self.raw_skip:
            raw_scene = self.raw(pooled_play_state(history, valid))
            joint = raw_scene + .5 * scene
            value = self.fuse(torch.cat((joint[:, None].expand(-1, len(PLAYS), -1), play), dim=-1))
        return self.q(value).squeeze(-1).masked_fill(~legal_plays, INVALID_Q), self.future(hidden)

    def forward(self, history, valid, legal_plays):
        _, scene = self.encode(history, valid)
        return self.predict(scene, legal_plays, history, valid)


class PlayLearner(nn.Module):
    def __init__(self, arm, seed, checkpoint=None, *, raw_skip=False):
        super().__init__()
        if arm not in ("pretrained", "random_encoder", "raw_state") or (arm == "pretrained") != (checkpoint is not None):
            raise ValueError("Invalid play learning arm or checkpoint")
        self.online = PlayValue(raw=arm == "raw_state", raw_skip=raw_skip)
        if checkpoint is not None:
            load_stage1(self.online.backbone, checkpoint, seed)
        if raw_skip:
            self.online.backbone.requires_grad_(False)
        self.target = deepcopy(self.online).requires_grad_(False)

    @torch.no_grad()
    def update_target(self, momentum=.996):
        for target, source in zip(self.target.parameters(), self.online.parameters(), strict=True):
            target.lerp_(source, 1 - momentum)

    def loss(self, history, valid, legal, action, immediate, immediate_valid, returns, discount, bootstrap,
             bootstrap_valid, bootstrap_legal, bootstrap_reference=None, *, alpha_cql=0., decision_mask=None,
             bootstrap_margin=None):
        entities, scene = self.online.encode(history, valid)
        q, next_latent = self.online.predict(scene, legal, history, valid)
        batch = torch.arange(action.shape[0], device=action.device)
        with torch.no_grad():
            next_values = self.online(bootstrap, bootstrap_valid, bootstrap_legal)[0]
            choices = (next_values.argmax(dim=-1) if bootstrap_margin is None
                       else gated_play(next_values, bootstrap_legal, bootstrap_reference, bootstrap_margin))
            target = self.target(bootstrap, bootstrap_valid, bootstrap_legal)[0][batch, choices]
            td = returns + discount * target
        if decision_mask is None:
            value_loss = F.smooth_l1_loss(q[batch, action].float(), td.float())
        else:
            per_tick = F.smooth_l1_loss(q[batch, action].float(), td.float(), reduction="none")
            value_loss = (per_tick * decision_mask).sum() / decision_mask.sum().clamp_min(1)
        terms = {"td": value_loss.detach()}
        loss = value_loss
        if alpha_cql:
            penalty = conservative_penalty(q, legal, action, decision_mask)
            loss = loss + alpha_cql * penalty
            terms["cql"] = penalty.detach()
        if entities is None:
            return loss, terms
        with torch.no_grad():
            _, future_scene = self.target.encode(immediate, immediate_valid)
        latent_loss = F.smooth_l1_loss(next_latent[batch, action].float(), future_scene.float())
        variance, covariance = masked_variance_covariance(entities, valid)
        loss = loss + .5 * latent_loss + .05 * (variance + .04 * covariance)
        return loss, {**terms, "latent": latent_loss.detach(),
                      "variance": variance.detach(), "covariance": covariance.detach()}
