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


def structured_entity_pool(entities, history, valid):
    """Pool entity tokens separately by role (ball, ally mean, opponent mean, ally max)."""
    roles = history[:, -1]
    ball_mask = (roles[..., 18] > .5) & valid
    ally_mask = (roles[..., 19] > .5) & valid
    opp_mask = (roles[..., 20] > .5) & valid
    ball_count = ball_mask.sum(dim=1, keepdim=True)
    ball_mean = (entities * ball_mask[..., None]).sum(dim=1) / ball_count.clamp_min(1)
    ball = torch.where(ball_count > 0, ball_mean, entities[:, 0])
    ally_count = ally_mask.sum(dim=1, keepdim=True)
    ally_mean = (entities * ally_mask[..., None]).sum(dim=1) / ally_count.clamp_min(1)
    opp_mean = (entities * opp_mask[..., None]).sum(dim=1) / opp_mask.sum(dim=1, keepdim=True).clamp_min(1)
    ally_max = entities.masked_fill(~ally_mask[..., None], -1e4).max(dim=1).values
    ally_max = torch.where(ally_count > 0, ally_max, torch.zeros_like(ally_max))
    return torch.cat((ball, ally_mean, opp_mean, ally_max), dim=-1)


class PlayValue(nn.Module):
    """One shared state encode, then one Q value and pooled latent per play."""
    def __init__(self, raw=False, raw_skip=False, structured_pool=False, decoupled_heads=False, dropout=0.):
        super().__init__()
        if raw and raw_skip:
            raise ValueError("The raw-state bypass requires an entity encoder")
        if raw and structured_pool:
            raise ValueError("Structured entity pooling requires an entity encoder")
        if not 0. <= dropout < 1.:
            raise ValueError("Dropout probability must lie in [0, 1)")
        width = ARCHITECTURE_PRESETS["compact"]["width"]
        self.raw_skip = raw_skip
        self.structured_pool = structured_pool
        self.decoupled_heads = decoupled_heads
        self.backbone = None if raw else EntityEncoder(len(PLAY_FEATURES), **ARCHITECTURE_PRESETS["compact"])
        self.entity_readout = (nn.Sequential(nn.LayerNorm(4 * width), nn.Linear(4 * width, width), nn.GELU(),
                                             nn.LayerNorm(width)) if structured_pool else None)
        self.raw = (nn.Sequential(nn.Linear(6 * len(PLAY_FEATURES), width), nn.GELU(), nn.LayerNorm(width))
                    if raw or raw_skip else None)
        self.play = nn.Embedding(len(PLAYS), 16)
        fuse_layers = [nn.Linear(width + 16, width), nn.GELU()]
        if dropout:
            fuse_layers.append(nn.Dropout(dropout))
        self.fuse = nn.Sequential(*fuse_layers)
        self.future_fuse = nn.Sequential(nn.Linear(width + 16, width), nn.GELU()) if decoupled_heads else None
        self.q = nn.Linear(width, 1)
        self.future = nn.Linear(width, width)

    @classmethod
    def from_checkpoint(cls, saved):
        model = cls(raw=saved["arm"] == "raw_state", raw_skip=saved.get("raw_skip", False),
                    structured_pool=saved.get("structured_pool", False),
                    decoupled_heads=saved.get("decoupled_heads", False),
                    dropout=saved.get("dropout", 0.))
        model.load_state_dict(saved["online"], strict=True)
        return model

    def encode(self, history, valid):
        if self.backbone is not None:
            return self.backbone(history.masked_fill(~valid[:, None, :, None], 0.), valid)
        return None, self.raw(pooled_play_state(history, valid))

    def predict(self, scene, legal_plays, history=None, valid=None, entities=None):
        play = self.play.weight[None].expand(scene.shape[0], -1, -1)
        value_scene = scene
        if self.structured_pool:
            if entities is None:
                raise ValueError("Structured entity pooling requires per-entity encodings")
            value_scene = self.entity_readout(structured_entity_pool(entities, history, valid))
        if self.raw_skip:
            raw_scene = self.raw(pooled_play_state(history, valid))
            value_scene = raw_scene + .5 * value_scene
        value_hidden = self.fuse(torch.cat((value_scene[:, None].expand(-1, len(PLAYS), -1), play), dim=-1))
        if self.decoupled_heads:
            future_hidden = self.future_fuse(torch.cat((scene[:, None].expand(-1, len(PLAYS), -1), play), dim=-1))
        elif self.structured_pool or self.raw_skip:
            future_hidden = self.fuse(torch.cat((scene[:, None].expand(-1, len(PLAYS), -1), play), dim=-1))
        else:
            future_hidden = value_hidden
        return self.q(value_hidden).squeeze(-1).masked_fill(~legal_plays, INVALID_Q), self.future(future_hidden)

    def forward(self, history, valid, legal_plays):
        entities, scene = self.encode(history, valid)
        return self.predict(scene, legal_plays, history, valid, entities=entities)


class PlayLearner(nn.Module):
    def __init__(self, arm, seed, checkpoint=None, *, raw_skip=False, structured_pool=False,
                 decoupled_heads=False, dropout=0., freeze_encoder=False):
        super().__init__()
        if arm not in ("pretrained", "random_encoder", "raw_state") or (arm == "pretrained") != (checkpoint is not None):
            raise ValueError("Invalid play learning arm or checkpoint")
        self.online = PlayValue(raw=arm == "raw_state", raw_skip=raw_skip, structured_pool=structured_pool,
                                decoupled_heads=decoupled_heads, dropout=dropout)
        if checkpoint is not None:
            load_stage1(self.online.backbone, checkpoint, seed)
        if (raw_skip or freeze_encoder) and self.online.backbone is not None:
            self.online.backbone.requires_grad_(False)
        self.target = deepcopy(self.online).requires_grad_(False)

    @torch.no_grad()
    def update_target(self, momentum=.996):
        for target, source in zip(self.target.parameters(), self.online.parameters(), strict=True):
            target.lerp_(source, 1 - momentum)

    def loss(self, history, valid, legal, action, immediate, immediate_valid, returns, discount, bootstrap,
             bootstrap_valid, bootstrap_legal, bootstrap_reference=None, *, alpha_cql=0., decision_mask=None,
             bootstrap_margin=None, latent_weight=.5, reg_weight=.05, normalize_latent=False):
        entities, scene = self.online.encode(history, valid)
        q, next_latent = self.online.predict(scene, legal, history, valid, entities=entities)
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
        predicted_latent = next_latent[batch, action].float()
        target_latent = future_scene.float()
        if normalize_latent:
            width = predicted_latent.shape[-1]
            predicted_latent = F.layer_norm(predicted_latent, (width,))
            target_latent = F.layer_norm(target_latent, (width,))
        latent_loss = F.smooth_l1_loss(predicted_latent, target_latent)
        variance, covariance = masked_variance_covariance(entities, valid)
        if latent_weight:
            loss = loss + latent_weight * latent_loss
        if reg_weight:
            loss = loss + reg_weight * (variance + .04 * covariance)
        return loss, {**terms, "latent": latent_loss.detach(),
                      "variance": variance.detach(), "covariance": covariance.detach()}
