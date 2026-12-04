"""Held-out fitted Q evaluation for a policy that tracks its active play and remaining hold."""
from hashlib import sha256
from pathlib import Path

import torch
from torch.nn import functional as F

from .experiment import checksum
from .play_learning import PLAYS, PlayValue, gated_play, pooled_play_state


FQE_GAMMA = .97
FQE_RIDGE = .02
FQE_ITERATIONS = 40
MARGINS = (0., .025, .075, .15, .30)


def policy_choices(q, legal, current, held, margin):
    proposed = gated_play(q, legal, current, margin)
    keep = legal.gather(-1, current.unsqueeze(-1)).squeeze(-1) & (held > 0)
    return torch.where(keep, current, proposed)


def context(rows):
    previous = F.pad(rows["previous_play"], (0, 1))
    held = F.pad(rows["hold_before"], (0, 1))
    return previous, held


@torch.inference_mode()
def shared_features(rows):
    history, valid = rows["history"], rows["valid"]
    n, ticks = history.shape[:2]
    pooled = torch.cat([pooled_play_state(h, mask) for h, mask in zip(
        history.flatten(0, 1).split(512), valid.flatten(0, 1).split(512), strict=True)]).reshape(n, ticks, -1)
    previous, held = context(rows)
    time = rows.get("time_remaining")
    if time is None:
        time = torch.linspace(1., 0., ticks, device=history.device).expand(n, -1)
    return torch.cat((pooled, F.one_hot(previous, len(PLAYS)).float(), held[..., None].float() / 3., time[..., None]), dim=-1)


@torch.inference_mode()
def model_values(rows, model):
    keys = ("history", "valid", "legal")
    size = rows["legal"].shape[:2]
    inputs = (rows[key].flatten(0, 1).split(512) for key in keys)
    return torch.cat([model(*batch)[0] for batch in zip(*inputs, strict=True)]).reshape(*size, len(PLAYS))


class FittedQ:
    """A shared regularized linear evaluator with fixed Fourier features and per-play heads."""
    @torch.inference_mode()
    def __init__(self, train, validation, *, decision_targets=None):
        train_x, validation_x = (shared_features(rows) for rows in (train, validation))
        flatten = train_x[:, :-1].flatten(0, 1)
        self.scale = flatten.std(0, unbiased=False).clamp_min(.001)
        self.mean = flatten.mean(0)
        random = torch.Generator(device=train_x.device).manual_seed(1717)
        dim = train_x.shape[-1]
        self.weight = torch.randn((dim, 64), generator=random, device=train_x.device) / dim ** .5
        self.phase = 2 * torch.pi * torch.rand(64, generator=random, device=train_x.device)
        train_x = self.transform(train_x)
        self.validation_x = self.transform(validation_x)
        self.next_indices = None
        if decision_targets is None:
            self.reward = train["reward"]
            self.discount = FQE_GAMMA * (~train["done"]).float()
            self.next_x = train_x[:, 1:]
            design = train_x[:, :-1]
            actions = train["action"]
        else:
            episode, tick = decision_targets["decision_mask"].nonzero(as_tuple=True)
            self.next_indices = (episode, decision_targets["bootstrap"][episode, tick])
            self.reward = decision_targets["returns"][episode, tick]
            self.discount = decision_targets["discount"][episode, tick]
            self.next_x = train_x[self.next_indices]
            design, actions = train_x[episode, tick], train["action"][episode, tick]
        self.groups = []
        self.action_counts = []
        for action in range(len(PLAYS)):
            selected = actions == action
            features = design[selected]
            count = len(features)
            if not count:
                raise ValueError(f"FQE has no logged support for play {action}")
            gram = features.T @ features + count * FQE_RIDGE * torch.eye(features.shape[-1], device=features.device)
            self.groups.append((selected, features.T.contiguous(), torch.linalg.cholesky(gram)))
            self.action_counts.append(count)

    def transform(self, values):
        z = ((values - self.mean) / self.scale).clamp(-8., 8.)
        return torch.cat((torch.ones_like(z[..., :1]), z, (z @ self.weight + self.phase).cos()), dim=-1)

    @torch.inference_mode()
    def fit_weights(self, choices_train):
        choice = choices_train[:, 1:] if self.next_indices is None else choices_train[self.next_indices]
        choice = choice.unsqueeze(-1)
        target = self.reward
        for _ in range(FQE_ITERATIONS):
            weights = torch.cat([torch.cholesky_solve((features @ target[selected])[:, None], gram)
                                 for selected, features, gram in self.groups], dim=-1)
            next_values = (self.next_x @ weights).gather(-1, choice).squeeze(-1)
            target = self.reward + self.discount * next_values
        return weights

    @torch.inference_mode()
    def estimate(self, choices_train, choices_validation):
        weights = self.fit_weights(choices_train)
        start = (self.validation_x[:, 0] @ weights).gather(-1, choices_validation[:, :1]).squeeze(-1)
        if not torch.isfinite(start).all():
            raise RuntimeError("Fitted Q produced nonfinite held-out values")
        return {"fqe_initial_value": start.mean().item(), "validation_episodes": len(start),
                "fqe_initial_std": start.std(unbiased=False).item(), "fqe_training_action_counts": self.action_counts,
                "heldout_chosen_play_counts": torch.bincount(choices_validation.flatten(), minlength=len(PLAYS)).tolist()}


def evaluate(checkpoint: Path, train, validation, nuisance):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = PlayValue.from_checkpoint(saved)
    model.eval().to(train["history"].device)
    values = [model_values(rows, model) for rows in (train, validation)]
    contexts = [(rows["legal"], *context(rows)) for rows in (train, validation)]
    result = []
    for margin in MARGINS:
        train_choices, validation_choices = [policy_choices(q, *settings, margin) for q, settings in zip(values, contexts, strict=True)]
        result.append({"margin": margin, **nuisance.estimate(train_choices, validation_choices)})
    return result


@torch.inference_mode()
def audit_selected_choices(sweep, members, validation):
    """Count learned deviations at free decisions in the registered validation contexts."""
    legal = validation["legal"]
    previous, held = context(validation)
    free = (held == 0) & (legal.sum(-1) > 1)
    reference = torch.where(legal.gather(-1, previous.unsqueeze(-1)).squeeze(-1), previous, 0)
    audit = {}
    for name, member in members.items():
        selected = member["selected"]
        path = sweep / "candidates" / selected["candidate"] / "best.pt"
        digest = checksum(path)
        if digest != selected["checkpoint_sha256"]:
            raise ValueError(f"Selected checkpoint changed for {name}")
        saved = torch.load(path, weights_only=True, map_location="cpu")
        model = PlayValue.from_checkpoint(saved).to(legal.device)
        model.eval()
        values = model_values(validation, model)
        moves = policy_choices(values, legal, previous, held, selected["margin"])
        if torch.bincount(moves.flatten(), minlength=len(PLAYS)).tolist() != selected["heldout_chosen_play_counts"]:
            raise ValueError(f"Selected validation choices differ from the fitted Q evaluation for {name}")
        audit[name] = {"checkpoint_sha256": digest, "margin": selected["margin"],
                       "free_choices": int(free.sum()), "overrides": int((free & (moves != reference)).sum()),
                       "choice_sha256": sha256(moves.cpu().numpy().tobytes()).hexdigest()}
    return audit


def prefix_support(actions, choices, propensities, horizons=(1, 4, 10, 20, 30)):
    """Estimate the logged support of deterministic policy choices along full prefixes."""
    if (actions.shape != choices.shape or actions.shape != propensities.shape
            or not torch.isfinite(propensities).all() or (propensities <= 0).any() or (propensities > 1).any()):
        raise ValueError("Observed action propensities must be finite logged probabilities")
    matched = (actions == choices).cumprod(dim=1).bool()
    odds = -propensities.double().log().cumsum(dim=1)
    summary = {}
    for ticks in horizons:
        weights = odds[matched[:, ticks - 1], ticks - 1]
        scaled = (weights - weights.max()).exp() if len(weights) else weights
        ess = (scaled.sum().square() / scaled.square().sum()).item() if len(weights) else 0.
        summary[ticks] = {"matching_prefixes": len(weights), "effective_sample_size": ess}
    return summary
