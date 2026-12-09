"""Fit conservative attacking play scores directly from matched Sumatra outcomes."""
from argparse import ArgumentParser
from math import sqrt
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .attack_dagger import PILOT_BLOCKS, PILOT_SEGMENTS, pilot_advances, read
from .conservative_campaign import collect_dagger
from .conservative_slate import coverage_interval, read_qualified_slates
from .experiment import checksum, write_json
from .export_play import INPUTS, examples_from
from .native_onnx import NativeSession, export_opset17
from .play_data import CONSERVATIVE_REWARD_WEIGHTS
from .play_evaluation import DIVISIONS, capture_stage, summarize_live
from .play_learning import INVALID_Q, PLAYS, PlayValue, gated_play, pooled_play_state, structured_entity_pool
from .tactical_live_eval import deployment_from_stage19c, stage_exports
from .train_entity import SEEDS


TARGETS = ("shots", "same_possession_xg", "turnovers", "goals")
RISK_LIMITS = (0., .10, .20)
RIDGE = .1
PILOT_MODELS = ("slate", "stage19c", "slate_random")
PILOT_ARMS = ("native", "native_repeat", *(f"{model}_{seed}" for model in PILOT_MODELS for seed in SEEDS))
BOUNDED_BONUS = .01
BOUNDED_SHOT_FLOOR = .10
BOUNDED_TEMPERATURE = .01


def targets_for(data, rows):
    wanted = {row["layout_seed"] for row in rows}
    slates = {row["layout_seed"]: row["outcomes"] for session in read(data / "manifest.json")["sessions"]
              if session["split"] in ("train", "validation") for row in session["layouts"] if row["layout_seed"] in wanted}
    values = []
    for row in rows:
        outcomes = slates[row["layout_seed"]]
        native = np.mean([[outcomes[play][field] for field in TARGETS] for play in ("native_auto", "native_anchor")], axis=0)
        alternatives = np.asarray([[outcomes[play][field] for field in TARGETS] for play in PLAYS[1:]])
        values.append(np.concatenate((np.zeros((1, len(TARGETS))), alternatives - native)))
    return np.stack(values)


def fit_ridge(features, targets):
    center = features.mean(axis=0)
    scale = features.std(axis=0).clip(min=1e-3)
    scaled = ((features - center) / scale).clip(-6, 6) / np.sqrt(features.shape[1])
    target = targets.reshape(len(targets), -1)
    intercept = target.mean(axis=0)
    dual = np.linalg.solve(scaled @ scaled.T + RIDGE * np.eye(len(scaled)), target - intercept)
    return center, scale, scaled.T @ dual, intercept


def constrained_scores(predictions, legal, turnover_limit):
    shots, xg, turnovers, _ = predictions.unbind(-1)
    supported = (shots > 0) & (xg >= 0) & (turnovers <= turnover_limit) & legal[:, 1:]
    alternatives = torch.where(supported, shots, INVALID_Q)
    return torch.cat((torch.zeros_like(alternatives[:, :1]), alternatives), dim=1)


class SlateReranker(nn.Module):
    """Freeze the state representation and predict the separate matched rollout endpoints."""

    def __init__(self, encoder, parameters, turnover_limit):
        super().__init__()
        self.encoder = encoder
        self.turnover_limit = turnover_limit
        for name, value in zip(("center", "scale", "weights", "intercept"), parameters, strict=True):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
        self.feature_norm = sqrt(self.center.numel())

    def features(self, history, valid):
        if self.encoder is None:
            return pooled_play_state(history, valid)
        entities, _ = self.encoder(history.masked_fill(~valid[:, None, :, None], 0.), valid)
        return structured_entity_pool(entities, history, valid)

    def endpoints(self, features):
        scaled = ((features - self.center) / self.scale).clamp(-6., 6.) / self.feature_norm
        return (scaled @ self.weights + self.intercept).reshape(-1, len(PLAYS) - 1, len(TARGETS))

    def forward(self, history, valid, legal):
        return constrained_scores(self.endpoints(self.features(history, valid)), legal, self.turnover_limit)


def bounded_scores(base, predicted, legal):
    shots, xg, turnovers, goals = predicted.unbind(-1)
    boost = (shots >= BOUNDED_SHOT_FLOOR) & (xg >= 0) & (turnovers <= 0) & (goals >= 0) & legal[:, 1:]
    return torch.cat((base[:, :1], base[:, 1:] + BOUNDED_BONUS * boost), dim=-1)


class BoundedSlatePolicy(nn.Module):
    """Apply the limited attacking bonus without replacing the existing TD ranking."""

    def __init__(self, base, head):
        super().__init__()
        self.base = base
        self.head = head

    def forward(self, history, valid, legal):
        entities, scene = self.base.encode(history, valid)
        base_q, _ = self.base.predict(scene, legal, history, valid, entities)
        endpoints = self.head.endpoints(structured_entity_pool(entities, history, valid))
        return bounded_scores(base_q, endpoints, legal)


def select_risk(results, model):
    averaged = {}
    for risk in RISK_LIMITS:
        metrics = [row["fits"][model]["candidates"][str(risk)]["versus_stage19c"] for row in results.values()]
        averaged[risk] = {field: sum(m[field]["mean"] for m in metrics) / len(metrics) for field in TARGETS}
    eligible = {risk: row for risk, row in averaged.items() if row["shots"] > 0 and row["same_possession_xg"] >= 0
                and row["turnovers"] <= .10 and row["goals"] >= -.05}
    chosen = max(eligible, key=lambda risk: (eligible[risk]["shots"], -risk)) if eligible else None
    return {"selected_turnover_limit": chosen, "mean_validation_deltas": averaged}


@torch.inference_mode()
def study(data, reference, output):
    torch.set_num_threads(2)
    rows = read_qualified_slates(data, splits={"train", "validation"})
    train = np.asarray([row["split"] == "train" for row in rows])
    val = ~train
    if (len(set(row["session"] for row, keep in zip(rows, train) if keep)) < 20
            or len(set(row["session"] for row, keep in zip(rows, val) if keep)) < 8):
        raise ValueError("Insufficient independent training or validation sessions")
    history = torch.from_numpy(np.stack([row["history"] for row in rows])).float()
    valid = torch.from_numpy(np.stack([row["valid"] for row in rows]))
    legal = torch.from_numpy(np.stack([row["legal"] for row in rows]))
    target = targets_for(data, rows)
    native = torch.zeros(len(rows), dtype=torch.long)
    indices = np.arange(len(rows))
    summary = read(reference / "summary.json")["members"]
    recorded, weights = {}, {}
    for seed in SEEDS:
        label = f"ac_tactical_{seed}"
        spec = summary[label]
        checkpoint = reference / "candidates" / f"{label}_cql_{spec['selected_alpha_cql']}" / "best.pt"
        digest = checksum(checkpoint)
        if digest != spec["checkpoint_sha256"]:
            raise ValueError(f"Stage 19C checkpoint changed for {label}")
        model = PlayValue.from_checkpoint(torch.load(checkpoint, weights_only=True, map_location="cpu")).eval()
        q, _ = model(history, valid, legal)
        baseline = gated_play(q, legal, native, spec["selected_margin"]).numpy()
        control = target[indices, baseline]
        entities, _ = model.encode(history, valid)
        torch.manual_seed(seed)
        random_encoder = PlayValue().backbone.eval()
        random, _ = random_encoder(history, valid)
        representations = {"ac_tactical": structured_entity_pool(entities, history, valid),
                           "raw_state": pooled_play_state(history, valid),
                           "random_encoder": structured_entity_pool(random, history, valid),
                           "play_mean": torch.zeros(len(rows), 1)}
        fits = {}
        for member, features in representations.items():
            params = fit_ridge(features.numpy()[train].astype(float), target[train, 1:])
            probe = SlateReranker(None, params, 0.)
            predictions = probe.endpoints(features)
            regression = (predictions.numpy() - target[:, 1:])[val]
            scores = {}
            for risk in RISK_LIMITS:
                choices = constrained_scores(predictions, legal, risk).argmax(-1).numpy()
                selected = target[indices, choices]
                scores[str(risk)] = {
                    "selection": choices[val].tolist(),
                    "overrides": int((choices[val] != 0).sum()),
                    "versus_native": {field: coverage_interval(selected[:, col], rows, val) for col, field in enumerate(TARGETS)},
                    "versus_stage19c": {field: coverage_interval(selected[:, col] - control[:, col], rows, val)
                                        for col, field in enumerate(TARGETS)},
                }
            fits[member] = {"rmse": dict(zip(TARGETS, np.sqrt((regression ** 2).mean(axis=(0, 1))).tolist(), strict=True)),
                            "candidates": scores}
            if member in ("ac_tactical", "random_encoder"):
                encoder = model.backbone if member == "ac_tactical" else random_encoder
                weights.setdefault(member, {})[seed] = {"encoder": encoder.state_dict(), "head": probe.state_dict()}
        recorded[str(seed)] = {"stage19c_sha256": digest, "baseline_choices": baseline[val].tolist(), "fits": fits}
    output.mkdir(parents=True, exist_ok=True)
    selection = {model: select_risk(recorded, model) for model in weights}
    checkpoint_path = output / "heads.pt"
    temporary = output / "heads.pt.partial"
    torch.save(weights, temporary)
    temporary.replace(checkpoint_path)
    write_json(output / "validation.json", {"manifest_sha256": checksum(data / "manifest.json"),
               "train_layouts": int(train.sum()), "validation_layouts": int(val.sum()),
               "validation_seeds": [row["layout_seed"] for row, keep in zip(rows, val) if keep],
               "targets": list(TARGETS), "risk_limits": list(RISK_LIMITS), "ridge": RIDGE, "runs": recorded,
               "selection": selection, "heads_sha256": checksum(checkpoint_path)})


def pilot_schedule():
    rng = np.random.default_rng(21_022)
    for side, (division, size) in enumerate(DIVISIONS):
        for block in range(PILOT_BLOCKS):
            for slot, arm in enumerate(rng.permutation(PILOT_ARMS).tolist()):
                yield {"name": f"slate_{division}_{block:02}_{arm}", "policy": arm, "block": block,
                       "division": division, "roster": [size, size], "play": 0, "seconds": 20,
                       "first": 1_040_000 + 1_000 * side + 40 * block + PILOT_SEGMENTS * slot,
                       "layout_first": 1_045_000 + 1_000 * side + PILOT_SEGMENTS * block,
                       "episodes": PILOT_SEGMENTS}


def export_heads(study_path, reference, output, sources, *, bounded=False):
    evidence = read(study_path / "validation.json")
    checkpoint = study_path / "heads.pt"
    if checksum(checkpoint) != evidence["heads_sha256"]:
        raise ValueError("The slate-head checkpoint differs from validation")
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    examples = examples_from(sources)
    original = deployment_from_stage19c(reference)
    policies = {f"stage19c_{seed}": original[f"pretrained_{seed}"] for seed in SEEDS}
    enabled = (("ac_tactical", "bounded"),) if bounded else (("ac_tactical", "slate"), ("random_encoder", "slate_random"))
    baseline = read(reference / "summary.json")["members"]
    for model, group in enabled:
        limit = evidence["selection"][model]["selected_turnover_limit"]
        if limit is None:
            raise ValueError(f"No registered slate policy qualified for {model}")
        for seed in SEEDS:
            state = weights[model][seed]
            parameters = [state["head"][field] for field in ("center", "scale", "weights", "intercept")]
            name = f"{group}_{seed}"
            path = output / name / "play_selector.onnx"
            path.parent.mkdir(parents=True, exist_ok=True)
            protocol = path.parent / "export.json"
            if bounded:
                label = f"ac_tactical_{seed}"
                spec = baseline[label]
                base_path = reference / "candidates" / f"{label}_cql_{spec['selected_alpha_cql']}" / "best.pt"
                digest = checksum(base_path)
                if digest != evidence["runs"][str(seed)]["stage19c_sha256"]:
                    raise ValueError(f"Stage 19C encoder differs from the calibrated head for seed {seed}")
                base = PlayValue.from_checkpoint(torch.load(base_path, weights_only=True, map_location="cpu"))
                handoff = BoundedSlatePolicy(base, SlateReranker(None, parameters, 0.)).eval()
                current = {"head_sha256": evidence["heads_sha256"], "base_sha256": digest,
                           "turnover_limit": 0., "shot_floor": BOUNDED_SHOT_FLOOR, "score_bonus": BOUNDED_BONUS}
            else:
                encoder = PlayValue().backbone.eval()
                encoder.load_state_dict(state["encoder"])
                handoff = SlateReranker(encoder, parameters, limit).eval()
                current = {"head_sha256": evidence["heads_sha256"], "turnover_limit": limit}
            if not protocol.exists():
                export_opset17(handoff, examples[0], path, INPUTS, ("q_values",))
                error = 0.
                with NativeSession(path, intra_threads=1) as session, torch.inference_mode():
                    for sample in examples:
                        expected = handoff(*sample).numpy()
                        feed = {key: value.numpy() for key, value in zip(INPUTS, sample, strict=True)}
                        actual = session.run(feed, ("q_values",))[0]
                        error = max(error, float(np.max(np.abs(actual - expected))))
                write_json(protocol, {**current, "q_error": error, "model_sha256": checksum(path)})
            exported = read(protocol)
            if any(exported[key] != value for key, value in current.items()) or exported["model_sha256"] != checksum(path) or exported["q_error"] >= 1e-5:
                raise ValueError(f"Slate policy export failed parity or provenance for {name}")
            policies[name] = {"margin": original[f"pretrained_{seed}"]["margin"] if bounded else 0.,
                              "graph": path, "onnx_sha256": exported["model_sha256"]}
    return policies


def pilot(study_path, reference, output, sources, classes, java, controller, workers, port):
    torch.set_num_threads(1)
    policies = export_heads(study_path, reference, output / "exports", sources)
    staged = stage_exports(policies, output / "staged_exports")
    margins = {arm: row["margin"] for arm, row in policies.items()}
    rows = capture_stage(output / "rollouts", list(pilot_schedule()), classes, java, controller, workers, port,
                         staged, policy_margins=margins, learned_arms=tuple(policies),
                         reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
    evidence = summarize_live(rows, live_arms=PILOT_ARMS, seed_arms=PILOT_MODELS, goal_difference=True)
    if evidence["paired_exact_initial_kinematics"] != 2 * PILOT_BLOCKS * PILOT_SEGMENTS:
        raise ValueError("Slate-head pilot must reproduce all registered paired initial states")
    write_json(output / "results.json", evidence)


def dagger(pilot_dir, output, classes, java, controller, workers, port):
    evidence_path = pilot_dir / "results.json"
    evidence = read(evidence_path)
    schedule = read(pilot_dir / "rollouts/schedule.json")
    paired = 2 * PILOT_BLOCKS * PILOT_SEGMENTS
    if (schedule["schedule"] != list(pilot_schedule()) or evidence["episodes"] != paired * len(PILOT_ARMS)
            or evidence["paired_exact_initial_kinematics"] != paired or not pilot_advances(evidence)):
        raise ValueError("The slate policy has not qualified on its registered live pilot")
    deployed = {}
    for seed in SEEDS:
        arm = f"slate_{seed}"
        graph = pilot_dir / "staged_exports" / arm / "play_selector.onnx"
        if checksum(graph) != schedule["model_sha256"][arm]:
            raise ValueError(f"DAgger graph differs from the qualified slate pilot for seed {seed}")
        deployed[seed] = {"graph": graph, "margin": schedule["deployment"]["margin_by_arm"][arm]}
    collect_dagger(output, classes, java, controller, workers, port, deployed, checksum(evidence_path), behavior_source="slate")


def bounded_dagger(study_path, reference, previous_pilot, output, sources, classes, java, controller, workers, port):
    """Collect training data from bounded AC-Tactical exploration after the two pilot comparisons."""
    torch.set_num_threads(1)
    previous = read(previous_pilot)
    if previous["paired_exact_initial_kinematics"] != 2 * PILOT_BLOCKS * PILOT_SEGMENTS:
        raise ValueError("The bounded behavior requires a complete aggressive-policy pilot")
    exports = output.parent / "bounded_exports"
    policies = export_heads(study_path, reference, exports, sources, bounded=True)
    deployed = {seed: policies[f"bounded_{seed}"] for seed in SEEDS}
    evidence = output.parent / "bounded_behavior.json"
    write_json(evidence, {"mode": "exploratory on-policy training", "shot_floor": BOUNDED_SHOT_FLOOR,
                         "score_bonus": BOUNDED_BONUS, "turnover_limit": 0., "temperature": BOUNDED_TEMPERATURE,
                         "previous_pilot_sha256": checksum(previous_pilot),
                         "validation_sha256": checksum(study_path / "validation.json"),
                         "exports": {str(seed): read(exports / f"bounded_{seed}" / "export.json") for seed in SEEDS}})
    collect_dagger(output, classes, java, controller, workers, port, deployed, checksum(evidence),
                   behavior_source="bounded_slate", temperature=BOUNDED_TEMPERATURE)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("study")
    experiment = commands.add_parser("pilot")
    collection = commands.add_parser("dagger")
    bounded = commands.add_parser("bounded-dagger")
    for command in (fit, experiment, bounded):
        for key in ("reference", "output"):
            command.add_argument(f"--{key}", type=Path, required=True)
    fit.add_argument("--data", type=Path, required=True)
    experiment.add_argument("--study-path", type=Path, required=True)
    collection.add_argument("--pilot-dir", type=Path, required=True)
    collection.add_argument("--output", type=Path, required=True)
    bounded.add_argument("--study-path", type=Path, required=True)
    bounded.add_argument("--previous-pilot", type=Path, required=True)
    for command, port in ((experiment, 34000), (collection, 32600), (bounded, 32600)):
        for key in ("classes", "java", "controller"):
            command.add_argument(f"--{key}", type=Path, required=True)
        command.add_argument("--port", type=int, default=port)
        command.add_argument("--workers", type=int, default=3)
    experiment.add_argument("--sources", nargs="+", type=Path, required=True)
    bounded.add_argument("--sources", nargs="+", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    {"study": study, "pilot": pilot, "dagger": dagger, "bounded-dagger": bounded_dagger}[command](**args)


if __name__ == "__main__":
    main()
