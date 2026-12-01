"""Estimate action outcome means and repeat variability from matching simulator starts."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .support_campaign import ACTIONS
from .support_corpus import pack_layout
from .support_outcomes import OUTCOME_FIELDS, label_rollout
from .support_repeat_audit import candidate_events, groups, physics_signature


def held_out_repeat_selection(raw):
    """Use only other executions of each layout to select a safer shot-improving action."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 4 or raw.shape[1] < 3 or raw.shape[2:] != (len(ACTIONS), len(OUTCOME_FIELDS)) or not np.isfinite(raw).all():
        raise ValueError("Expected layouts with at least three repeats and the registered action/outcome schema")
    shot, risk = (OUTCOME_FIELDS.index(name) for name in ("same_pos_shot", "turnover"))
    choices, effects = [], []
    for held_out in range(raw.shape[1]):
        train = np.delete(raw, held_out, axis=1).mean(axis=1)
        safe = train[:, :, risk] <= train[:, :1, risk]
        scores = np.where(safe, train[:, :, shot], -np.inf)
        # Candidate zero wins ties, so a positive observed shot gain is required for an override.
        picked = scores.argmax(axis=1)
        observed = raw[:, held_out]
        effects.append(observed[np.arange(len(raw)), picked] - observed[:, 0])
        choices.append(picked)
    effects = np.stack(effects, axis=1)
    return {"selection": "Highest mean same-possession shot rate among actions with training-repeat turnover no higher than native; native wins ties.",
            "scope": "Development diagnostic with repeated known layouts. Folds overlap; this does not measure unseen-layout generalization.",
            "held_out_choices": np.stack(choices, axis=1).tolist(),
            "native_relative_effect_mean": dict(zip(OUTCOME_FIELDS, effects.mean(axis=(0, 1)).tolist(), strict=True)),
            "held_out_effects": effects.tolist(), "layout_count": raw.shape[0], "repeat_count": raw.shape[1],
            "overrides": int(np.count_nonzero(choices))}


def aggregate(sources):
    if len(sources) < 2 or len({source.resolve() for source in sources}) != len(sources):
        raise ValueError("Independent repeat files are required")
    protocols = [json.loads((source.parent / "protocol.json").read_text()) for source in sources]
    keys = ("sumatra_pin", "start_generator", "synchronous_skills", "lockstep_warmup", "seed_native_math",
            "stable_bot_id_hash", "seeded_pathfinder", "ordered_pass_sampling", "pretrigger_actuator_policy", "paused_release",
            "warm_decision_path_during_halt", "action_order_policy")
    signature = [{key: protocol.get(key) for key in keys} for protocol in protocols]
    if any(row != signature[0] for row in signature[1:]):
        raise ValueError("Repeat means require the same simulator policy and protocol")
    versions = [json.loads((source.parent / "build.json").read_text())["compiler_sources"] for source in sources]
    if any(version != versions[0] for version in versions[1:]):
        raise ValueError("Repeat captures use different compiled source versions")
    included, audit = [], []
    with ExitStack() as stack:
        streams = [groups(stack.enter_context(source.open(encoding="utf-8"))) for source in sources]
        for repeats in zip(*streams, strict=True):
            layout_ids, trials = zip(*repeats, strict=True)
            if len(set(layout_ids)) != 1:
                raise ValueError("Repeat layout schedules differ")
            quality = [pack_layout(rows)[0] for rows in trials]
            same_family = len({row["family"] for row in quality}) == 1
            same_start = len({physics_signature(row["intervention_state"]) for rows in trials for row in rows}) == 1
            same_history = len({tuple(map(physics_signature, row["history"])) for rows in trials for row in rows}) == 1
            same_candidates = len({json.dumps(candidate_events(row), sort_keys=True) for rows in trials for row in rows}) == 1
            same_context = len({json.dumps(row["decision_context"], sort_keys=True) for rows in trials for row in rows}) == 1
            retain = same_family and same_start and same_history and same_candidates and same_context and all(row["included"] for row in quality)
            audit.append({"layout": layout_ids[0], "family": quality[0]["family"], "included": retain,
                          "repeat_eligibility": [row["eligible_by_action"] for row in quality],
                          "same_start": same_start, "same_history": same_history,
                          "same_candidates": same_candidates, "same_context": same_context})
            if not retain:
                continue
            labels = [[label_rollout(row) for row in rows] for rows in trials]
            outcomes = np.asarray([[[float(row[field]) for field in OUTCOME_FIELDS]
                                    for row in repeat] for repeat in labels])
            effects = outcomes - outcomes[:, :1]
            included.append({"layout": layout_ids[0], "family": quality[0]["family"], "repeats": len(sources),
                             "outcome_mean": outcomes.mean(axis=0).tolist(),
                             "outcome_repeat_std": outcomes.std(axis=0, ddof=1).tolist(),
                             "native_relative_effect_mean": effects.mean(axis=0).tolist(),
                             "native_relative_effect_repeat_std": effects.std(axis=0, ddof=1).tolist(),
                             "raw_repeat_outcomes": outcomes.tolist()})
    if not audit:
        raise ValueError("No scheduled starts")
    selection = None
    if included and len(sources) >= 3:
        selection = held_out_repeat_selection([row["raw_repeat_outcomes"] for row in included])
    return {"schema": "support-repeat-expectations-v1", "actions": ACTIONS, "outcomes": OUTCOME_FIELDS,
            "sources": [{"path": str(source.resolve()), "sha256": checksum(source)} for source in sources],
            "protocol": signature[0], "scheduled_layouts": len(audit), "retained_layouts": len(included),
            "repeats_per_action": len(sources), "audit": audit, "layouts": included, "held_out_repeat_selection": selection,
            "scope": "Descriptive repeat means and sample deviations. These development estimates have no evaluation confidence claim."}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = aggregate(args.sources)
    write_json(args.output, result)
    print({key: result[key] for key in ("scheduled_layouts", "retained_layouts", "repeats_per_action")})
