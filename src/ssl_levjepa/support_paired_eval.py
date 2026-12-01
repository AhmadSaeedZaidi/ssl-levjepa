"""Compare complete live support policies using paired starting-state clusters.

This is an analysis tool, not a policy selector. Its input specification fixes arm
paths, contrasts, bootstrap seed and optional generation-session clusters. Keep
that specification with the experiment before inspecting held-out outcomes.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .support_eval import audit_run
from .support_outcomes import OUTCOME_FIELDS

SIMULATOR_KEYS = ("sumatra_pin", "start_generator", "synchronous_skills", "lockstep_warmup", "min_legal",
                  "seed_native_math", "paused_release", "reset_skill_module", "normalize_held_command_feedback",
                  "stable_bot_id_hash", "seeded_pathfinder", "ordered_pass_sampling", "action_order_policy",
                  "action_order_seed", "release_physics_ticks_before_t0", "decision_schedule",
                  "pretrigger_actuator_policy", "hash_schema", "execution_contract", "warm_decision_path_during_halt")


def paired_effect(left, references, clusters, *, seed, draws):
    """Equal weight per start; resample clusters, retaining every arm/repeat."""
    left, references = np.asarray(left, dtype=float), np.asarray(references, dtype=float)
    if (left.ndim != 1 or not len(left) or references.ndim != 2 or not len(references)
            or references.shape[1] != len(left) or len(clusters) != len(left)
            or not np.isfinite(left).all() or not np.isfinite(references).all() or draws < 1000):
        raise ValueError("Complete finite paired endpoints and at least 1000 bootstrap draws required")
    delta = left - references.mean(axis=0)
    _, groups, sizes = np.unique(clusters, return_inverse=True, return_counts=True)
    sums = np.bincount(groups, weights=delta)
    interval = None
    if len(sizes) > 1:
        rng = np.random.default_rng(seed)
        estimates = []
        # Bound memory for thousands of layouts and many bootstrap repetitions.
        for begin in range(0, draws, 128):
            indices = rng.integers(len(sizes), size=(min(128, draws - begin), len(sizes)))
            estimates.extend((sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)).tolist())
        interval = np.quantile(estimates, [.025, .975]).tolist()
    return {"delta_per_start": float(delta.mean()), "cluster_ci95": interval,
            "starts": len(left), "clusters": len(sizes),
            "positive_clusters": int(np.count_nonzero(sums > 0)),
            "negative_clusters": int(np.count_nonzero(sums < 0))}


def index_rows(records):
    result = {row["layout_id"]: row for row in records}
    if not records or len(result) != len(records):
        raise ValueError("Empty or duplicate starting layouts")
    return result


def analyze(arms, contrasts, *, cluster_by_layout=None, seed=20261130, draws=10000):
    indexed = {name: index_rows(rows) for name, rows in arms.items()}
    if not {"native", "native_repeat"} <= indexed.keys():
        raise ValueError("Both independent native controls are required")
    layouts = sorted(indexed["native"])
    if any(set(rows) != set(layouts) for rows in indexed.values()):
        raise ValueError("Every arm must cover exactly the same scheduled starts")
    if cluster_by_layout is None:
        cluster_by_layout = {layout: str(layout) for layout in layouts}
    if set(cluster_by_layout) != set(layouts) or any(not str(v) for v in cluster_by_layout.values()):
        raise ValueError("Generation-session mapping must cover every scheduled layout exactly")
    keys = set(indexed["native"][layouts[0]]["input_fingerprints"])
    if not keys:
        raise ValueError("Missing initial-state evidence")
    parity, eligibility, matched, common_eligible = {}, {}, [], []
    for layout in layouts:
        values = [rows[layout] for rows in indexed.values()]
        if len({row["family"] for row in values}) != 1:
            raise ValueError("Scenario families differ across paired policies")
        if any(set(row["input_fingerprints"]) != keys for row in values):
            raise ValueError("Initial-state evidence schema changed")
        matches = {key: len({row["input_fingerprints"][key] for row in values}) == 1 for key in keys}
        for key, value in matches.items():
            parity[key] = parity.get(key, 0) + int(value)
        if all(matches.values()):
            matched.append(layout)
            if all(row["eligible"] for row in values):
                common_eligible.append(layout)
    for name, rows in indexed.items():
        eligibility[name] = sum(row["eligible"] for row in rows.values())
    maximum = max(eligibility.values())
    gap = (maximum - min(eligibility.values())) / maximum if maximum else None
    scopes = {"all_scheduled": layouts, "matched_inputs": matched, "paired_eligible": common_eligible}
    effects = {}
    seen = set()
    for contrast in contrasts:
        name, left, right = contrast["name"], contrast["left"], contrast["right"]
        left_arms = [left] if isinstance(left, str) else left
        if (name in seen or not left_arms or not right or len(set(right)) != len(right)
                or len(set(left_arms)) != len(left_arms) or set(left_arms).intersection(right)
                or any(arm not in indexed for arm in [*left_arms, *right])):
            raise ValueError("Invalid, duplicated or self-referential contrast")
        seen.add(name)
        effects[name] = {"left": left, "left_arms_averaged_within_start": left_arms,
                         "reference_arms_averaged_within_start": right, "scopes": {}}
        for scope, selected in scopes.items():
            effects[name]["scopes"][scope] = {
                field: paired_effect(np.mean([[indexed[arm][layout]["outcomes"][field] for layout in selected]
                                              for arm in left_arms], axis=0),
                    [[indexed[arm][layout]["outcomes"][field] for layout in selected] for arm in right],
                    [str(cluster_by_layout[layout]) for layout in selected], seed=seed, draws=draws)
                for field in OUTCOME_FIELDS} if selected else None
            if selected and len(left_arms) > 1:
                for field in OUTCOME_FIELDS:
                    baseline = np.mean([[indexed[arm][layout]["outcomes"][field] for layout in selected]
                                        for arm in right], axis=0)
                    per_arm = {arm: float(np.mean([indexed[arm][layout]["outcomes"][field] for layout in selected] - baseline))
                               for arm in left_arms}
                    effects[name]["scopes"][scope][field].update(
                        per_left_arm_point_effects=per_arm,
                        left_arm_effect_std_ddof1=float(np.std(list(per_arm.values()), ddof=1)))
    return {"scheduled_starts_per_arm": len(layouts), "eligible_starts_by_arm": eligibility,
            "eligibility_relative_gap": gap,
            "input_parity": {key: value / len(layouts) for key, value in sorted(parity.items())},
            "all_inputs_match_fraction": len(matched) / len(layouts),
            "matched_layouts": matched, "paired_eligible_layouts": common_eligible,
            "pairing_quality_pass": len(matched) / len(layouts) >= .98 and gap is not None and gap < .01,
            "effects": effects, "bootstrap": {"seed": seed, "draws": draws,
                "unit": "generation session if explicitly supplied, otherwise starting layout",
                "interval": "95% marginal percentile; no multiple-comparison adjustment",
                "one_cluster": "Interval unavailable; no evidence of significance"},
            "limitations": ["Equal observed inputs do not imply identical stochastic future trajectories.",
                "Paired eligibility conditions on all arms; scheduled-start effects remain reported.",
                "Native repeats are averaged within starts, never counted as extra independent layouts.",
                "Multi-arm means are averages of separate executed policies, not deployment ensembles. Cluster intervals condition on the supplied trained seeds; their variability is reported separately.",
                "Intervals are descriptive; a final victory requires preregistered endpoints, all controls and multiple training seeds."]}


def evaluate(spec_path, output):
    if output.exists():
        raise FileExistsError(output)
    spec = json.loads(spec_path.read_text())
    arms, audits, protocols, sources = {}, {}, {}, {}
    paths, simulator_signature = set(), None
    for name, raw_path in spec["arms"].items():
        run = Path(raw_path).resolve()
        if run in paths:
            raise ValueError("Independent controls cannot reuse the same source capture")
        paths.add(run)
        audit = audit_run(run)
        sources[name] = audit["source_sha256"]
        audits[name] = audit
        protocols[name] = json.loads((run / "protocol.json").read_text())
        signature = ({key: protocols[name].get(key) for key in SIMULATOR_KEYS},
                     json.loads((run / "build.json").read_text())["compiler_sources"])
        if simulator_signature is not None and signature != simulator_signature:
            raise ValueError("Paired policies use different simulator protocols or Java implementations")
        simulator_signature = signature
        arms[name] = [json.loads(line) for line in (run / "policy_rows.jsonl").read_text().splitlines()]
    for name in ("native", "native_repeat"):
        if name not in audits or audits[name]["fixed_policy_action"] != 0 or audits[name]["live_policy"] is not None:
            raise ValueError("Native and native-repeat must be actual unlearned native controls")
    clusters = spec.get("generation_session_by_layout")
    if clusters is None and any(not p.get("fresh_process_per_layout") for p in protocols.values()):
        raise ValueError("Shared-JVM collection requires explicit generation-session clusters")
    result = analyze(arms, spec["contrasts"],
                     cluster_by_layout={int(k): str(v) for k, v in clusters.items()} if clusters is not None else None,
                     seed=spec.get("bootstrap_seed", 20261130), draws=spec.get("bootstrap_draws", 10000))
    result.update({"arm_audits": audits, "spec_sha256": checksum(spec_path), "sources_sha256": sources,
                   "analysis_scope": spec.get("scope"),
                   "identical_capture_hashes": len(set(sources.values())) != len(sources),
                   "capture_independence": "Distinct run paths required. Separate execution provenance must also be reviewed; identical bytes alone do not establish reuse."})
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.spec, args.output)
