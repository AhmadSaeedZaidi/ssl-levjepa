"""Future-informed action-set diagnostics, never a policy-quality evaluation."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .support_campaign import ACTIONS
from .support_corpus import pack_layout
from .support_outcomes import OUTCOME_FIELDS
from .support_repeat_audit import groups


def global_binary_oracle(primary, risk):
    """Multiple-choice knapsack: maximize observed shots under native total turnover."""
    primary, risk = np.asarray(primary), np.asarray(risk)
    if (primary.ndim != 2 or primary.shape != risk.shape or primary.shape[1] != 5 or not len(primary)
            or not np.isin(primary, [0, 1]).all() or not np.isin(risk, [0, 1]).all()):
        raise ValueError("Expected complete binary K5 observed outcomes")
    budget = int(risk[:, 0].sum())
    score = np.full(budget + 1, -1, dtype=int)
    overrides = np.full(budget + 1, len(primary) + 1, dtype=int)
    score[0], overrides[0] = 0, 0
    parents = []
    for shot, turnover in zip(primary, risk, strict=True):
        next_score, next_overrides = np.full_like(score, -1), np.full_like(overrides, len(primary) + 1)
        previous = np.full((budget + 1, 2), -1, dtype=int)
        for used in np.flatnonzero(score >= 0):
            for action in range(5):
                cost = used + int(turnover[action])
                if cost > budget:
                    continue
                value, changed = score[used] + int(shot[action]), overrides[used] + int(action != 0)
                if value > next_score[cost] or (value == next_score[cost] and changed < next_overrides[cost]):
                    next_score[cost], next_overrides[cost] = value, changed
                    previous[cost] = [used, action]
        score, overrides = next_score, next_overrides
        parents.append(previous)
    used = max(range(budget + 1), key=lambda b: (score[b], -overrides[b], -b))
    choices = []
    for previous in reversed(parents):
        used, action = previous[used]
        if action < 0:
            raise RuntimeError("The feasible native baseline disappeared")
        choices.append(action)
    choices = np.array(choices[::-1])
    if risk[np.arange(len(risk)), choices].sum() > budget:
        raise RuntimeError("Oracle exceeded its native turnover budget")
    return choices


def action_frontier(outcomes):
    values = np.asarray(outcomes, dtype=float)
    if values.ndim != 3 or values.shape[1:] != (5, len(OUTCOME_FIELDS)) or not len(values) or not np.isfinite(values).all():
        raise ValueError("Complete finite observed K5 outcomes are required")
    shot, turnover = (values[..., OUTCOME_FIELDS.index(field)] for field in ("same_pos_shot", "turnover"))
    # Native wins ties; these choices use future labels and are not achievable-policy estimates.
    safe = np.where(turnover <= turnover[:, :1], shot, -np.inf).argmax(1)
    unconstrained = shot.argmax(1)
    global_safe = global_binary_oracle(shot, turnover)
    methods = {"native": np.zeros(len(values), dtype=int), "per_layout_observed_safe_oracle": safe,
               "unconstrained_observed_shot_oracle": unconstrained, "global_observed_turnover_budget_oracle": global_safe}
    for index, name in enumerate(ACTIONS[1:], 1):
        methods["fixed_" + name] = np.full(len(values), index)
    report = {}
    for name, choices in methods.items():
        chosen = values[np.arange(len(values)), choices]
        report[name] = {"overrides": int(np.count_nonzero(choices)), "choices": choices.tolist(),
                        "means": dict(zip(OUTCOME_FIELDS, chosen.mean(0).tolist(), strict=True)),
                        "native_relative_means": dict(zip(OUTCOME_FIELDS, (chosen - values[:, 0]).mean(0).tolist(), strict=True))}
    return report


def audit(sources, output):
    seen, layouts, excluded, provenance = set(), [], Counter(), []
    for source in sources:
        provenance.append({"path": str(source.resolve()), "sha256": checksum(source)})
        with source.open(encoding="utf-8") as stream:
            for layout, rows in groups(stream):
                if layout in seen:
                    raise ValueError("Do not treat repeated executions of a layout as independent layouts")
                seen.add(layout)
                if not 0 <= layout < 100000:
                    raise ValueError("Action-set diagnosis is restricted to development layouts")
                quality, packed = pack_layout(rows)
                if packed is None:
                    excluded["mismatched_or_ineligible"] += 1
                    continue
                layouts.append({"layout": layout, "family": quality["family"], "outcomes": packed["outcomes"].tolist()})
    if not layouts:
        raise ValueError("No fully matched eligible K5 layouts")
    result = {"scheduled_layouts": len(seen), "retained_layouts": len(layouts), "excluded": dict(excluded),
              "sources": provenance, "layouts": layouts,
              "frontier": action_frontier([row["outcomes"] for row in layouts]),
              "scope": "Future-informed development diagnostic only. One stochastic execution per candidate is not its expected value. No superiority, confidence interval or deployable-policy claim.",
              "risk": "Registered any-opponent-recovery turnover, including recovery after shots. No target replacement.",
              "fixed_controls": "All predefined rules are reported; final fixed-rule selection must use validation only."}
    write_json(output, result)
    return {key: value for key, value in result.items() if key not in {"layouts", "sources"}}


def eligible_balance(layouts):
    """Audit the task distribution after the complete legal K5 filter."""
    if (not layouts or len({row["layout"] for row in layouts}) != len(layouts)
            or any(type(row["layout"]) is not int or not 0 <= row["layout"] < 100000 for row in layouts)):
        raise ValueError("Unique eligible development layouts required")
    by_family = {}
    shot, same, risk = (OUTCOME_FIELDS.index(name) for name in ("shot_2.5s", "same_pos_shot", "turnover"))
    from .support_campaign import FAMILIES
    for family in FAMILIES:
        rows = [row for row in layouts if row["family"] == family]
        values = np.asarray([row["outcomes"] for row in rows], dtype=float)
        if rows and (values.shape != (len(rows), 5, len(OUTCOME_FIELDS)) or not np.isfinite(values).all()
                     or not np.isin(values[..., :6], [0., 1.]).all()):
            raise ValueError("Complete finite K5 outcomes required")
        by_family[family] = {"eligible": len(rows),
            "native_shot_starts": int(values[:, 0, shot].sum()) if rows else 0,
            "native_same_possession_shot_starts": int(values[:, 0, same].sum()) if rows else 0,
            "native_turnover_starts": int(values[:, 0, risk].sum()) if rows else 0}
    if sum(row["eligible"] for row in by_family.values()) != len(layouts):
        raise ValueError("Unregistered eligible family")
    shots = sum(row["native_shot_starts"] for row in by_family.values())
    share = max(row["native_shot_starts"] for row in by_family.values()) / shots if shots else None
    return {"eligible_layouts": len(layouts), "by_family": by_family, "native_shot_starts": shots,
            "largest_eligible_native_shot_start_share": share,
            "all_families_have_eligible_native_shots": all(row["native_shot_starts"] > 0 for row in by_family.values()),
            "eligible_shot_start_share_lte_35_percent": share is not None and share <= .35,
            "scope": "Supplementary eligible-only coverage check, not a replacement for the registered all-start Gate0. Counts shot starts, not multiple kicks within one start."}


def audit_eligible_coverage(frontier, qualification, output):
    if output.exists():
        raise FileExistsError(output)
    report = json.loads(frontier.read_text())
    complete = json.loads((qualification / "support_interface.json").read_text())
    gate = json.loads((qualification / "phase_zero_metrics.json").read_text())
    cohorts = json.loads((qualification / "cohorts.json").read_text())
    if (checksum(qualification / "cohorts.json") != gate["cohort_provenance_sha256"]
            or {(str(Path(row["path"]).resolve()), row["sha256"]) for row in report["sources"]}
            != {(str((Path(row["path"]) / "states.jsonl").resolve()), row["states_sha256"]) for row in cohorts["sources"]}):
        raise ValueError("Eligible frontier and qualification have different source provenance")
    if report["scheduled_layouts"] != complete["layouts"] or report["retained_layouts"] != len(report["layouts"]):
        raise ValueError("Coverage sources do not describe the same complete sample")
    for source in report["sources"]:
        if checksum(Path(source["path"])) != source["sha256"]:
            raise ValueError("Raw development source changed")
    result = eligible_balance(report["layouts"])
    for family, row in result["by_family"].items():
        row["scheduled"] = complete["native_shot_balance"]["by_family"][family]["starts"]
        row["retention_fraction"] = row["eligible"] / row["scheduled"] if row["scheduled"] else None
    result.update({"scheduled_layouts": report["scheduled_layouts"],
                   "registered_all_start_gate0_pass": gate["simulator_checks_pass"],
                   "frontier_sha256": checksum(frontier), "qualification_gate_sha256": checksum(qualification / "phase_zero_metrics.json"),
                   "support_interface_sha256": checksum(qualification / "support_interface.json"),
                   "balanced_learning_coverage_demonstrated": result["all_families_have_eligible_native_shots"] and result["eligible_shot_start_share_lte_35_percent"],
                   "action": "Qualify eligible-state coverage before large K5 collection; preserve the registered gate and report this additional scope limitation."})
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sources", type=Path, nargs="+")
    mode.add_argument("--coverage-frontier", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.coverage_frontier and args.qualification is None:
        parser.error("--coverage-frontier requires --qualification")
    print(json.dumps(audit_eligible_coverage(args.coverage_frontier, args.qualification, args.output)
                     if args.coverage_frontier else audit(args.sources, args.output), indent=2))
