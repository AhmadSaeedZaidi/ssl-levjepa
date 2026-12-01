"""Select a fixed geometric control on validation outcomes, never locked/live data.

The rule is constant across all future states. Selection uses the same ordered
endpoints as validation gating: same-possession shots, then geometric shot proxy,
then fewer registered turnovers. Native is separately reported; a forced decoy
can be worse than native and is not relabeled as a successful policy.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .support_campaign import ACTIONS, FAMILIES, SPLITS
from .support_corpus import verify
from .support_outcomes import OUTCOME_FIELDS


def select_validation(outcomes, layouts, families):
    values = np.asarray(outcomes, dtype=np.float64)
    layouts, families = np.asarray(layouts), np.asarray(families)
    n = len(layouts)
    lower, upper = SPLITS["val"]
    if (not n or values.shape != (n, len(ACTIONS), len(OUTCOME_FIELDS)) or families.shape != (n,)
            or layouts.ndim != 1 or layouts.dtype.kind not in "iu" or families.dtype.kind not in "iu"
            or len(np.unique(layouts)) != n or np.any((layouts < lower) | (layouts > upper))
            or np.any((families < 0) | (families >= len(FAMILIES))) or not np.isfinite(values).all()
            or not np.isin(values[..., :6], [0., 1.]).all()):
        raise ValueError("Complete, unique validation-only K5 outcomes required")
    means = values.mean(axis=0)
    shot, quality, risk = (OUTCOME_FIELDS.index(name) for name in ("same_pos_shot", "xg_proxy", "turnover"))

    def key(action):
        return (means[action, shot], means[action, quality], -means[action, risk], -action)

    selected = max(range(1, len(ACTIONS)), key=key)
    safe = max((action for action in range(len(ACTIONS)) if means[action, risk] <= means[0, risk]), key=key)
    return {"selected_fixed_action": selected, "selected_fixed_name": ACTIONS[selected],
            "safe_native_inclusive_action": safe, "safe_native_inclusive_name": ACTIONS[safe],
            "validation_layouts": n, "validation_layout_ids": layouts.tolist(),
            "selection_rule": "Maximum mean same_pos_shot, then mean xg_proxy, then minimum mean registered turnover; lower action ID wins exact ties",
            "forced_decoy_scope": "Choose among actions 1..4, even if all are inferior to native. Native control remains mandatory.",
            "safe_rule_scope": "Separate descriptive control: includes native and rejects greater observed validation turnover. No held-out safety guarantee.",
            "means_by_action": {name: dict(zip(OUTCOME_FIELDS, means[action].tolist(), strict=True))
                                for action, name in enumerate(ACTIONS)},
            "family_counts": {name: int(np.count_nonzero(families == index)) for index, name in enumerate(FAMILIES)},
            "family_outcome_means": {name: values[families == index].mean(axis=0).tolist()
                                     for index, name in enumerate(FAMILIES) if np.any(families == index)},
            "limitations": ["One stochastic execution per candidate does not estimate its expected value precisely.",
                "Validation selection is optimistic; report independent live performance against both native repeats.",
                "This is a fixed geometric rule inspired by support-run tactics, not an implementation of an entire CMDragons policy."]}


def select_corpus(root, output):
    if output.exists():
        raise FileExistsError(output)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["development_only"] or manifest["ranges"] != {key: list(value) for key, value in SPLITS.items()}:
        raise ValueError("Production corpus with the fixed campaign splits required")
    verification = verify(root, split_allowlist={"val"})
    if not verification["pairing_qualified"]:
        raise ValueError("Validation candidate pairing is not qualified")
    values, layouts, families, sources = [], [], [], []
    for shard in manifest["shards"]:
        if shard["split"] != "val":
            continue
        path = root / shard["file"]
        sources.append({"file": str(path.resolve()), "sha256": checksum(path)})
        with np.load(path, allow_pickle=False) as archive:
            outcomes = archive["outcomes"]
            if "legal" in archive:
                outcomes = np.where(archive["legal"][..., None], outcomes, outcomes[:, :1])
            values.append(outcomes)
            layouts.append(archive["layout_id"])
            families.append(archive["family_id"])
    if not values:
        raise ValueError("No validation candidate outcomes")
    result = select_validation(np.concatenate(values), np.concatenate(layouts), np.concatenate(families))
    result.update({"schema": "support-fixed-control-v1", "selection_split": "val",
                   "illegal_fixed_candidate_fallback": "native",
                   "corpus_manifest": str(manifest_path.resolve()), "corpus_manifest_sha256": checksum(manifest_path),
                   "validation_shards": sources, "verified_splits": ["val"],
                   "layout_audit_sha256": manifest["layout_audit_sha256"],
                   "source_sha256": checksum(Path(__file__))})
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    select_corpus(args.corpus, args.output)
