"""Audit possession-loss timing without changing registered training labels."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from .experiment import checksum, write_json
from .pass_history_study import team_outcomes
from .support_campaign import ACTIONS
from .support_outcomes import label_rollout, possession_timing


def audit(sources):
    counts, records = defaultdict(Counter), []
    for source in sources:
        seen = set()
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["layout_id"], row["replicate"])
                if key in seen:
                    raise ValueError("Repeated layout/action within a source")
                seen.add(key)
                labels = label_rollout(row)
                team = row["decision_context"]["team"]
                native = team_outcomes(row["outcome_ticks_100hz"],
                                       {"observer": row["offense_observations"], "team": team})
                timing = possession_timing(native, team)
                parts = ("loss_before_shot_or_without_shot", "recovery_after_shot", "simultaneous_shot_and_recovery")
                if sum(timing[name] for name in parts) != int(labels["turnover"]):
                    raise ValueError("Timing categories do not partition registered turnover")
                action = ACTIONS[row["replicate"]]
                counts[action].update({"scheduled": 1, "turnover": int(labels["turnover"]),
                                       "same_pos_shot": int(labels["same_pos_shot"]),
                                       **{name: int(timing[name]) for name in parts}})
                records.append({"source": str(source), "layout": key[0], "action": action,
                                "registered_turnover": labels["turnover"], **timing})
    if not records:
        raise ValueError("No completed rollouts")
    return {"schema": "support-possession-timing-v1", "sources": [
                {"path": str(path.resolve()), "sha256": checksum(path)} for path in sources],
            "by_action": dict(counts), "records": records,
            "scope": "Post-outcome development diagnostic. No training targets, risk thresholds or selection rules changed.",
            "limitations": "Opponent recovery after a shot is not necessarily harmless. Timing alone does not establish shot quality or tactical value."}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.sources)
    write_json(args.output, result)
    print(json.dumps(result["by_action"], indent=2))
