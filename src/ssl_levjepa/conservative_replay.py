"""Qualify paired native and fixed-play decisions after a recorded Sumatra warm-up."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .experiment import checksum, write_json
from .export_play import INPUTS
from .native_onnx import NativeSession
from .play_data import CONSERVATIVE_REWARD_WEIGHTS, source_episodes, transitions
from .play_learning import PLAYS
from .play_rollout import capture_with_retry


ARENAS = (("DIV_B", 6, 694_000), ("DIV_A", 11, 695_000))
CHECKS = ("roles", "tracked_bots", "tracked_ball", "game_state", "native_actions")
PAIRS_PER_SESSION = 5
SESSION_SECONDS = 2
FOLLOWUP_SECONDS = 8
FOLLOWUP_SEED_OFFSET = 4_000
OUTCOME_FIELDS = ("return", "shots", "goals", "turnovers", "same_possession_xg", "possession_share")


def schedule(follow_up=False):
    offset = FOLLOWUP_SEED_OFFSET if follow_up else 0
    for division, size, base in ARENAS:
        for play in range(len(PLAYS)):
            for group in range(2):
                yield division, size, base + offset + play * 10 + group * PAIRS_PER_SESSION, play


def kinematics(frame):
    return frame["ball"], sorted(frame["robots"], key=lambda bot: (bot["team"], bot["id"]))


def compare_pairs(folder, *, division, layout, branch_play, verify_release=False):
    episodes = list(source_episodes(folder))
    if len(episodes) != PAIRS_PER_SESSION * 2:
        raise ValueError(f"Incomplete replay cohort at {folder}")
    results = []
    for index, (native, branch) in enumerate(zip(episodes[::2], episodes[1::2], strict=True)):
        seed = layout + index
        first, second = native["decisions"][0], branch["decisions"][0]
        if (native["warmup_replayed"] or not branch["warmup_replayed"]
                or native["layout_seed"] != seed or branch["layout_seed"] != seed
                or native["fixed_play"] != 0 or branch["fixed_play"] != branch_play):
            raise ValueError(f"The captured branch differs from the registered layout or play at {folder}")
        if verify_release and (len(branch["decisions"]) != FOLLOWUP_SECONDS * 2
                or any(tick["play"] != 0 for tick in branch["decisions"][4:])
                or any(tick["play"] != 0 for tick in native["decisions"])):
            raise ValueError(f"Native play did not take over on the registered schedule at {folder}")
        before = list(zip(native["frames"][:16], branch["frames"][:16], strict=True))
        results.append({
            "layout_seed": seed, "division": division, "branch_play": PLAYS[branch_play],
            "exact_reset": kinematics(native["initial_state"]) == kinematics(branch["initial_state"]),
            "exact_history": len(before) == 16 and all(kinematics(a) == kinematics(b) for a, b in before),
            "same_first_play_legality": first["legal_alternatives"] == second["legal_alternatives"],
            "first_play_legal_in_both": first["legal_alternatives"] and second["legal_alternatives"],
            "first_plays": [first["play"], second["play"]],
            **{f"same_{key}": all(native["pre_decision"][team][key] == branch["pre_decision"][team][key]
                                for team in ("blue", "yellow")) for key in CHECKS},
        })
    return results


def capture_outcomes(folder):
    fields = ("shots", "goals", "turnovers", "same_possession_xg")
    counts = {condition: dict.fromkeys(fields, 0) for condition in ("native", "branch")}
    outcomes = []
    for episode in source_episodes(folder):
        inputs, metrics = transitions(episode, reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
        condition = "branch" if episode["warmup_replayed"] else "native"
        for field in fields:
            counts[condition][field] += metrics[field]
        outcomes.append({"layout_seed": episode["layout_seed"], "condition": condition,
                         "non_native_ticks": int((inputs["action"] != 0).sum()),
                         "return": float(inputs["reward"].sum()),
                         **{field: metrics[field] for field in fields},
                         "possession_share": metrics["possession_share"]})
    return counts, outcomes


def summarize_follow_up(sessions):
    """Session-bootstrap the paired effects within each arena and assigned play."""
    session_deltas = defaultdict(list)
    comparable = exposed = 0
    for session in sessions:
        comparisons = session["comparisons"]
        outcomes = session["per_episode_outcomes"]
        deltas = []
        for row, native, branch in zip(comparisons, outcomes[::2], outcomes[1::2], strict=True):
            if (row["layout_seed"] != native["layout_seed"] or row["layout_seed"] != branch["layout_seed"]
                    or native["condition"] != "native" or branch["condition"] != "branch"):
                raise ValueError("Outcomes must be paired with the registered decision state")
            comparable += (row["exact_reset"] and row["exact_history"] and row["first_play_legal_in_both"]
                           and all(row[f"same_{key}"] for key in CHECKS))
            exposed += branch["non_native_ticks"] > 0
            deltas.append([branch[key] - native[key] for key in OUTCOME_FIELDS])
        key = (comparisons[0]["division"], comparisons[0]["branch_play"])
        session_deltas[key].append(np.mean(deltas, axis=0))

    random = np.random.default_rng(171208)
    observed, draws = defaultdict(list), defaultdict(list)
    for (_, play), means in sorted(session_deltas.items()):
        values = np.asarray(means)
        observed[play].append(values.mean(axis=0))
        draws[play].append(values[random.integers(len(values), size=(4_000, len(values)))].mean(axis=1))
    names = [*PLAYS, "all_alternative_plays"]
    observed[names[-1]] = [value for play in PLAYS[1:] for value in observed[play]]
    draws[names[-1]] = [row for play in PLAYS[1:] for row in draws[play]]
    effects = {}
    for play in names:
        point = np.mean(observed[play], axis=0)
        interval = np.quantile(np.mean(draws[play], axis=0), [.025, .975], axis=0).T
        effects[play] = {key: {"delta": float(value), "ci95": ci.tolist()}
                         for key, value, ci in zip(OUTCOME_FIELDS, point, interval, strict=True)}
    return {"comparable_pairs": comparable, "non_native_exposures": exposed, "effects": effects}


def audit_q_order(output, sweep):
    """Evaluate locked Q differences on comparable, fresh native-versus-play outcomes."""
    result_path = output / "results.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    evidence, samples = [], []
    for session in result["sessions"]:
        folder = output / session["capture"]
        if checksum(folder / "episodes.jsonl") != session["trace_sha256"]:
            raise ValueError(f"Decision traces changed after follow-up collection at {folder}")
        traces = list(source_episodes(folder))
        outcomes = session["per_episode_outcomes"]
        for row, trace, native, branch in zip(session["comparisons"], traces[::2], outcomes[::2], outcomes[1::2], strict=True):
            play = PLAYS.index(row["branch_play"])
            if (not play or not row["first_play_legal_in_both"] or not row["exact_history"]
                    or not all(row[f"same_{key}"] for key in CHECKS)):
                continue
            data, _ = transitions(trace, reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
            samples.append(dict(zip(INPUTS, (data[key][:1] for key in ("history", "valid", "legal")), strict=True)))
            evidence.append({"layout_seed": row["layout_seed"], "division": row["division"], "play": play,
                             "return_delta": branch["return"] - native["return"]})
    informative = np.asarray([abs(row["return_delta"]) > .01 for row in evidence], dtype=bool)
    observed = np.sign([row["return_delta"] for row in evidence])[informative]
    registry = json.loads((sweep / "results.json").read_text(encoding="utf-8"))
    models = {}
    for arm, member in registry["members"].items():
        path = sweep / "exports" / arm / "play_selector.onnx"
        digest = checksum(path)
        if registry["phase"] != "final" or digest != member["export"]["model_sha256"]:
            raise ValueError(f"Unregistered Q scorer for {arm}")
        with NativeSession(path, intra_threads=1) as model:
            differences = []
            for row, sample in zip(evidence, samples, strict=True):
                q = model.run(sample, ["q_values"])[0][0]
                differences.append(float(q[row["play"]] - q[0]))
        sign = np.sign(differences)[informative]
        agreement = np.where(sign == 0, .5, sign == observed)
        models[arm] = {"onnx_sha256": digest, "q_differences": differences,
                       "direction_agreement": float(agreement.mean()) if len(agreement) else None}
    return {"results_sha256": checksum(result_path), "minimum_absolute_return_delta": .01,
            "informative_pairs": int(informative.sum()), "outcomes": evidence, "models": models}


def qualify(output, classes, java, controller, port, workers, follow_up=False):
    output.mkdir(parents=True, exist_ok=True)
    build_hash = checksum(classes.parent / "build.json")
    controller_hash = checksum(controller)
    seconds = FOLLOWUP_SECONDS if follow_up else SESSION_SECONDS
    first_episode = 697_000 + (FOLLOWUP_SEED_OFFSET if follow_up else 0)

    def run(job):
        index, (division, size, layout, play) = job
        folder = output / f"{division}_{layout}_{PLAYS[play]}"
        capture_with_retry(folder, classes, java, controller, port=port + index * 10,
                           division=division, roster=[size, size], first=first_episode + index * 10,
                           layout_first=layout, episodes=PAIRS_PER_SESSION * 2, seconds=seconds,
                           play=play, cpu_threads=1, replay_warmup=True)
        protocol_path = folder / "protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        expected = {"division": division, "first_episode": first_episode + index * 10,
                    "first_layout_seed": layout, "duration_s": seconds, "roster": [size, size],
                    "play": play, "episodes": PAIRS_PER_SESSION * 2, "jvm_active_processor_count": 1,
                    "replay_warmup": True, "build_sha256": build_hash, "controller_sha256": controller_hash}
        if any(protocol[key] != value for key, value in expected.items()):
            raise ValueError(f"Replay capture provenance differs from the registered protocol at {folder}")
        comparisons = compare_pairs(folder, division=division, layout=layout, branch_play=play, verify_release=follow_up)
        counts, outcomes = capture_outcomes(folder)
        print(f"Verified {folder.name}", flush=True)
        return {"capture": folder.name, "protocol_sha256": checksum(protocol_path),
                "trace_sha256": checksum(folder / "episodes.jsonl"), "comparisons": comparisons,
                "outcomes": counts, "per_episode_outcomes": outcomes}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, enumerate(schedule(follow_up))))
    write_json(output / "results.json", {
        "build_sha256": build_hash,
        "controller_sha256": controller_hash,
        "duration_s": seconds,
        "sessions": results,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("output", "classes", "java", "controller"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--port", type=int, default=24_000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--follow-up", action="store_true",
                        help="Use independent starts and observe six additional seconds under native control")
    parser.add_argument("--sweep", type=Path, help="Audit a locked Q sweep against paired follow-up outcomes")
    args = vars(parser.parse_args())
    sweep = args.pop("sweep")
    if sweep and not args["follow_up"]:
        parser.error("A Q ordering audit requires --follow-up")
    qualify(**args)
    if sweep:
        write_json(args["output"] / "q_order_audit.json", audit_q_order(args["output"], sweep))


if __name__ == "__main__":
    main()
