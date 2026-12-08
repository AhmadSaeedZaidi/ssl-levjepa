"""Issue #21 attack-reward comparison and on-policy campaign."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .conservative_campaign import collect_dagger
from .experiment import checksum, write_json
from .export_play import examples_from, export
from .play_data import CONSERVATIVE_REWARD_WEIGHTS, DENSE_TACTICAL_REWARD_WEIGHTS, source_episodes
from .play_evaluation import DIVISIONS, capture_stage, summarize_live
from .play_learning import PLAYS, PlayValue
from .tactical_live_eval import deployment_from_stage19c, stage_exports
from .tactical_play_sweep import SWEEP_KWARGS
from .train_entity import SEEDS
from .train_play import load, run


PILOT_GROUPS = ("attack_balanced", "stage19c")
PILOT_LEARNED = tuple(f"{group}_{seed}" for group in PILOT_GROUPS for seed in SEEDS)
PILOT_ARMS = ("native", "native_repeat", *PILOT_LEARNED)
PILOT_BLOCKS = 4
PILOT_SEGMENTS = 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decision_mix(root, by_arena):
    """Separate freshly selected plays from the follow-on ticks of a sticky hold."""
    manifest = root / "schedule.json"
    counts = defaultdict(lambda: {phase: np.zeros(len(PLAYS), dtype=int) for phase in
                                 ("fresh", "held", "fallback", "leading", "tied", "trailing")})
    timed = defaultdict(list)
    live_arms = {f"pretrained_{seed}" for seed in SEEDS}
    for session in read(manifest)["schedule"]:
        division, arm = (session[key] for key in ("division", "policy"))
        if arm not in live_arms:
            continue
        tally = counts[division, arm]
        for episode in source_episodes(root / session["name"]):
            home = 0 if episode["team"] == "BLUE" else 1
            scores = {tick["timestamp_ns"]: tick["score_blue_yellow"] for tick in episode["outcome_ticks_100hz"]}
            for tick in episode["decisions"]:
                if not tick["legal_alternatives"]:
                    continue
                play = tick["play"]
                phase = "fallback" if tick.get("fallback") else "held" if tick["hold_before"] else "fresh"
                tally[phase][play] += 1
                if "latency_ms" in tick:
                    timed[division, arm].append(tick)
                if phase == "fresh":
                    score = scores[tick["timestamp_ns"]]
                    regime = "leading" if score[home] > score[1 - home] else "trailing" if score[home] < score[1 - home] else "tied"
                    tally[regime][play] += 1
    result = {}
    timing = {}
    for division, _ in DIVISIONS:
        result[division] = {}
        timing[division] = {}
        for arm in sorted(live_arms):
            tally = counts[division, arm]
            eligible = tally["fresh"] + tally["held"] + tally["fallback"]
            if eligible.tolist() != list(by_arena[division][arm]["play_counts"].values()):
                raise ValueError(f"Raw live decisions differ from summarized eligibility for {division} {arm}")
            result[division][arm] = {phase: dict(zip(PLAYS, values.tolist(), strict=True)) for phase, values in tally.items()}
            calls = timed[division, arm]
            prepared = [tick for tick in calls if "prepare_ms" in tick]
            if len(calls) != sum(tally["fresh"] + tally["fallback"]) or not prepared:
                raise ValueError(f"Archived inference timing is incomplete for {division} {arm}")
            timing[division][arm] = {"calls": len(calls), "prepared_calls": len(prepared),
                                     "fallback_reasons": dict(Counter(tick["fallback"] for tick in calls if tick["fallback"])),
                                     "decision_ms_p50_p95_p99": np.quantile([tick["latency_ms"] for tick in calls], [.5, .95, .99]).tolist(),
                                     "prepare_ms_p50_p95_p99": np.quantile([tick["prepare_ms"] for tick in prepared], [.5, .95, .99]).tolist()}
    return {"schedule_sha256": checksum(manifest), "selection_counts": result, "timing_by_arena": timing}


def audit(data, live, output, traces=None):
    manifest_path = data / "manifest.json"
    manifest = read(manifest_path)
    if manifest["reward_term_fields"] != list(CONSERVATIVE_REWARD_WEIGHTS):
        raise ValueError("The archived reward columns differ from the selector contract")
    train_terms = []
    for row in manifest["shards"]:
        if row["split"] != "train":
            continue
        file = data / row["file"]
        if checksum(file) != row["sha256"]:
            raise ValueError(f"Archived training shard changed: {file.name}")
        with np.load(file, allow_pickle=False) as arrays:
            train_terms.append(arrays["reward_terms"].reshape(-1, len(CONSERVATIVE_REWARD_WEIGHTS)))
    terms = np.concatenate(train_terms)
    contribution = {}
    for i, (name, weight) in enumerate(DENSE_TACTICAL_REWARD_WEIGHTS.items()):
        values = terms[:, i]
        nonzero = values != 0
        contribution[name] = {"weight": weight, "nonzero_ticks": int(nonzero.sum()),
                              "absolute_mean_per_tick": float(np.abs(values * weight).mean()),
                              "nonzero_abs_median": float(np.median(np.abs(values[nonzero]))) if nonzero.any() else None}
    by_arena = {}
    evidence = read(live)
    for division, _ in DIVISIONS:
        by_arena[division] = {}
        for arm in ("native", "native_repeat", *(f"pretrained_{seed}" for seed in SEEDS)):
            episodes = [item for session in evidence["sessions"] if session["division"] == division
                        and session["policy"] == arm for item in session["metrics"]["per_episode"]]
            counts = np.asarray([item["plays_on_eligible_ticks"] for item in episodes]).sum(axis=0)
            by_arena[division][arm] = {
                "segments": len(episodes), "eligible_ticks": int(counts.sum()),
                "play_counts": dict(zip(PLAYS, counts.tolist(), strict=True)),
                **{name: float(np.mean([item[name] for item in episodes])) for name in
                   ("shots", "same_possession_xg", "turnovers", "possession_share", "goals")},
            }
    for arm, expected in evidence["plays_on_eligible_ticks_by_arm"].items():
        if arm in by_arena[DIVISIONS[0][0]]:
            counts = [list(arena[arm]["play_counts"].values()) for arena in by_arena.values()]
            if np.asarray(counts).sum(axis=0).tolist() != expected:
                raise ValueError(f"The summed per-arena play counts changed for {arm}")
    report = {"training_manifest_sha256": checksum(manifest_path), "live_sha256": checksum(live),
              "train_ticks": len(terms), "reward_contribution": contribution, "live_by_arena": by_arena}
    if traces is not None:
        report["live_decision_mix"] = decision_mix(traces, by_arena)
    write_json(output, report)


def fit_reward(data, stage1, reference, output):
    """Change only the shot-quality weight relative to each Stage 19C seed's selected fit."""
    baseline = read(reference / "summary.json")["members"]
    gate = read(stage1 / "gate_19b.json")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load(data, device, attack_balanced=True)
    completed = {}
    for seed in SEEDS:
        name = f"ac_tactical_{seed}"
        alpha = baseline[name]["selected_alpha_cql"]
        previous = reference / "candidates" / f"{name}_cql_{alpha}"
        training = read(previous / "training.json")
        stage1_file = stage1 / f"seed_{seed}" / f"epoch_{gate['epochs']:03}.pt"
        expected = {**SWEEP_KWARGS, "seed": seed, "arm": "pretrained", "alpha_cql": alpha,
                    "manifest_sha256": checksum(data / "manifest.json"), "stage1_sha256": checksum(stage1_file)}
        if any(training.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Stage 19C training differs from the matched reward experiment for seed {seed}")
        if training["checkpoint_sha256"] != checksum(previous / "best.pt"):
            raise ValueError(f"Stage 19C checkpoint changed for seed {seed}")
        directory = output / name
        trained = run(data, directory, "pretrained", seed, stage1_file, splits=splits, resume=True,
                      attack_balanced=True, alpha_cql=alpha, **SWEEP_KWARGS)
        completed[str(seed)] = {"training": trained, "control_checkpoint_sha256": training["checkpoint_sha256"],
                               "deployment_margin": baseline[name]["selected_margin"]}
        write_json(output / "results.json", completed)


def pilot_schedule():
    """Use fresh paired starts for reward selection, separate from the final evaluation."""
    rng = np.random.default_rng(21_021)
    for arena, (division, size) in enumerate(DIVISIONS):
        for block in range(PILOT_BLOCKS):
            for slot, arm in enumerate(rng.permutation(PILOT_ARMS).tolist()):
                yield {"name": f"pilot_{division}_{block:02}_{arm}", "policy": arm, "block": block,
                       "division": division, "roster": [size, size], "play": 0, "seconds": 20,
                       "first": 1_010_000 + 1_000 * arena + 40 * block + PILOT_SEGMENTS * slot,
                       "layout_first": 1_020_000 + 1_000 * arena + PILOT_SEGMENTS * block,
                       "episodes": PILOT_SEGMENTS}


def pilot(reward_fit, reference, sources, output, classes, java, controller, workers, port):
    torch.set_num_threads(1)
    fitted = read(reward_fit / "results.json")
    if set(fitted) != {str(seed) for seed in SEEDS}:
        raise ValueError("The reward pilot requires all three completed fits")
    original = deployment_from_stage19c(reference)
    deployed = {}
    examples = examples_from(sources)
    for seed in SEEDS:
        deployed[f"stage19c_{seed}"] = original[f"pretrained_{seed}"]
        name = f"attack_balanced_{seed}"
        target = output / "candidate_exports" / name
        checkpoint = reward_fit / f"ac_tactical_{seed}" / "best.pt"
        checkpoint_sha = checksum(checkpoint)
        if fitted[str(seed)]["training"]["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError(f"The fitted checkpoint changed for seed {seed}")
        if target.exists():
            verified = read(target / "qualification.json")
        else:
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            target.parent.mkdir(parents=True, exist_ok=True)
            verified = {**export(PlayValue.from_checkpoint(saved), examples, target), "checkpoint_sha256": checkpoint_sha}
            write_json(target / "qualification.json", verified)
        graph = target / "play_selector.onnx"
        if (not verified["parity_pass"] or verified["checkpoint_sha256"] != checkpoint_sha
                or checksum(graph) != verified["model_sha256"]):
            raise ValueError(f"The pilot export failed parity or provenance for seed {seed}")
        deployed[name] = {"margin": fitted[str(seed)]["deployment_margin"], "graph": graph,
                          "onnx_sha256": verified["model_sha256"]}
    staged = stage_exports(deployed, output / "staged_exports")
    margins = {name: info["margin"] for name, info in deployed.items()}
    rows = capture_stage(output / "rollouts", list(pilot_schedule()), classes, java, controller,
                         workers, port, staged, policy_margins=margins,
                         reward_weights=CONSERVATIVE_REWARD_WEIGHTS, learned_arms=PILOT_LEARNED)
    evidence = summarize_live(rows, live_arms=PILOT_ARMS, seed_arms=PILOT_GROUPS)
    if evidence["paired_exact_initial_kinematics"] != 2 * PILOT_BLOCKS * PILOT_SEGMENTS:
        raise ValueError("The reward comparison requires all registered physical starts to match")
    write_json(output / "results.json", evidence)


def pilot_advances(evidence):
    """Use point estimates for this small screening cohort before the powered live test."""
    field = evidence["pretrained_minus_matched_control"]["stage19c"]
    return (field["shots"]["delta"] > 0 and field["same_possession_xg"]["delta"] >= 0
            and field["turnovers"]["delta"] <= .10
            and field["goals"]["delta"] - field["opponent_goals"]["delta"] >= -.05)


def dagger(pilot_dir, output, classes, java, controller, workers, port):
    evidence_path = pilot_dir / "results.json"
    evidence = read(evidence_path)
    schedule = read(pilot_dir / "rollouts/schedule.json")
    if (schedule["schedule"] != list(pilot_schedule())
            or evidence["episodes"] != len(PILOT_ARMS) * 2 * PILOT_BLOCKS * PILOT_SEGMENTS
            or evidence["paired_exact_initial_kinematics"] != 2 * PILOT_BLOCKS * PILOT_SEGMENTS
            or not pilot_advances(evidence)):
        raise ValueError("The reweighted policy has not qualified on the registered reward-screening cohort")
    deployed = {}
    for seed in SEEDS:
        arm = f"attack_balanced_{seed}"
        graph = pilot_dir / "staged_exports" / arm / "play_selector.onnx"
        if checksum(graph) != schedule["model_sha256"][arm]:
            raise ValueError(f"DAgger behavior policy does not match the reward pilot for seed {seed}")
        deployed[seed] = {"graph": graph, "margin": schedule["deployment"]["margin_by_arm"][arm]}
    collect_dagger(output, classes, java, controller, workers, port, deployed, checksum(evidence_path))


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit-reward")
    for name in ("data", "stage1", "reference", "output"):
        fit.add_argument(f"--{name}", type=Path, required=True)
    diagnostic = commands.add_parser("audit")
    for name in ("data", "live", "output"):
        diagnostic.add_argument(f"--{name}", type=Path, required=True)
    diagnostic.add_argument("--traces", type=Path)
    experiment = commands.add_parser("pilot")
    collection = commands.add_parser("dagger")
    for command in (experiment, collection):
        for name in ("output", "classes", "java", "controller"):
            command.add_argument(f"--{name}", type=Path, required=True)
        command.add_argument("--workers", type=int, default=3)
    for name in ("reward-fit", "reference"):
        experiment.add_argument(f"--{name}", type=Path, required=True)
    experiment.add_argument("--sources", nargs="+", type=Path, required=True)
    experiment.add_argument("--port", type=int, default=31300)
    collection.add_argument("--pilot-dir", type=Path, required=True)
    collection.add_argument("--port", type=int, default=32600)
    args = vars(parser.parse_args())
    command = args.pop("command")
    {"audit": audit, "fit-reward": fit_reward, "pilot": pilot, "dagger": dagger}[command](**args)


if __name__ == "__main__":
    main()
