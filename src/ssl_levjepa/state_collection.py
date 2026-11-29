"""Resumable native Sumatra collection for structured-state pretraining and action evaluation."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import shutil
from time import time

from .coordination_sim import episodes_from_trace
from .experiment import checksum, write_json
from .pass_history_study import team_outcomes
from .passing_experiment import MS, SUCCESS, passing_outcome, simulate_schedule
from .tactical_study import FEATURES, TICKS, candidate_rows, snapshot_hash


FAMILIES = ("pressed_center", "wide_progression", "defensive_exit", "moving_support", "attacking_third")
SPLIT_CYCLE = ("train", "validation", "test", "train", "train", "train", "train", "train", "train", "train")
VERSION = "ssl-state-v1"


def shard_schedule(session, first_layout, layouts, seed):
    rng = random.Random(seed + session)
    split = SPLIT_CYCLE[session % len(SPLIT_CYCLE)]
    families = (*FAMILIES, "crowded_flank") if split == "test" else FAMILIES
    plan = []
    for i in range(layouts):
        block = first_layout + session * layouts + i
        family = families[(i + session) % len(families)]
        defenders = 4 if (i // len(families) + session) % 2 else 6
        for repeat in range(2):
            plan.append({"block": block, "episode_id": f"{VERSION}:{block}:{repeat}", "repeat": repeat,
                         "session": session, "split": split, "scenario_family": family, "defenders": defenders,
                         "encoder_seed": 42, "arm": "UNIFORM", "tactical_telemetry": True,
                         "assignment_seed": rng.getrandbits(63)})
    rng.shuffle(plan)
    return plan


def emit(stream, value):
    stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def sampled_window(rows, entry):
    roster = sorted((bot["team"], bot["id"]) for bot in rows[0]["robots"])
    frames = []
    for frame in rows[::5]:
        by_id = {(bot["team"], bot["id"]): bot for bot in frame["robots"]}
        assert sorted(by_id) == roster
        frames.append([frame["timestamp_ns"], frame["ball"]["position_m"] + frame["ball"]["velocity_mps"],
                       [by_id[key]["pose_m_rad"] + by_id[key]["velocity_mps_radps"]
                        + [int(by_id[key]["ball_contact"])] for key in roster]])
    return {"episode_id": entry["episode_id"], "layout_id": entry["block"], "session": entry["session"],
            "split": entry["split"], "scenario_family": entry["scenario_family"],
            "field_size_m": rows[0]["field_size_m"], "roster": roster, "frames": frames}


def export_shard(folder, plan):
    archive = folder / "rollouts.jsonl.gz"
    run = json.loads((folder / "run_summary.json").read_text())
    assert checksum(archive) == run["sha256"]
    names = ("episodes.jsonl.gz", "candidates.jsonl.gz", "state_20hz.jsonl.gz")
    files = [folder / name for name in names]
    temporaries = [path.with_suffix(".partial") for path in files]
    counts = Counter()
    families = Counter()
    issue_counts = Counter()
    initial_hashes = {}
    with gzip.open(temporaries[0], "wt", encoding="utf-8", compresslevel=3) as episodes, \
         gzip.open(temporaries[1], "wt", encoding="utf-8", compresslevel=3) as candidates, \
         gzip.open(temporaries[2], "wt", encoding="utf-8", compresslevel=3) as states:
        for (rows, trace), entry in zip(episodes_from_trace(archive), plan, strict=True):
            assert (trace["episode_id"], trace["assignment_seed"], trace.get("scenario_family", "legacy"), trace["defenders"]) == (
                entry["block"], entry["assignment_seed"], entry["scenario_family"], entry["defenders"])
            assert len(rows) == TICKS
            assert all(b["timestamp_ns"] - a["timestamp_ns"] == 10 * MS for a, b in zip(rows, rows[1:]))
            initial = snapshot_hash(trace["initial_kinematics"])
            assert initial_hashes.setdefault(entry["block"], initial) == initial
            outcome = passing_outcome(rows, trace)
            realized_team = team_outcomes(rows, trace)
            assignment = outcome.get("assignment")
            counts["episodes"] += 1
            counts["frames_20hz"] += len(rows[::5])
            counts["team_shot"] += realized_team["team_shot"]
            counts["missed_ai_ticks"] += trace["missed_ai_ticks"]
            families[entry["scenario_family"]] += 1
            if assignment:
                assert assignment["score_status"] == "uniform"
                assert assignment["propensity"] == 1 / len(assignment["candidates"])
                outcome["decision_id"] = entry["episode_id"] + ":pass"
                for option in candidate_rows(rows, outcome):
                    assert option["latest_feature_observation_ns"] < assignment["timestamp_ns"]
                    emit(candidates, {**option, "episode_id": entry["episode_id"], "split": entry["split"]})
                    counts["candidates"] += 1
                last = outcome.get("last_pass", {})
                counts["assignments"] += 1
                counts["attributed"] += (last.get("intended_receiver") == assignment["assigned_receiver"]
                                         and last.get("sender_has_pass", False))
                counts["completed"] += outcome["outcome"] in SUCCESS
                issue_counts.update(f.get("filter", f["reason"]) for f in trace["trial"] if f["event"] == "cancelled")
            emit(episodes, {**entry, "initial_hash": initial, "initial_seed": trace["seed"],
                            "team": trace["team"], "pass_outcome": outcome, "team_outcome": realized_team})
            emit(states, sampled_window(rows, entry))
    for temporary, path in zip(temporaries, files, strict=True):
        temporary.replace(path)
    assert counts["episodes"] == len(plan)
    return {"split": plan[0]["split"], "counts": dict(counts), "families": dict(families),
            "cancellations": dict(issue_counts), "wall_seconds": run["wall_sec"],
            "files": {p.name: {"bytes": p.stat().st_size, "sha256": checksum(p)}
                      for p in (archive, *files, folder / "schedule.json", folder / "build.json")}}


def collect(output, first_layout, shards, layouts, seed, lombok, hours, reserve_gib):
    import fcntl

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with lock:
        return _collect(output, first_layout, shards, layouts, seed, lombok.resolve(), hours, reserve_gib)


def _collect(output, first_layout, shards, layouts, seed, lombok, hours, reserve_gib):
    protocol = {"schema": VERSION, "first_layout": first_layout, "shards": shards, "layouts_per_shard": layouts,
                "seed": seed, "rollouts_per_layout": 2, "ticks": TICKS,
                "split_cycle": SPLIT_CYCLE, "families": FAMILIES, "test_only_family": "crowded_flank",
                "frame_order": ["timestamp_ns", "ball_xyz_vxyz", "robot_state_in_roster_order"],
                "robot_order": ["x_m", "y_m", "angle_rad", "vx_mps", "vy_mps", "angular_rate_radps", "barrier_contact"],
                "ball_order": ["x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps"],
                "candidate_features": FEATURES, "frame_source": "simulator physics; tracked state is logged at assignment",
                "labels": "One observed outcome for the uniformly assigned receiver with logged propensity. "
                          "Unplayed candidates have features only. State windows contain all valid rollouts."}
    return collect_shards(output, protocol, lambda session: shard_schedule(session, first_layout, layouts, seed),
                          lombok, hours, reserve_gib)


def collect_shards(output, protocol, plan_shard, lombok, hours, reserve_gib):
    shards = protocol["shards"]
    config = output / "protocol.json"
    if config.exists() and json.loads(config.read_text()) != json.loads(json.dumps(protocol)):
        raise ValueError("Resume with the original collection protocol or use a new output directory")
    write_json(config, protocol)
    started = time()
    stop = "target_reached"
    for session in range(shards):
        folder = output / f"shard_{session:04d}"
        if (folder / "complete.json").is_file():
            continue
        if time() - started >= hours * 3600:
            stop = "wall_budget_elapsed"
            break
        if shutil.disk_usage(output).free < reserve_gib * 1024**3:
            stop = "disk_reserve"
            break
        folder.mkdir(exist_ok=True)
        plan = plan_shard(session)
        next_attempt = len(list(folder.glob("attempt_*")))
        for attempt in range(next_attempt, next_attempt + 2):
            run = folder / f"attempt_{attempt:02d}"
            run.mkdir()
            try:
                simulate_schedule(run, plan, lombok, TICKS)
                summary = export_shard(run, plan)
                write_json(folder / "complete.json", {**summary, "attempt": run.name})
                break
            except Exception as error:
                write_json(run / "error.json", {"type": type(error).__name__, "message": str(error)})
                print(f"{folder.name}/{run.name} failed: {error!r}", flush=True)
        else:
            print(f"{folder.name} exhausted both attempts", flush=True)
        update_progress(output, shards, "running")
    status = update_progress(output, shards, stop)
    if stop == "target_reached" and status["complete_shards"] != shards:
        update_progress(output, shards, "incomplete_shards")
        raise RuntimeError("Some shards failed. Inspect attempt logs and resume the same command.")
    return status


def update_progress(output, target, status):
    manifests = sorted(output.glob("shard_*/complete.json"))
    totals = Counter()
    by_split = Counter()
    families = Counter()
    failures = len(list(output.glob("shard_*/attempt_*/error.json")))
    for path in manifests:
        manifest = json.loads(path.read_text())
        totals.update(manifest["counts"])
        by_split[manifest["split"]] += manifest["counts"]["episodes"]
        families.update(manifest["families"])
    progress = {"status": status, "target_shards": target, "complete_shards": len(manifests),
                "totals": dict(totals), "episodes_by_split": dict(by_split), "families": dict(families),
                "failed_attempts": failures}
    write_json(output / "progress.json", progress)
    print(json.dumps(progress), flush=True)
    return progress


def read_json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def verify(output):
    """Build a portable index from completed shards with end-to-end ID, split and shape checks."""
    protocol = json.loads((output / "protocol.json").read_text())
    index = []
    layout_splits = {}
    initial_splits = {}
    episode_ids = set()
    build_sha = None
    for manifest in sorted(output.glob("shard_*/complete.json")):
        info = json.loads(manifest.read_text())
        folder = manifest.parent / info["attempt"]
        split = info["split"]
        for name, recorded in info["files"].items():
            path = folder / name
            assert path.stat().st_size == recorded["bytes"] and checksum(path) == recorded["sha256"], path
        manifest_build = info["files"]["build.json"]["sha256"]
        if build_sha is None:
            build_sha = manifest_build
        assert manifest_build == build_sha, f"Simulator build changed in {folder}"
        options = Counter()
        for option in read_json_lines(folder / "candidates.jsonl.gz"):
            assert option["split"] == split
            assert len(option["features"]) == len(protocol["candidate_features"])
            assert option["latest_feature_observation_ns"] < option["decision_ns"]
            options[option["episode_id"]] += 1
        assert sum(options.values()) == info["counts"].get("candidates", 0)
        count = 0
        for episode, state in zip(read_json_lines(folder / "episodes.jsonl.gz"),
                                  read_json_lines(folder / "state_20hz.jsonl.gz"), strict=True):
            key = episode["episode_id"]
            assert key not in episode_ids and key == state["episode_id"]
            episode_ids.add(key)
            assert episode["split"] == state["split"] == split
            assert episode["block"] == state["layout_id"]
            assert layout_splits.setdefault(state["layout_id"], split) == split
            assert initial_splits.setdefault(episode["initial_hash"], split) == split
            assert state["scenario_family"] != protocol["test_only_family"] or split == "test"
            assert options.pop(key, 0) == len(episode["pass_outcome"].get("assignment", {}).get("candidates", []))
            count += 1
            frames = state["frames"]
            assert len(frames) == len(range(0, protocol["ticks"], 5))
            assert all(b[0] - a[0] == 50 * MS for a, b in zip(frames, frames[1:]))
            assert all(len(ball) == len(protocol["ball_order"])
                       and len(robots) == len(state["roster"])
                       and all(len(robot) == len(protocol["robot_order"]) for robot in robots)
                       for _, ball, robots in frames)
        assert not options and count == info["counts"]["episodes"]
        index.append({"split": split, "directory": folder.relative_to(output).as_posix(),
                      "counts": info["counts"], "files": info["files"]})
    result = {"schema": protocol["schema"], "build_sha256": build_sha, "shards": index, "episodes": len(episode_ids),
              "layout_counts_by_split": dict(Counter(layout_splits.values()))}
    write_json(output / "dataset_index.json", result)
    print(json.dumps({"verified_shards": len(index), "episodes": len(episode_ids),
                      "layout_counts_by_split": result["layout_counts_by_split"]}))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--first-layout", type=int)
    parser.add_argument("--shards", type=int, default=100)
    parser.add_argument("--layouts", type=int, default=60)
    parser.add_argument("--seed", type=int, default=202611202155)
    parser.add_argument("--hours", type=float, default=9)
    parser.add_argument("--reserve-gib", type=float, default=10)
    parser.add_argument("--lombok", type=Path)
    parser.add_argument("--verify", action="store_true", help="Validate completed shards and write dataset_index.json")
    args = parser.parse_args()
    if args.verify:
        verify(args.output.resolve())
        return
    if args.first_layout is None or args.lombok is None:
        parser.error("Collection requires --first-layout and --lombok")
    if min(args.shards, args.layouts, args.hours, args.reserve_gib) <= 0 or args.first_layout < 0:
        parser.error("Use a nonnegative first layout and positive collection budgets")
    collect(args.output, args.first_layout, args.shards, args.layouts, args.seed, args.lombok,
            args.hours, args.reserve_gib)


if __name__ == "__main__":
    main()
