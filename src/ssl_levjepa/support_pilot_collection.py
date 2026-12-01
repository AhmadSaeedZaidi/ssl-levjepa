"""Collect the fixed issue #9 counterfactual pilot using private Sumatra workers."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from .experiment import checksum, write_json
from .support_campaign import SPLITS, native_shot_balance
from .support_corpus import pack, verify


SHARD_SIZE = 40
SPLIT_COUNTS = {"train": 1280, "val": 320, "locked_test": 80}


def schedule():
    for split, count in SPLIT_COUNTS.items():
        first, last = SPLITS[split]
        if count % SHARD_SIZE or first + count - 1 > last:
            raise ValueError(f"Invalid pilot range for {split}")
        for offset in range(0, count, SHARD_SIZE):
            yield f"{split}_{offset // SHARD_SIZE:03}", list(range(first + offset, first + offset + SHARD_SIZE))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_shard(directory, layouts):
    protocol = read(directory / "protocol.json")
    audit = read(directory / "support_interface.json")
    if (read(directory / "runtime.json")["status"] != "completed"
            or protocol["layout_ids"] != layouts or protocol.get("min_legal") != 2
            or protocol["replicates"] != 5 or protocol["start_generator"] != "balanced_starts_v5"
            or protocol["action_order_seed"] != 11 or not protocol["lockstep_warmup"]
            or audit["completed_layouts"] != len(layouts) or audit["trials"] != len(layouts) * 5
            or audit["source_sha256"] != checksum(directory / "states.jsonl")):
        raise ValueError(f"Incomplete or incompatible capture at {directory}")
    return audit


def native_rows(sources, permitted=None):
    for source in sources:
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["replicate"] == 0 and (permitted is None or row["layout_id"] in permitted):
                    yield row


def capture_command(directory, ids, java, lombok, controller, port):
    return [sys.executable, "-m", "ssl_levjepa.support_campaign", "probe", "--java", str(java),
            "--fixed-possession", "--support", "--lombok", str(lombok), "--synchronous-skills",
            "--hold-before-trigger", "--seed-native-math", "--normalize-held-feedback",
            "--paused-release", "--starts-version", "5", "--lockstep-warmup", "--min-legal", "2",
            "--private-controller", str(controller), "--output", str(directory),
            "--private-port-base", str(port), "--layouts", str(len(ids)), "--layout-ids", *map(str, ids)]


def collect(root, campaign, java, lombok, controller, workers, port):
    assignments = list(schedule())
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "schedule.json"
    plan = {"shards": dict(assignments), "min_legal": 2, "action_order_seed": 11,
            "campaign_sha256": checksum(campaign), "controller_sha256": checksum(controller)}
    if plan_path.exists():
        if read(plan_path) != plan:
            raise ValueError("Existing pilot schedule differs")
    else:
        write_json(plan_path, plan)
    # A real, manually launched first shard qualifies this exact capture path.
    initial_name, initial_ids = assignments[0]
    first = validate_shard(root / initial_name, initial_ids)
    if not first["gate_support_cohort_pass"]:
        raise ValueError("The first paired capture did not qualify; inspect its audit before scaling")
    first_build = read(root / initial_name / "build.json")["compiler_sources"]
    first_config = read(root / initial_name / "protocol.json")
    first_controller = read(root / initial_name / "private_controller.json")
    if first_controller["binary_sha256"] != plan["controller_sha256"]:
        raise ValueError("The initial shard used a different game controller binary")
    simulator_fields = ("sumatra_pin", "start_generator", "min_legal", "action_order_seed",
                        "synchronous_skills", "lockstep_warmup", "seed_native_math", "paused_release",
                        "normalize_held_command_feedback", "fresh_process_per_layout",
                        "release_physics_ticks_before_t0", "pretrigger_actuator_policy")

    def worker(index):
        for name, ids in assignments[1 + index::workers]:
            directory = root / name
            if not directory.exists():
                args = capture_command(directory, ids, java, lombok, controller, port + index * 10)
                args.extend(("--action-order-seed", "11"))
                with (root / f"{name}.log").open("xb") as log:
                    subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
            validate_shard(directory, ids)
            config = read(directory / "protocol.json")
            private = read(directory / "private_controller.json")
            if (read(directory / "build.json")["compiler_sources"] != first_build
                    or any(private[key] != first_controller[key] for key in ("binary_sha256", "engine_sha256"))
                    or any(config[key] != first_config[key] for key in simulator_fields)):
                raise ValueError(f"Simulator protocol changed at {directory}")
            print(f"Verified {name}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(worker, range(workers)):
            pass
    sources = [root / name / "states.jsonl" for name, _ in assignments]
    corpus = root / "packed"
    pack(sources, campaign, corpus, min_legal=2)
    verified = verify(corpus)
    allowed = set()
    with (corpus / "layout_audit.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["included"] and row["split"] in {"train", "val"}:
                allowed.add(row["layout_id"])
    development_sources = [path for path in sources if not path.parent.name.startswith("locked_test_")]
    scheduled = native_shot_balance(native_rows(development_sources))
    retained = native_shot_balance(native_rows(development_sources, allowed))
    balanced = all(audit["gate_shot_share_pass"] and audit["max_family_share_if_unclassified_are_shots"] <= .35
                   for audit in (scheduled, retained))
    result = {"pairing_qualified": verified["pairing_qualified"], "balanced_native_shot_share": balanced,
              "pilot_corpus_pass": verified["pairing_qualified"] and balanced,
              "verification": verified, "native_shots_all_train_val_starts": scheduled,
              "native_shots_retained_train_val_starts": retained, "schedule_sha256": checksum(plan_path),
              "corpus_manifest_sha256": checksum(corpus / "manifest.json")}
    write_json(root / "qualification.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("output", "campaign", "java", "lombok", "controller"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--port", type=int, default=13310)
    args = parser.parse_args()
    result = collect(args.output, args.campaign, args.java, args.lombok, args.controller, args.workers, args.port)
    raise SystemExit(0 if result["pilot_corpus_pass"] else 1)
