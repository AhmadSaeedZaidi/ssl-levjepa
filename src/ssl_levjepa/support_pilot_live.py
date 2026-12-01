"""Execute and audit the issue #9 held-out live policy matrix."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import random
import subprocess

import numpy as np

from .experiment import checksum, write_json
from .support_eval import audit_run
from .support_paired_eval import SIMULATOR_KEYS, analyze
from .support_pilot_collection import capture_command
from .train_entity import SEEDS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def timing(rows):
    eligible = [row for row in rows if row["eligible"]]
    deadlines = sum(row["execution_reason"] == "deadline" for row in eligible)
    return {"scheduled_starts": len(rows), "eligible_starts": len(eligible),
            "execution_ms_p50_p95_p99": (np.percentile([row["latency_ms"] for row in eligible], [50, 95, 99]).tolist()
                                        if eligible else None),
            "deadline_fallbacks": deadlines,
            "deadline_fallback_rate_per_eligible": deadlines / len(eligible) if eligible else None,
            "inference_status_counts": dict(Counter(row["inference_status"] for row in eligible if "inference_status" in row))}


def run(training, output, java, lombok, controller, port=13340):
    model_report = read(training / "validation_and_exports.json")
    fixed = model_report["fixed_action"]
    policies = {"native": (0, None), "native_repeat": (0, None), "fixed": (fixed, None)}
    hashes = {}
    for seed in SEEDS:
        for arm in ("raw_state", "random_encoder", "pretrained"):
            name = f"{arm}_{seed}"
            bundle = training / name / "export"
            metadata = bundle / "export.json"
            if checksum(metadata) != model_report["by_seed"][str(seed)][arm]["export_manifest_sha256"]:
                raise ValueError(f"Export changed for {name}")
            policies[name] = (None, bundle)
            hashes[name] = checksum(metadata)
    blocks = [list(range(start, start + 20)) for start in range(120000, 120400, 20)]
    rng = random.Random(290047)
    order = [rng.sample(list(policies), len(policies)) for _ in blocks]
    specification = {"layouts_by_session": blocks, "execution_order_by_session": order,
                     "export_sha256": hashes, "fixed_action": fixed, "bootstrap_seed": 290047,
                     "controller_sha256": checksum(controller),
                     "validation_report_sha256": checksum(training / "validation_and_exports.json")}
    output.mkdir(parents=True, exist_ok=True)
    spec_path = output / "schedule.json"
    if spec_path.exists():
        if read(spec_path) != specification:
            raise ValueError("The existing live schedule differs")
    else:
        write_json(spec_path, specification)
    all_rows = {name: [] for name in policies}
    evidence = {}
    simulator_signature = None
    for block, ids in enumerate(blocks):
        session = output / f"session_{block:02}"
        session.mkdir(exist_ok=True)
        for name in order[block]:
            fixed_action, bundle = policies[name]
            directory = session / name
            if not directory.exists():
                args = capture_command(directory, ids, java, lombok, controller, port)
                args.append("--warm-decision-path")
                if bundle is None:
                    args.extend(("--fixed-policy-action", str(fixed_action)))
                else:
                    args.extend(("--live-policy-export", str(bundle), "--onnx-threads", "2",
                                 "--warm-deadline-worker"))
                with (session / f"{name}.log").open("xb") as log:
                    subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
            audit = audit_run(directory)
            protocol = read(directory / "protocol.json")
            identity = audit["live_policy"]
            if (protocol["layout_ids"] != ids or audit["fixed_policy_action"] != fixed_action
                    or (bundle is None) != (identity is None)
                    or (identity is not None and identity["export_manifest_sha256"] != hashes[name])):
                raise ValueError(f"Unexpected schedule or deployed policy at {directory}")
            private = read(directory / "private_controller.json")
            if private["binary_sha256"] != specification["controller_sha256"]:
                raise ValueError(f"Changed game controller binary at {directory}")
            signature = ({key: protocol.get(key) for key in SIMULATOR_KEYS},
                         read(directory / "build.json")["compiler_sources"], private["engine_sha256"])
            if simulator_signature is not None and simulator_signature != signature:
                raise ValueError(f"Changed simulator protocol at {directory}")
            simulator_signature = signature
            rows = (directory / "policy_rows.jsonl").read_text(encoding="utf-8").splitlines()
            all_rows[name].extend(map(json.loads, rows))
            evidence[f"{block:02}/{name}"] = {"states_sha256": audit["source_sha256"],
                                             "policy_rows_sha256": checksum(directory / "policy_rows.jsonl")}
            print(f"Verified live session {block:02}, {name}", flush=True)
    native = ["native", "native_repeat"]
    contrasts = [{"name": f"{name}_vs_native_mean", "left": name, "right": native}
                 for name in policies if name not in native]
    for seed in SEEDS:
        for arm in ("random_encoder", "raw_state", "fixed"):
            right = arm if arm == "fixed" else f"{arm}_{seed}"
            contrasts.append({"name": f"pretrained_{seed}_vs_{right}",
                              "left": f"pretrained_{seed}", "right": [right]})
    contrasts.append({"name": "pretrained_seed_mean_vs_native_mean",
                      "left": [f"pretrained_{seed}" for seed in SEEDS], "right": native})
    clusters = {layout: str(i) for i, ids in enumerate(blocks) for layout in ids}
    result = analyze(all_rows, contrasts, cluster_by_layout=clusters, seed=290047)
    result.update({"latency_by_policy": {name: timing(rows) for name, rows in all_rows.items()},
                   "capture_hashes": evidence, "schedule_sha256": checksum(spec_path),
                   "scope": "400 held-out layouts, 20 independently launched simulator sessions per arm."})
    write_json(output / "paired_live_results.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("training", "output", "java", "lombok", "controller"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--port", type=int, default=13340)
    args = parser.parse_args()
    run(args.training, args.output, args.java, args.lombok, args.controller, args.port)
