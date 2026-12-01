"""Extract original tracker observations and audit strict 20 Hz window availability."""
from argparse import ArgumentParser
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess

from .experiment import checksum, write_json
from .simulator import SUMATRA_COMMIT, SUMATRA_RUNTIME, JAVA_SOURCE

PERIOD_NS = 50_000_000
WINDOW_TICKS = 36  # 16 context ticks and the last target ending 1 s later


def cadence_audit(path):
    counts = Counter()
    geometry = set()
    previous = None
    timestamps = set()

    def finish_segment():
        counts["strict_windows"] += sum(
            all(stamp + PERIOD_NS * offset in timestamps for offset in range(1, WINDOW_TICKS))
            for stamp in timestamps
        )
        timestamps.clear()

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            counts["observations"] += 1
            size = tuple(row["field_size_m"])
            if (len(size) != 2 or any(not math.isfinite(value) or value <= 0 for value in size)
                    or len(row["ball"]) != 6 or not all(map(math.isfinite, row["ball"]))):
                raise ValueError(f"Invalid field dimensions or ball state in {path}")
            geometry.add(size)
            roster = tuple(sorted((bot["team"], bot["id"]) for bot in row["robots"]))
            if len(set(roster)) != len(roster):
                raise ValueError(f"Duplicate robot identity in {path}")
            if any(not all(map(math.isfinite, bot["pose_m_rad"] + bot["velocity_mps_radps"]))
                   for bot in row["robots"]):
                raise ValueError(f"Nonfinite robot state in {path}")
            key = (row["segment"], row["blue_positive_half"], size, roster)
            stamp = row["timestamp_ns"]
            if previous is None or key != previous[0] or stamp < previous[1] or stamp - previous[1] > PERIOD_NS:
                finish_segment()
                counts["segments"] += 1
            if stamp in timestamps:
                counts["repeated_tracker_timestamps"] += 1
            timestamps.add(stamp)
            previous = (key, stamp)
    finish_segment()
    return {"observations": counts["observations"], "segments": counts["segments"],
            "repeated_tracker_timestamps": counts["repeated_tracker_timestamps"],
            "strict_windows": counts["strict_windows"], "field_sizes_m": sorted(geometry)}


def extract_archive(archive, coverage_file, output, java):
    catalog = json.loads((archive / "match_catalog.json").read_text())
    coverage = {row["file"]: row for row in json.loads(coverage_file.read_text())}
    matches = catalog["matches"]
    if len({row["match_id"] for row in matches}) != len(matches):
        raise ValueError("Archive contains duplicate match IDs")
    output.mkdir(parents=True, exist_ok=False)
    source = JAVA_SOURCE.with_name("TrackerCoverage.java")
    libraries = sorted((SUMATRA_RUNTIME / "lib").glob("*.jar"))
    classpath = os.pathsep.join(map(str, libraries))
    with (output / "compile.log").open("x") as log:
        subprocess.run([str(java), "-m", "jdk.compiler/com.sun.tools.javac.Main", "-proc:none",
                        "-cp", classpath, "-d", str(output), str(source)],
                       stdout=log, stderr=subprocess.STDOUT, timeout=30, check=True)
    classpath = os.pathsep.join([str(output), classpath])
    results = []
    for row in matches:
        name = row["file_name"]
        path = archive / row["source_file"]
        if checksum(path) != row["source_sha256"]:
            raise ValueError(f"Source checksum differs for {name}")
        trackers = coverage[name]["trackers"]
        tracker = max(trackers, key=lambda uuid: (trackers[uuid]["openPlayFrames"], uuid))
        target = output / f"{row['match_id']}.jsonl"
        command = [str(java), "-cp", classpath, "TrackerCoverage", "extract", str(path), tracker, str(target)]
        with target.with_suffix(".log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=60, check=True)
        result = {"match_id": row["match_id"], "split": row["split"], "tracker_uuid": tracker,
                  "file": target.name, "source_sha256": row["source_sha256"],
                  "sha256": checksum(target), **cadence_audit(target)}
        results.append(result)
        print(result, flush=True)
    write_json(output / "manifest.json", {"sumatra_pin": SUMATRA_COMMIT, "extractor_sha256": checksum(source),
                                          "period_ns": PERIOD_NS, "window_ticks": WINDOW_TICKS, "matches": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--coverage", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    extract_archive(args.archive, args.coverage, args.output, args.java)
