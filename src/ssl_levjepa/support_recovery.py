"""Recover unfinished K=5 captures after a verified collection timeout.

Completed chunks are immutable. Recovery uses the existing compiled JVM command,
never rebuilds the simulator and never responds to a scientific gate result.
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic
from uuid import UUID

from .experiment import checksum, write_json
from .private_controller import running
from .support_campaign import audit_support


def complete_chunk(path, layout):
    if not path.is_file():
        return False
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1 and not content.endswith("\n"):
                return False
            raise ValueError("Malformed complete capture record") from None
        if row.get("layout_id") != layout or row.get("replicate") not in range(5):
            raise ValueError("Capture identity differs from its scheduled chunk")
        rows.append(row)
    if len({row["replicate"] for row in rows}) != len(rows):
        raise ValueError("Repeated action in capture chunk")
    return len(rows) == 5 and content.endswith("\n")


def read_timeout_log(path):
    raw = path.read_bytes()
    return raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")


def canonical_engine(content):
    """Retain every engine setting; normalize only tracker identity and team-directory order."""
    engine = json.loads(content)
    UUID(engine["activeTrackerSource"])
    teams = engine["teams"]
    if not isinstance(teams, list) or not all(isinstance(team, str) for team in teams):
        raise ValueError("Invalid controller team directory")
    engine.pop("activeTrackerSource")
    engine["teams"] = sorted(teams)  # Duplicates are preserved; membership changes still fail.
    return json.dumps(engine, sort_keys=True, separators=(",", ":"))


def reset_auto_managed_engine(runtime, baseline, expected_sha256, label):
    """Archive auto-managed metadata and restore exact hash-verified launch bytes."""
    engine = runtime / "config/engine.yaml"
    if checksum(baseline) != expected_sha256:
        raise ValueError("Original controller engine configuration is not available")
    before = checksum(engine)
    if before == expected_sha256:
        return {"reset": False, "sha256": before}
    initial, current = baseline.read_bytes(), engine.read_bytes()
    if canonical_engine(initial) != canonical_engine(current):
        raise ValueError("Controller rules/configuration changed beyond auto-managed metadata")
    archive = runtime.parent / f"{label}.engine_before_reset.yaml"
    with archive.open("xb") as output:
        output.write(current)
    temporary = engine.with_suffix(".restore.tmp")
    with temporary.open("xb") as output:
        output.write(initial)
    temporary.replace(engine)
    if checksum(engine) != expected_sha256:
        raise RuntimeError("Controller launch configuration was not restored exactly")
    return {"reset": True, "before_sha256": before, "restored_sha256": expected_sha256,
            "archive": archive.name, "allowed_differences": ["activeTrackerSource UUID", "teams directory ordering"]}


def recover(run, *, maximum_seconds=3600):
    run = run.resolve()
    original = json.loads((run / "runtime.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    log = run.parent / (run.name + ".log")
    if (original["status"] != "failed" or "subprocess.TimeoutExpired" not in read_timeout_log(log)
            or not protocol.get("fresh_process_per_layout") or protocol["replicates"] != 5
            or not protocol.get("private_controller") or protocol.get("full_onnx") or protocol.get("dummy_onnx")):
        raise ValueError("Recovery requires a verified timeout of a private fixed-action capture")
    with (run / "recovery.lock").open("x", encoding="utf-8") as lock:
        lock.write("One mechanical recovery; never retry scientific gates.\n")
    previous_runtime = run / "runtime_before_timeout.json"
    if previous_runtime.exists() and json.loads(previous_runtime.read_text()) != original:
        raise ValueError("Original timeout runtime evidence changed")
    if not previous_runtime.exists():
        write_json(previous_runtime, original)
    bytecode = {str(path.relative_to(run)): checksum(path) for path in (run / "classes").rglob("*.class")}
    if not bytecode:
        raise ValueError("Original compiled simulator is unavailable")
    missing, retained = [], []
    for layout in protocol["layout_ids"]:
        (retained if complete_chunk(run / f"layout_{layout:06}.jsonl", layout) else missing).append(layout)
    controller = json.loads((run / "private_controller.json").read_text())
    runtime = run / "private_runtime"
    if (checksum(Path(controller["command"][0])) != controller["binary_sha256"]
            or checksum(runtime / "config/moduli/ssl_record.xml") != controller["xml_sha256"]):
        raise ValueError("Original controller binary or configuration changed")
    from .simulator import SUMATRA_RUNTIME
    baseline_engine = SUMATRA_RUNTIME / "config/engine.yaml"
    engine_resets = [reset_auto_managed_engine(runtime, baseline_engine, controller["engine_sha256"], "recovery_initial")]
    command = list(protocol["command"])
    if Path(command[command.index("-cp") + 1].split(os.pathsep)[0]).resolve() != run / "classes":
        raise ValueError("Recovery command does not use the verified original bytecode directory")
    output_index = command.index("SupportResetProbe") + 1
    result = {"cause": "verified_subprocess_timeout", "retained_layouts": retained, "unfinished_layouts": missing,
              "original_runtime": original, "original_bytecode_sha256": bytecode,
              "interrupted_chunks": [], "completed_reruns": [], "status": "running",
              "controller_engine_resets": engine_resets,
              "scope": "Mechanical completion only. Partial records are retained and excluded from paired labels; no outcome-dependent retry."}
    write_json(run / "recovery.json", result)
    started = monotonic()
    try:
        with (run / "recovery_simulator.log").open("xb") as stream:
            for index, layout in enumerate(missing):
                chunk = run / f"layout_{layout:06}.jsonl"
                if chunk.exists():
                    preserved = chunk.with_suffix(".interrupted.jsonl")
                    if preserved.exists() or chunk.resolve().parent != run:
                        raise ValueError("Interrupted capture destination is not safe and unique")
                    chunk.rename(preserved)
                    result["interrupted_chunks"].append({"path": preserved.name, "sha256": checksum(preserved),
                        "complete_record_lines": preserved.read_bytes().count(b"\n")})
                trial = list(command)
                trial[output_index], trial[output_index + 1], trial[output_index + 8] = str(chunk), "1", str(layout)
                remaining = maximum_seconds - (monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Bounded capture recovery expired")
                engine_resets.append(reset_auto_managed_engine(runtime, baseline_engine,
                    controller["engine_sha256"], f"recovery_layout_{layout:06}"))
                with running(runtime, controller["command"], run / f"recovery_controller_{index:05}.log"):
                    subprocess.run(trial, cwd=runtime, stdout=stream, stderr=subprocess.STDOUT,
                                   check=True, timeout=min(180, remaining))
                if not complete_chunk(chunk, layout):
                    raise ValueError("Recovered capture did not complete all five scheduled actions")
                result["completed_reruns"].append(layout)
                write_json(run / "recovery.json", result)
        if any(checksum(run / name) != digest for name, digest in bytecode.items()):
            raise ValueError("Simulator bytecode changed during mechanical recovery")
        states = run / "states.jsonl"
        if states.exists():
            raise FileExistsError("Recovery cannot overwrite an existing merged capture")
        temporary = run / "recovered_states.partial"
        with temporary.open("xb") as output:
            for layout in protocol["layout_ids"]:
                chunk = run / f"layout_{layout:06}.jsonl"
                if not complete_chunk(chunk, layout):
                    raise ValueError("Registered layout is missing after recovery")
                with chunk.open("rb") as source:
                    shutil.copyfileobj(source, output)
        temporary.rename(states)
        audit = audit_support(states)
        result.update(status="completed", recovery_wall_seconds=monotonic() - started,
                      source_sha256=audit["source_sha256"],
                      extra_complete_records_in_interrupted_chunks=sum(row["complete_record_lines"] for row in result["interrupted_chunks"]))
        write_json(run / "recovery.json", result)
        write_json(run / "runtime.json", {"status": "completed", "wall_seconds": original["wall_seconds"] + monotonic() - started,
                   "timeout_recovery": {"manifest_sha256": checksum(run / "recovery.json"),
                                        "retained_layouts": len(retained), "rerun_layouts": len(missing)}})
        return result
    except Exception as error:
        result.update(status="failed_no_second_recovery", error=repr(error), recovery_wall_seconds=monotonic() - started)
        write_json(run / "recovery.json", result)
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = recover(args.run)
    print({key: result[key] for key in ("status", "retained_layouts", "completed_reruns")})
