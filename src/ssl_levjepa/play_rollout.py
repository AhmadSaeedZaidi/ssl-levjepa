"""Run independent 2 Hz play-selector segments with the pinned Sumatra runtime."""
from argparse import ArgumentParser
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
from time import monotonic

from .coordination_sim import compile_overlay, replace_one
from .experiment import checksum, write_json
from .private_controller import ControllerExited, configure, running
from .simulator import SUMATRA_RUNTIME
from .windows_cpu_load import idle_preflight, load_summary, sample_background


REPLAY_SLATE_SIZE = 7


class CaptureFailed(RuntimeError):
    """A simulator or controller process failed to record the scheduled capture."""


def capture_with_retry(output, *args, **kwargs):
    """Resume completed captures and preserve failed attempts before replaying the same starts."""
    output = output.resolve()
    for attempt in range(4):
        if output.exists():
            runtime = output / "runtime.json"
            if runtime.is_file() and json.loads(runtime.read_text(encoding="utf-8"))["status"] == "completed":
                return output / "episodes.jsonl"
            archive = output.parent / "failed_attempts" / output.name
            archive.mkdir(parents=True, exist_ok=True)
            archived = sorted(archive.iterdir())
            if len(archived) >= 4:
                raise CaptureFailed(f"Retry limit reached for {output.name}; see {archive}")
            output.rename(archive / f"attempt_{len(archived) + 1:02}")
        try:
            return capture(output, *args, **kwargs)
        except (CaptureFailed, ControllerExited, subprocess.SubprocessError) as error:
            if attempt == 3:
                raise
            print(f"Retrying {output.name} with the same registered starts: {error}", flush=True)


def build(output, java, lombok, reproducible_warmup=False):
    output.mkdir(parents=True, exist_ok=False)
    return compile_overlay(output, lombok, support=True, strategy=True, java=java, prepare_runtime=False,
                           stable_bot_id_hash=reproducible_warmup, seeded_pathfinder=reproducible_warmup,
                           ordered_pass_sampling=reproducible_warmup)


def capture(output, classes, java, controller, *, port, division, roster, first, episodes, seconds, play,
            onnx=None, learned=False, cpu_threads=None, hold_ticks=1, margin=0., temperature=0., layout_first=None,
            replay_warmup=False, replay_slate=False, record_idle_cpu=False, idle_wait_seconds=0):
    output, classes = output.resolve(), classes.resolve()
    limits = {"DIV_A": 11, "DIV_B": 6}
    if (division not in limits or len(roster) != 2 or not all(2 <= count <= limits[division] for count in roster)
            or first < 0 or episodes < 1 or not 1 <= seconds <= 20 or not -3 <= play <= 5
            or (onnx is not None and not onnx.is_file()) or (learned and (onnx is None or play != 0))
            or hold_ticks not in (1, 3, 4) or not math.isfinite(margin) or margin < 0
            or not math.isfinite(temperature) or temperature < 0
            or (layout_first is not None and (type(layout_first) is not int or layout_first < 0))
            or (replay_warmup and (layout_first is None or episodes % 2 or play < 0 or onnx is not None))
            or (replay_slate and (layout_first is None or episodes % REPLAY_SLATE_SIZE
                                 or play != 0 or onnx is not None or replay_warmup))
            or (not learned and (hold_ticks != 1 or margin or temperature))
            or (cpu_threads is not None and (type(cpu_threads) is not int or cpu_threads < 1))
            or idle_wait_seconds < 0 or (idle_wait_seconds and not record_idle_cpu)):
        raise ValueError("Invalid play-selector rollout schedule")
    output.mkdir(parents=True, exist_ok=False)
    cpu_evidence = None
    if record_idle_cpu:
        preflight, prior = idle_preflight(idle_wait_seconds)
        cpu_evidence = {"before": preflight, "during": [], "prior_preflight_windows": prior}
        if not load_summary(preflight)["pass"]:
            write_json(output / "cpu_load.json", cpu_evidence)
            raise CaptureFailed("Background CPU activity exceeded the qualification preflight limit")
    runtime, controller_args = configure(output, SUMATRA_RUNTIME, controller, port)
    xml = runtime / "config/moduli/ssl_record.xml"
    text = xml.read_text(encoding="utf-8")
    if division == "DIV_A":
        text = replace_one(text, "<geometry>DIV_B</geometry>", "<geometry>DIV_A</geometry>")
    text = replace_one(text, "<source>CI</source>", f"<source>CI</source>\n            <division>{division}</division>")
    xml.write_text(text, encoding="utf-8")
    path = output / "episodes.jsonl"
    args = [str(java), "-Xmx2g", "-Dautoref.mode=ACTIVE", "--enable-preview", "--enable-native-access=ALL-UNNAMED",
            "-cp", os.pathsep.join((str(classes), str(SUMATRA_RUNTIME / "lib/*"))),
            "PlaySelectorRollout", str(path), *map(str, (first, episodes, seconds, *roster, play, division))]
    if cpu_threads is not None:
        args.insert(2, f"-XX:ActiveProcessorCount={cpu_threads}")
    if onnx is not None or layout_first is not None:
        args.extend((str(onnx.resolve()) if onnx is not None else "", "policy" if learned else "shadow",
                     str(hold_ticks), str(margin), str(temperature)))
    if layout_first is not None:
        args.append(str(layout_first))
    if replay_warmup:
        args.append("replay_warmup")
    if replay_slate:
        args.append("replay_slate")
    protocol = {"division": division, "roster": roster, "first_episode": first, "episodes": episodes,
                                         "duration_s": seconds, "play": play, "seed_rule": "episode_id" if layout_first is None else "paired_layout_seed",
                                         "first_layout_seed": layout_first if layout_first is not None else first, "command": args,
                                         "autoref_mode": "ACTIVE",
                                         "jvm_active_processor_count": cpu_threads,
                                         "hold_ticks": hold_ticks, "advantage_margin": margin, "temperature": temperature,
                                         "onnx_sha256": checksum(onnx) if onnx is not None else None, "learned": learned,
                                         "runtime_config_sha256": checksum(xml), "controller_sha256": checksum(controller),
                                         "build_sha256": checksum(classes.parent / "build.json")}
    if replay_warmup:
        protocol.update(seed_rule="actuator_replay_layout_pairs", replay_warmup=True)
    if replay_slate:
        protocol.update(seed_rule="actuator_replay_layout_slates", replay_slate=True)
    write_json(output / "protocol.json", protocol)
    started, status = monotonic(), "failed"
    try:
        with (output / "simulator.log").open("xb") as log, running(runtime, controller_args, output / "controller.log") as referee:
            deadline = monotonic() + max(180, episodes * (seconds * 12 + 30))
            with subprocess.Popen(args, cwd=runtime, stdout=log, stderr=subprocess.STDOUT) as simulator:
                try:
                    monitor = sample_background(simulator.pid, referee.pid) if record_idle_cpu else nullcontext()
                    with monitor as sample:
                        while simulator.poll() is None:
                            if referee.poll() is not None:
                                raise ControllerExited(f"Private SSL Game Controller exited with status {referee.returncode}")
                            if monotonic() >= deadline:
                                raise CaptureFailed("Sumatra exceeded the capture time budget")
                            try:
                                simulator.wait(timeout=1)
                            except subprocess.TimeoutExpired:
                                if sample is not None:
                                    cpu_evidence["during"].append(sample())
                        if simulator.returncode:
                            raise CaptureFailed(f"Sumatra exited with status {simulator.returncode}")
                finally:
                    if simulator.poll() is None:
                        simulator.kill()
        with path.open(encoding="utf-8") as stream:
            ids = [json.loads(line)["episode_id"] for line in stream]
        if ids != list(range(first, first + episodes)):
            raise ValueError("Captured episodes differ from the registered schedule")
        if cpu_evidence is not None and not load_summary(cpu_evidence["during"])["pass"]:
            raise CaptureFailed("Background CPU activity exceeded the qualification limit during the capture")
        status = "completed"
        return path
    finally:
        if cpu_evidence is not None:
            write_json(output / "cpu_load.json", cpu_evidence)
        write_json(output / "runtime.json", {"status": status, "wall_seconds": monotonic() - started,
                                             "source_sha256": checksum(path) if path.exists() else None})


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compiler = commands.add_parser("build")
    compiler.add_argument("--lombok", type=Path, required=True)
    compiler.add_argument("--reproducible-warmup", action="store_true",
                          help="Use stable bot IDs, seeded pathfinding and ordered pass sampling in the probe build")
    rollout = commands.add_parser("capture")
    rollout.add_argument("--classes", type=Path, required=True)
    rollout.add_argument("--controller", type=Path, required=True)
    rollout.add_argument("--port", type=int, required=True)
    rollout.add_argument("--division", choices=("DIV_A", "DIV_B"), required=True)
    rollout.add_argument("--roster", type=int, nargs=2, required=True)
    rollout.add_argument("--first", type=int, required=True)
    rollout.add_argument("--episodes", type=int, required=True)
    rollout.add_argument("--seconds", type=int, default=15)
    rollout.add_argument("--play", type=int, default=-1, help="-1 epsilon-greedy, -2 fixed by episode ID, -3 sticky uniform")
    rollout.add_argument("--onnx", type=Path, help="Shadow-score this model during fixed or exploratory play")
    rollout.add_argument("--learned", action="store_true", help="Execute the deadline-guarded selection from --onnx")
    rollout.add_argument("--cpu-threads", type=int, help="Cap JVM parallelism without changing ONNX intra-op threads")
    rollout.add_argument("--hold-ticks", type=int, choices=(1, 3, 4), default=1, help="4 samples either three or four ticks")
    rollout.add_argument("--margin", type=float, default=0.)
    rollout.add_argument("--temperature", type=float, default=0.)
    rollout.add_argument("--layout-first", type=int, help="Independent layout seed range shared across comparison arms")
    rollout.add_argument("--replay-warmup", action="store_true",
                         help="Pair native and fixed-play segments using native actuator commands for the first 800 ms")
    rollout.add_argument("--replay-slate", action="store_true",
                         help="Replay the complete play slate, including native, from each native warm-up")
    for command in (compiler, rollout):
        command.add_argument("--java", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    print((build if command == "build" else capture)(**args))


if __name__ == "__main__":
    main()
