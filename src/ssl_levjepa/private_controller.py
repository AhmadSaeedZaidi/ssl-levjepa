"""Own a private loopback SSL Game Controller without Sumatra's global process cleanup."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import socket
import subprocess

from .experiment import checksum, write_json


class ControllerExited(RuntimeError):
    """The owned referee exited before its simulator capture ended."""


def configure(output, distribution, binary, base_port):
    if not 1024 <= base_port <= 65530 or not binary.is_file():
        raise ValueError("Choose six consecutive private ports and a pinned game-controller binary")
    # Fail before launching an owned child if a user's existing service is already there.
    for offset in range(6):
        protocol = socket.SOCK_STREAM if offset < 4 else socket.SOCK_DGRAM
        with socket.socket(socket.AF_INET, protocol) as listener:
            listener.bind(("127.0.0.1", base_port + offset))
    runtime = output / "private_runtime"
    shutil.copytree(distribution / "config", runtime / "config")
    path = runtime / "config/moduli/ssl_record.xml"
    source = path.read_text(encoding="utf-8")
    port = {"ci": base_port, "team": base_port + 1, "autoref": base_port + 2,
            "remote": base_port + 3, "tracker": base_port + 4, "vision": base_port + 5}
    replacements = {
        "<gameController>true</gameController>": "<gameController>false</gameController>",
        "<ci-port>11009</ci-port>": f"<ci-port>{port['ci']}</ci-port>",
        "<gameControllerPort>11008</gameControllerPort>": f"<gameControllerPort>{port['team']}</gameControllerPort>",
        '<module id="edu.tigers.autoreferee.module.AutoRefModule">':
            '<module id="edu.tigers.autoreferee.module.AutoRefModule">\n'
            f"        <properties><gameControllerPort>{port['autoref']}</gameControllerPort></properties>",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError("Pinned controller configuration differs from the expected record module")
        source = source.replace(old, new, 1)
    path.write_text(source, encoding="utf-8")
    private_name = f"support-controller-{base_port}.exe" if os.name == "nt" else f"support-controller-{base_port}"
    local = runtime / private_name
    shutil.copy2(binary, local)
    command = [str(local), "-timeAcquisitionMode", "ci", "-backendOnly", "-publishAddress", ""]
    flag_names = {"ci": "ciAddress", "team": "teamAddress", "autoref": "autorefAddress", "remote": "remoteControlAddress",
                  "tracker": "trackerAddress", "vision": "visionAddress"}
    for name, flag in flag_names.items():
        command.extend((f"-{flag}", f"127.0.0.1:{port[name]}"))
    evidence = {"binary_sha256": checksum(local), "xml_sha256": checksum(path), "ports": port,
                "engine_sha256": checksum(runtime / "config/engine.yaml"), "command": command}
    write_json(output / "private_controller.json", evidence)
    return runtime, command


@contextmanager
def running(runtime, command, logfile):
    # The controller's persisted match history is private to this job and must start empty for each JVM.
    state_file = runtime / "build/state-store.json.stream"
    state_file.unlink(missing_ok=True)
    with logfile.open("xb") as log:
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        process = subprocess.Popen(command, cwd=runtime, stdout=log, stderr=subprocess.STDOUT, **kwargs)
        try:
            yield process
            if process.poll() is not None:
                raise ControllerExited(f"Private SSL Game Controller exited with status {process.returncode}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
