"""Builds the server's Docker image, and runs it the way a careful user would."""

import select
import socket
import subprocess
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "llm-server:checked"  # Has its own name, so the checks never replace the image that the README builds.
# It can't change its own files, has no special rights and can't get any.
CAREFUL = ["--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]


def build_image():
    """Returns the image's id, which is the same whenever the files that go into it are."""
    # Without the last option, Docker adds a record with the time of the build, and the id is always new.
    result = subprocess.run(["docker", "build", "-q", "-t", IMAGE, "--provenance=false", "."], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"the image doesn't build. Is Docker running?\n{result.stderr[-2000:]}")
    return result.stdout.strip()


def free_port():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


def start_container(image, options, careful=CAREFUL, seconds=300):
    """Returns the running `docker run`, with the container's name in `name`, and the port on this computer."""
    for _ in range(20):
        name, port = f"llm-server-{uuid.uuid4().hex[:8]}", free_port()
        # `docker run` passes signals on to the container. So if this script ends in any way, the server is asked to stop.
        command = ["setpriv", "--pdeathsig", "TERM", "docker", "run", "--rm", "--name", name, "-p", f"127.0.0.1:{port}:8080", *careful, image, *options]
        with tempfile.TemporaryFile("w+") as errors:
            server = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True)
            server.name = name
            ready = select.select([server.stdout], [], [], seconds)[0]
            if ready and server.stdout.readline() == "listening on http://0.0.0.0:8080\n":
                return server, port
            # Ending `docker run` alone would leave the container running.
            subprocess.run(["docker", "kill", name], capture_output=True)
            server.kill()
            server.wait()
            errors.seek(0)
            reason = errors.read()[-500:] if ready else f"it wasn't ready after {seconds} s"
        # Windows reserves some ports, which look free from here. Any other reason is a real failure.
        if "ports are not available" not in reason and "port is already allocated" not in reason:
            break
    raise SystemExit(f"the image {image} did not start: {reason}")
