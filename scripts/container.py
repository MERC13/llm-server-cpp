"""Builds the server's Docker image, and runs it the way a careful user would."""

import select
import socket
import subprocess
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


def start_container(image, options, port=None, careful=CAREFUL, seconds=300):
    """Returns the running `docker run`, with the container's name in `name`, and the port on this computer."""
    if port is None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
    name = f"llm-server-{uuid.uuid4().hex[:8]}"
    # `docker run` passes signals on to the container. So if this script ends in any way, the server is asked to stop.
    command = ["setpriv", "--pdeathsig", "TERM", "docker", "run", "--rm", "--name", name, "-p", f"127.0.0.1:{port}:8080", *careful, image, *options]
    server = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    server.name = name
    ready = select.select([server.stdout], [], [], seconds)[0]
    if not ready or server.stdout.readline() != "listening on http://0.0.0.0:8080\n":
        # Ending `docker run` alone would leave the container running.
        subprocess.run(["docker", "kill", name], capture_output=True)
        server.kill()
        server.wait()
        raise SystemExit(f"the image {image} did not start" + ("" if ready else f" within {seconds} s"))
    return server, port
