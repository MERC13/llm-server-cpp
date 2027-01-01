"""Runs the server's Docker image the way a careful user would."""

import re
import socket
import subprocess
import uuid

# It can't change its own files, has no special rights and can't get any.
CAREFUL = ["--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]


def start_container(image, options, port=None, careful=CAREFUL):
    """Returns the running `docker run`, with the container's name in `name`, and the port on this computer."""
    if port is None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
    name = f"llm-server-{uuid.uuid4().hex[:8]}"
    command = ["docker", "run", "--rm", "--name", name, "-p", f"127.0.0.1:{port}:8080", *careful, image, *options]
    server = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    server.name = name
    if not re.fullmatch(r"listening on http://0\.0\.0\.0:8080\n", server.stdout.readline()):
        server.kill()
        raise SystemExit(f"the image {image} did not start")
    return server, port
