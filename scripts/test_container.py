#!/usr/bin/env python3
"""Checks that scripts/container.py never leaves a container behind. Takes some seconds and needs Docker."""

import subprocess
import sys
import time
from pathlib import Path

from container import start_container

IMAGE = "ubuntu:24.04"
READY = "echo listening on http://0.0.0.0:8080"


def running():
    return set(subprocess.run(["docker", "ps", "--format", "{{.Names}}"], check=True, capture_output=True, text=True).stdout.split())


def refused(command, seconds):
    """Whether it gives up on this program in time."""
    start = time.time()
    try:
        start_container(IMAGE, ["sh", "-c", command], seconds=seconds)
    except SystemExit:
        return time.time() - start < seconds + 10
    return False


def main():
    before = running()
    cases = {"a server that never says anything": refused("sleep 100", 3), "a server on another port": refused("echo listening on http://0.0.0.0:9000; sleep 100", 30),
             "a server that ends at once": refused("exit 1", 30)}  # fmt: skip
    cases["none of them is left"] = running() == before

    wait = f"trap 'exit 0' TERM; {READY}; while :; do sleep 0.1; done"
    script = f"import container, time; container.start_container({IMAGE!r}, ['sh', '-c', {wait!r}]); print('ready', flush=True); time.sleep(100)"
    with subprocess.Popen([sys.executable, "-B", "-c", script], cwd=Path(__file__).parent, stdout=subprocess.PIPE, text=True) as killed:
        started = killed.stdout.readline() == "ready\n" and len(running() - before) == 1
        killed.kill()
    time.sleep(3)
    cases["a script that was killed"] = started and running() == before
    for name, good in cases.items():
        print(f"{'pass' if good else 'FAIL'}  {name}")
    sys.exit(not all(cases.values()))


if __name__ == "__main__":
    main()
