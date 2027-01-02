#!/usr/bin/env python3
"""Builds the Docker image and checks that the server in it is the same as outside.

  .venv/bin/python scripts/check_docker.py             builds the server and the image, and checks the image
  .venv/bin/python scripts/check_docker.py --quick     without the long checks of scripts/check_server.py

Needs Docker. The speed is measured by scripts/compare.py --docker.
"""

import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from container import CAREFUL, IMAGE, build_image, start_container
from load_test import about

ROOT = Path(__file__).resolve().parent.parent
MODEL = "models/qwen2.5-0.5b-instruct"
EMULATED = "llm-server:emulated"
PORTABLE, FAST = "/usr/local/lib/libllm_server.so", "/usr/local/lib/glibc-hwcaps/x86-64-v4/libllm_server.so"
MAX_SIZE = 1.2e9  # Bytes, unpacked.
# In the first one, two words are almost equally likely at the start. With 8 bits, a difference in the last digit of one
# number in a layer can be enough to change the answer, so these questions also notice code that rounds differently.
QUESTIONS = ["Name three colors.", "Write a haiku about the sea.", "What is the capital of Peru?", "Explain gravity to a child.", "Count from 1 to 10.",
             "Give me a name for a cat.", "Why is the sky blue?", "Write a Python function that adds two numbers."]  # fmt: skip
CHATS = [json.dumps({"messages": [{"role": "user", "content": question}], "max_tokens": 32, "temperature": 0}) for question in QUESTIONS]
LOADER = "/lib64/ld-linux-x86-64.so.2"  # Starts programs, and can be told to ignore the folder for newer processors.
# The image again, with a program that pretends to be another processor. This one is from 2008 and has no AVX at all.
EMULATOR = f"""FROM {IMAGE}
USER root
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends qemu-user >/dev/null
USER 10001:10001
ENTRYPOINT ["qemu-x86_64", "-cpu", "Nehalem", "/usr/local/bin/llm-server", "/{MODEL}", "--host", "0.0.0.0"]
"""


def docker(*arguments, **options):
    result = subprocess.run(["docker", *arguments], cwd=ROOT, capture_output=True, text=True, **options)
    if result.returncode != 0:
        sys.exit(f"docker {arguments[0]} failed:\n{result.stderr[-2000:]}")
    return result.stdout.strip()


def ask(port, chats=CHATS, host="127.0.0.1"):
    answers = []
    for chat in chats:
        connection = http.client.HTTPConnection(host, port, timeout=900)
        connection.request("POST", "/v1/chat/completions", chat)
        answers.append(json.loads(connection.getresponse().read())["choices"][0]["message"]["content"])
    return answers


def compare(found, wanted):
    """Whether the answers are the same, and what to print about them."""
    same = sum(a == b for a, b in zip(found, wanted, strict=True))
    different = next((f", but {a!r} instead of {b!r}" for a, b in zip(found, wanted, strict=True) if a != b), "")
    return same == len(wanted), f"{same} of {len(wanted)} answers are the same as without Docker{different}"


def stop(server):
    """Returns the exit code, and how long it took."""
    start = time.time()
    docker("stop", "--timeout", "10", server.name)
    return server.wait(20), time.time() - start


def thread_count(server):
    return int(about(server.name, "status").split("Threads:")[1].split()[0])


def libraries(server):
    return {line.split()[-1] for line in about(server.name, "maps").splitlines() if "libllm_server" in line}


def checks():
    direct = subprocess.Popen([ROOT / "build/release/llm-server", MODEL, "--port", "0"], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        wanted = ask(int(direct.stdout.readline().rsplit(":", 1)[1]))
    finally:
        direct.terminate()
        direct.wait(30)

    # Of all layers, because files that a later layer replaces or removes still take up space.
    size = sum(map(int, docker("history", "--human=false", "--format", "{{.Size}}", IMAGE).split()))
    yield "size", size < MAX_SIZE, f"{size / 1e9:.2f} GB unpacked"

    began = time.time()
    server, port = start_container(IMAGE, [])
    ready, threads = time.time() - began, thread_count(server)
    try:
        yield "same answers", *compare(ask(port), wanted)
        user = about(server.name, "status").split("Uid:")[1].split()[0]
        yield "no admin rights", user != "0", f"runs as user {user}, can't change its files, ready after {ready:.1f} s"
        used = libraries(server)
        yield "fast code", used == {FAST}, f"on this processor it uses {used}"
    finally:
        code, took = stop(server)
    yield "stops when asked to", code == 0 and took < 5, f"exit code {code} after {took:.1f} s"

    server, _ = start_container(IMAGE, [], careful=[*CAREFUL, "--network", "none", "--cpus", "2"])
    try:
        saved = threads - thread_count(server)
        yield "limited processors", saved == os.cpu_count() // 2 - 2, f"with a limit of 2, it uses {saved} threads less"
        # There's no way in from outside, so the question is asked from inside.
        script = f"exec 3<>/dev/tcp/127.0.0.1/8080; printf 'POST /v1/chat/completions HTTP/1.0\\r\\nContent-Length: {len(CHATS[0])}\\r\\n\\r\\n%s' '{CHATS[0]}' >&3; cat <&3"
        answer = docker("exec", server.name, "bash", "-c", script)
        yield "needs no internet", json.dumps(wanted[0])[1:-1] in answer, "the same answer without a network"
    finally:
        stop(server)

    # What all other processors run: the other library, and in it the plain kernel. This one can run both.
    options = ["--glibc-hwcaps-mask", "x86-64-v2", "/usr/local/bin/llm-server", f"/{MODEL}", "--host", "0.0.0.0", "--kernel", "scalar"]
    server, port = start_container(IMAGE, options, careful=[*CAREFUL, "--entrypoint", LOADER])
    try:
        (same, detail), used = compare(ask(port), wanted), libraries(server)
        yield "portable code", same and used == {PORTABLE}, f"{detail}, with {used}"
    finally:
        stop(server)

    docker("build", "-q", "-t", EMULATED, "-", input=EMULATOR)
    began = time.time()
    server, port = start_container(EMULATED, ["--threads", "2"])
    try:
        (same, detail), used = compare(ask(port, CHATS[:1]), wanted[:1]), libraries(server)
        yield "old processors", same and used == {PORTABLE}, f"{detail}, without AVX, in {time.time() - began:.0f} s"
    finally:
        stop(server)


def main():
    start, good = time.time(), True
    for command in (["cmake", "--preset", "release"], ["cmake", "--build", "--preset", "release"]):
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    print(f"built the image {build_image()} in {time.time() - start:.0f} s")
    for name, passed, detail in checks():
        good &= passed
        print(f"{'pass' if passed else 'FAIL'}  {name:24} {detail}", flush=True)
    if "--quick" not in sys.argv:
        for options in ([], ["--bits", "4"]):
            good &= subprocess.run([sys.executable, "-B", ROOT / "scripts/check_server.py", "--image", IMAGE, *options]).returncode == 0
    print("the image passes" if good else "THE IMAGE FAILED")
    sys.exit(not good)


if __name__ == "__main__":
    main()
