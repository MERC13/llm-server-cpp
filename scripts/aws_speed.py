#!/usr/bin/env python3
"""Runs on the machine on AWS: compares the server's Docker image with the same program without Docker.

  scripts/aws_speed.py IMAGE ROUNDS FILE [options for the server]

The program without Docker is the one from the image, so Docker is the only difference. The questions, and the rule for
what counts as slower, are those of scripts/compare.py. scripts/check_aws.py starts this.
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import compare


def taken_away():
    """Seconds of processor time that AWS gave to others although this machine wanted it."""
    return int(Path("/proc/stat").read_text().split()[8]) / 100


def servers(image, options):
    files = compare.FOLDER / "image"
    files.mkdir(parents=True, exist_ok=True)
    container = subprocess.run(["docker", "create", image], check=True, capture_output=True, text=True).stdout.strip()
    for folder in ("/usr/local/bin", "/usr/local/lib", "/models"):
        subprocess.run(["docker", "cp", "-q", f"{container}:{folder}", files], check=True)
    subprocess.run(["docker", "rm", container], check=True, capture_output=True)
    # Linux also looks in this folder for the version of the library for newer processors, as it does in the image.
    direct = ["env", f"LD_LIBRARY_PATH={files / 'lib'}", str(files / "bin/llm-server"), str(files / Path(compare.MODEL))]
    return {f"{name}, {bits} bits": [*command, "--bits", str(bits), *options] for bits in (8, 4)
            for name, command in {"without Docker": direct, "ours": ["docker", image]}.items()}  # fmt: skip


def main():
    image, rounds, file, *options = sys.argv[1:]
    compare.SERVERS.clear()
    compare.SERVERS.update(servers(image, options))
    results, memory = {name: {} for name in compare.SERVERS}, {name: [] for name in compare.SERVERS}
    began, processor = time.time(), []
    for number in range(int(rounds)):
        for name in list(compare.SERVERS)[:: -1 if number % 2 else 1]:
            start, before = time.time(), taken_away()
            found, used = compare.one_round(name, number)
            processor.append({"server": name, "round": number, "seconds": round(time.time() - start, 2), "taken_away": round(taken_away() - before, 2)})
            memory[name].append(used)
            for workload, users in found.items():
                results[name].setdefault(workload, []).append(users)
            print(f"{time.time() - began:.0f} s, round {number + 1}: {name}", file=sys.stderr, flush=True)
    cpu = re.search(r"model name\s+: (.*)", Path("/proc/cpuinfo").read_text())[1]
    # The image's whole name holds the AWS account's number, which is nobody else's business.
    commands = {name: ["IMAGE" if part == image else part for part in command] for name, command in compare.SERVERS.items()}
    Path(file).write_text(json.dumps({"cpu": cpu, "commands": commands, "processor": processor,
                                      "files_have_the_original_weights": {}, "memory": memory, "memory_long_answers": {}, "runs": results}) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
