#!/usr/bin/env python3
"""Measure tokens/s and the time to the first token, and save the raw results.

  scripts/benchmark.py          about 6 minutes; needs a clean git state
  scripts/benchmark.py --trial  prints without saving, for uncommitted code or a busy machine

Versions take turns, so if the laptop slows down it affects all of them. Before a real run, plug the
laptop in, choose a performance power mode and close other programs.
"""

import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRAM, MODEL = "build/release/llm", "models/qwen2.5-0.5b-instruct"
RUNS, MORE = 5, 16  # Measured runs of each version, after one warm-up, and tokens after the first.
SHORT, LONG = 129, 1030
# Seconds, then tokens/s, on the long prompt with everything switched on.
TARGETS = {"all of it, long prompt": (5.0, 16), "8 bits, long prompt": (5.0, 60),
           "4 bits, long prompt": (1.0, 80)}  # fmt: skip
# "plain" is ordinary C++. The compiler still turns parts of it into vector instructions.
VERSIONS = {
    "plain, token by token": (SHORT, ["--bits", "32", "--threads", "1", "--kernel", "scalar", "--block", "1"]),
    "plain, blocks": (SHORT, ["--bits", "32", "--threads", "1", "--kernel", "scalar"]),
    "AVX-512, blocks": (SHORT, ["--bits", "32", "--threads", "1", "--kernel", "avx512"]),
    "AVX-512, blocks, 16 threads": (SHORT, ["--bits", "32", "--threads", "16", "--kernel", "avx512"]),
    "all of it, long prompt": (LONG, ["--bits", "32", "--threads", "16", "--kernel", "avx512"]),
    "8 bits, plain, 16 threads": (SHORT, ["--bits", "8", "--threads", "16", "--kernel", "scalar"]),
    "8 bits, 16 threads": (SHORT, ["--bits", "8", "--threads", "16", "--kernel", "avx512"]),
    "8 bits, long prompt": (LONG, ["--bits", "8", "--threads", "16", "--kernel", "avx512"]),
    "4 bits, plain, 16 threads": (SHORT, ["--bits", "4", "--threads", "16", "--kernel", "scalar"]),
    "4 bits, 16 threads": (SHORT, ["--bits", "4", "--threads", "16", "--kernel", "avx512"]),
    "4 bits, long prompt": (LONG, ["--bits", "4", "--threads", "16", "--kernel", "avx512"]),
}


def output(*command):
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return ""


def run(prompt_tokens, options):
    prompt = " ".join(str(100 + n * 37 % 5000) for n in range(prompt_tokens))
    command = [PROGRAM, MODEL, str(MORE + 1), "--stats", *options]
    result = subprocess.run(command, cwd=ROOT, input=prompt, capture_output=True, text=True, check=True)
    values = {name: float(value) for name, value in re.findall(r"(\w+)=(\S+)", result.stderr)}
    return {"command": " ".join(command), **values}


def first_token(run):
    return run["first_token_seconds"]


def later_speed(run):
    """Tokens/s after the first."""
    return (run["tokens"] - 1) / (run["last_token_seconds"] - first_token(run))


def main():
    trial = "--trial" in sys.argv
    power = output("powershell.exe", "-NoProfile", "-Command",
                   "(Get-CimInstance Win32_Battery).BatteryStatus; powercfg /getactivescheme").splitlines()  # fmt: skip
    if not trial and output("git", "status", "--porcelain"):
        sys.exit("commit first, so the results belong to a known version")
    if not trial and power[:1] != ["2"]:
        sys.exit("the laptop is on battery, or Windows didn't say")
    # Build here, so the program is certain to come from the commit in the results.
    for command in (["cmake", "--preset", "release"], ["cmake", "--build", "--preset", "release"]):
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True)

    start, results = time.time(), {name: [] for name in VERSIONS}
    for number in range(RUNS + 1):
        for name, (tokens, options) in VERSIONS.items():
            measured = run(tokens, options)
            if number > 0:  # The first round warms up the caches and is thrown away.
                results[name].append(measured)

    print(f"{'median (lowest to highest)':28} {'prompt tokens/s':>24} {'then tokens/s':>22} {'first token, s':>22}")
    for name, runs in results.items():
        columns = []
        for measure in (lambda r: r["prompt_tokens"] / first_token(r), later_speed, first_token):
            values = [measure(r) for r in runs]
            columns.append(f"{statistics.median(values):.4g} ({min(values):.4g} to {max(values):.4g})")
        print(f"{name:28} {columns[0]:>24} {columns[1]:>22} {columns[2]:>22}")
    met = {}
    for name, (most_seconds, least_speed) in TARGETS.items():
        first, speed = statistics.median(map(first_token, results[name])), statistics.median(map(later_speed, results[name]))
        met[f"{name}: first token on {LONG:,} tokens in {first:.2f} s, target {most_seconds} s"] = first < most_seconds
        met[f"{name}: then {speed:.1f} tokens/s, target {least_speed}"] = speed >= least_speed
    print()
    for text, good in met.items():
        print(f"{'pass' if good else 'FAIL'}  {text}")
    print(f"power: {' '.join(power)}  ({time.time() - start:.0f}s)")
    if not trial:
        commit = output("git", "rev-parse", "HEAD")
        cpu = re.search(r"model name\s+: (.*)", Path("/proc/cpuinfo").read_text())[1]
        path = ROOT / "results" / f"{time.strftime('%Y-%m-%d-%H%M')}-{commit[:7]}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"commit": commit, "cpu": cpu, "power": power, "runs": results}, indent=1) + "\n")
        print(f"saved {path.relative_to(ROOT)}")
    sys.exit(not all(met.values()))


if __name__ == "__main__":
    main()
