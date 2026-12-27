#!/usr/bin/env python3
"""Compare the release build with Hugging Face on the real model. Exits 1 if a target is missed.

Needs models/reference, which export_reference.py writes.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/qwen2.5-0.5b-instruct"
REFERENCE = ROOT / "models/reference"
MAX_ERROR_RATIO = 2.0  # Our error divided by the error of Hugging Face's own 32-bit run.
MAX_MEMORY = 3e9


def generate(prompts, count, *extra):
    """Runs the program on all prompts at once. Returns its answers, seconds and peak memory."""
    text = "".join(" ".join(map(str, prompt)) + "\n" for prompt in prompts)
    with tempfile.TemporaryFile("w+") as stdin, tempfile.TemporaryFile("w+") as stdout:
        stdin.write(text)
        stdin.seek(0)
        start = time.time()
        command = [str(ROOT / "build/release/llm"), str(MODEL), str(count), *map(str, extra)]
        process = subprocess.Popen(command, stdin=stdin, stdout=stdout)
        _, status, usage = os.wait4(process.pid, 0)
        seconds = time.time() - start
        if status:
            sys.exit("the program failed")
        stdout.seek(0)
        answers = [[int(token) for token in line.split()] for line in stdout]
    return answers, seconds, usage.ru_maxrss * 1024


def main():
    cases = json.loads((REFERENCE / "cases.json").read_text())
    exact = np.load(REFERENCE / "logits.npy", mmap_mode="r")
    prompts, count = [case["prompt"] for case in cases], len(cases[0]["greedy"])

    ok = True
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as folder:
        path = Path(folder) / "logits.bin"
        answers, seconds, _ = generate(prompts, count, path)
        logits = np.memmap(path, dtype="<f4", mode="r", shape=exact.shape)
        for case, answer, ours, truth in zip(cases, answers, logits, exact):
            same = answer == case["greedy"]
            # After a different token the two runs score different text, so an error means nothing.
            error = float(np.abs(ours - truth).max()) if same else float("inf")
            ratio = error / case["error_32bit"]
            good = same and ratio <= MAX_ERROR_RATIO
            ok &= good
            print(f"{'pass' if good else 'FAIL'}  {case['name']:10} {'same' if same else 'DIFFERENT'} "
                  f"{count} tokens, error {error:.1e}, {ratio:.2f}x Hugging Face's")  # fmt: skip
    # Measured without saving logits, which would add their own memory.
    answers, _, memory = generate(prompts, 1)
    good = memory < MAX_MEMORY and [a[0] for a in answers] == [c["greedy"][0] for c in cases]
    ok &= good
    print(f"{'pass' if good else 'FAIL'}  peak memory {memory / 1e9:.2f} GB")
    print(f"{len(cases)} prompts at once in {seconds:.0f}s")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
