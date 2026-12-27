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
    """Runs the program on all prompts in turn. Returns its answers, seconds and peak memory."""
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

    ok = max(map(len, prompts)) > 1000
    if not ok:
        print("FAIL  no prompt is long enough to need many blocks: run export_reference.py real again")
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as folder:
        # The same run gives the answers and the memory, so neither can be measured on an easier case.
        answers, seconds, memory = generate(prompts, count, "--scores", f"{folder}/")
        for n, (case, answer, truth) in enumerate(zip(cases, answers, exact, strict=True)):
            ours = np.fromfile(f"{folder}/{n}", dtype="<f4").reshape(truth.shape)
            same = answer == case["greedy"]
            # After a different token the two runs score different text, so an error means nothing.
            error = float(np.abs(ours - truth).max()) if same else float("inf")
            ratio = error / case["error_32bit"]
            good = same and ratio <= MAX_ERROR_RATIO
            ok &= good
            print(f"{'pass' if good else 'FAIL'}  {case['name']:10} {'same' if same else 'DIFFERENT'} "
                  f"{count} tokens, error {error:.1e}, {ratio:.2f}x Hugging Face's")  # fmt: skip
    good = memory < MAX_MEMORY
    ok &= good
    print(f"{'pass' if good else 'FAIL'}  peak memory {memory / 1e9:.2f} GB")
    print(f"{len(cases)} prompts in {seconds:.0f}s")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
