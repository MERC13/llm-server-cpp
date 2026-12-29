#!/usr/bin/env python3
"""Compare the release build with Hugging Face on the real model. Exits 1 if a target is missed.

Needs models/reference, which export_reference.py writes.
"""

import json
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
LONGEST = 8256  # Tokens that one request to the server can have by default, with its answer.
# Memory for the longest prompt divided by what its keys and values need. A lower ratio is impossible,
# so it means that the measurement is broken.
MIN_CACHE_RATIO, MAX_CACHE_RATIO = 0.95, 1.1


def generate(prompts, count, *extra, model=MODEL):
    """Runs the program on all prompts in turn. Returns its answers, seconds and peak memory."""
    text = "".join(" ".join(map(str, prompt)) + "\n" for prompt in prompts)
    with tempfile.NamedTemporaryFile("r") as report:
        # Linux counts the memory of whatever started a program as part of its peak. This script is
        # large, so let the small `time` program start it.
        command = ["/usr/bin/time", "-f", "%M", "-o", report.name, str(ROOT / "build/release/llm"),
                   str(model), str(count), *map(str, extra)]  # fmt: skip
        start = time.time()
        result = subprocess.run(command, input=text, stdout=subprocess.PIPE, text=True)
        seconds = time.time() - start
        if result.returncode:
            sys.exit("the program failed")
        memory = int(report.read()) * 1024
    answers = [[int(token) for token in line.split()] for line in result.stdout.splitlines()]
    return answers, seconds, memory


def cache_ratio(folder):
    """Runs prompts of growing length on a model with tiny weights and a large cache.

    On the real model, loading needs more memory than the cache of any prompt we test, which hides it.
    """
    # The cache has the same shape as in the real model: 24 KiB for each token.
    layers, heads, size, vocabulary, mlp = 24, 2, 64, 8, 4
    hidden = heads * size
    shapes = {"model.embed_tokens.weight": [vocabulary, hidden], "model.norm.weight": [hidden]}
    for n in range(layers):
        for name, shape in {
            "input_layernorm.weight": [hidden], "post_attention_layernorm.weight": [hidden],
            "self_attn.q_proj.weight": [hidden, hidden], "self_attn.q_proj.bias": [hidden],
            "self_attn.k_proj.weight": [hidden, hidden], "self_attn.k_proj.bias": [hidden],
            "self_attn.v_proj.weight": [hidden, hidden], "self_attn.v_proj.bias": [hidden],
            "self_attn.o_proj.weight": [hidden, hidden], "mlp.gate_proj.weight": [mlp, hidden],
            "mlp.up_proj.weight": [mlp, hidden], "mlp.down_proj.weight": [hidden, mlp],
        }.items():  # fmt: skip
            shapes[f"model.layers.{n}.{name}"] = shape
    header, end = {}, 0
    for name, shape in shapes.items():
        start, end = end, end + 2 * int(np.prod(shape))
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}
    text = json.dumps(header).encode()
    weights = np.full(end // 2, 0x3A00, dtype="<u2")  # Every weight is about 0.0005.
    (folder / "model.safetensors").write_bytes(len(text).to_bytes(8, "little") + text + weights.tobytes())
    config = json.loads((MODEL / "config.json").read_text())
    config |= {"hidden_size": hidden, "intermediate_size": mlp, "num_attention_heads": heads,
               "num_hidden_layers": layers, "num_key_value_heads": heads, "vocab_size": vocabulary}  # fmt: skip
    (folder / "config.json").write_text(json.dumps(config))

    lengths = [3000, 4000, 5000]  # Two tokens for each, because the cache grows with the second.
    base = generate([[1]], 2, model=folder)[2]
    peak = generate([[1] * length for length in lengths], 2, model=folder)[2]
    return (peak - base) / (lengths[-1] * layers * 2 * hidden * 4)


def main():
    cases = json.loads((REFERENCE / "cases.json").read_text())
    exact = np.load(REFERENCE / "logits.npy", mmap_mode="r")
    prompts, count = [case["prompt"] for case in cases], len(cases[0]["greedy"])

    ok = max(map(len, prompts)) + count == LONGEST
    if not ok:
        print("FAIL  no prompt is as long as the server allows: run export_reference.py real again")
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
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as folder:
        ratio = cache_ratio(Path(folder))
    good = MIN_CACHE_RATIO < ratio < MAX_CACHE_RATIO
    ok &= good
    print(f"{'pass' if good else 'FAIL'}  long prompts in a row use {ratio:.2f}x the memory that the longest one needs")
    print(f"{len(cases)} prompts in {seconds:.0f}s")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
