#!/usr/bin/env python3
"""Compare the release build with Hugging Face on the real model. Exits 1 if a target is missed.

The answers are compared with 32-bit weights, because Hugging Face has no version of its own that rounds like ours.
With 8 or 4 bits, a text has to stay almost as likely, and as likely as in a separate version of the format. Needs
models/reference, which export_reference.py writes.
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
MAX_PERPLEXITY = {"8": 1.01, "4": 1.14}  # With this many bits, divided by the one with 32-bit weights.
MAX_LIKELIHOOD_ERROR = 1e-3  # For any token of the text with 32-bit weights, next to Hugging Face.
# With rounded weights, our difference from the reference divided by the reference's own after a tiny change.
MAX_LIKELIHOOD_RATIO = 1.2
# The average of the same differences with their signs. Those from rounding cancel out, so this shows a format that is
# better or worse than it should be: it's 0.0033 with 32-bit weights and 0.0027 if the inputs aren't rounded.
MAX_LIKELIHOOD_DRIFT = 0.0015
MIN_KERNEL_RATIO = 3  # How much longer the plain kernel has to take, or it wasn't used. It takes 8 times as long.
MAX_WEIGHTS_MEMORY = {"8": 0.7e9, "4": 0.5e9}  # For the whole program with rounded weights, on short prompts.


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


def compare_kernels(cases, folder, bits):
    """The plain version and the SIMD one have to give the same scores with rounded weights, to the last bit."""
    prompts = [case["prompt"] for case in cases if len(case["prompt"]) < 100]
    answers, times = {}, {}
    for kernel in ("scalar", "avx512"):
        (folder / kernel).mkdir()
        tokens, times[kernel], memory = generate(prompts, 8, "--bits", bits, "--kernel", kernel, "--scores", f"{folder / kernel}/")
        answers[kernel] = tokens, [(folder / kernel / str(n)).read_bytes() for n in range(len(prompts))]
    size = sum(len(scores) for scores in answers["avx512"][1]) // 4
    return [(answers["scalar"] == answers["avx512"] and size > 5_000_000,
             f"{bits} bits: {size:,} scores for {len(prompts)} prompts are the same with the plain kernel"),
            (times["scalar"] > MIN_KERNEL_RATIO * times["avx512"],
             f"{bits} bits: the plain kernel took {times['scalar']:.1f} s instead of {times['avx512']:.1f}"),
            (memory < MAX_WEIGHTS_MEMORY[bits], f"{bits} bits: peak memory {memory / 1e9:.2f} GB on short prompts")]  # fmt: skip


def compare_text():
    """Returns whether the program finds a text as likely as Hugging Face does, and how much rounded weights cost."""
    reference = json.loads((REFERENCE / "text.json").read_text())
    text = "".join(" ".join(map(str, piece)) + "\n" for piece in reference["tokens"])
    ours, theirs = {}, {name: np.array(values) for name, values in reference.items() if name != "tokens"}
    for bits in ("32", "8", "4"):
        result = subprocess.run([ROOT / "build/release/llm", MODEL, "likelihood", "--bits", bits], input=text,
                                capture_output=True, text=True, check=True)  # fmt: skip
        lines = np.array([[float(value) for value in line.split()] for line in result.stdout.splitlines()])
        ours[bits] = lines[:, -theirs[bits].shape[1] :]  # Like llama.cpp, only the second half counts.
        assert ours[bits].shape == theirs[bits].shape
    perplexity = {name: float(np.exp(-values.mean())) for name, values in ours.items()}
    worst = float(np.abs(ours["32"] - theirs["32"]).max())
    results = [(worst < MAX_LIKELIHOOD_ERROR,
                f"32 bits: each of {ours['32'].size:,} tokens is as likely as for Hugging Face, up to {worst:.1e}")]
    for bits, most in MAX_PERPLEXITY.items():
        change = perplexity[bits] / perplexity["32"]
        ratio = float(np.abs(ours[bits] - theirs[bits]).mean() / np.abs(theirs[f"{bits} nudged"] - theirs[bits]).mean())
        drift = float((ours[bits] - theirs[bits]).mean())
        results += [(change < most, f"{bits} bits: perplexity {perplexity[bits]:.3f} instead of {perplexity['32']:.3f}, "
                                    f"{100 * (change - 1):+.2f}%"),
                    (0 < ratio < MAX_LIKELIHOOD_RATIO,
                     f"{bits} bits: differs from the reference {ratio:.2f}x as much as that does from itself"),
                    (abs(drift) < MAX_LIKELIHOOD_DRIFT,
                     f"{bits} bits: the average token is only {drift:+.5f} from the reference")]  # fmt: skip
    return results


def cache_ratios(folder):
    """Runs prompts of growing length on a model with tiny weights and a large cache, in every format.

    On the real model, loading needs more memory than the cache of any prompt we test, which hides it.
    """
    # The cache has the same shape as in the real model: 24 KiB for each token with 32 bits, and 12 with 16.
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
    ratios = {}
    for bits, size_of_number in {"32": 4, "8": 2, "4": 2}.items():
        base = generate([[1]], 2, "--bits", bits, model=folder)[2]
        peak = generate([[1] * length for length in lengths], 2, "--bits", bits, model=folder)[2]
        ratios[bits] = (peak - base) / (lengths[-1] * layers * 2 * hidden * size_of_number)
    return ratios


def main():
    cases = json.loads((REFERENCE / "cases.json").read_text())
    exact = np.load(REFERENCE / "logits.npy", mmap_mode="r")
    prompts, count = [case["prompt"] for case in cases], len(cases[0]["greedy"])

    ok = max(map(len, prompts)) + count == LONGEST
    if not ok:
        print("FAIL  no prompt is as long as the server allows: run export_reference.py real again")
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as folder:
        # The same run gives the answers and the memory, so neither can be measured on an easier case.
        answers, seconds, memory = generate(prompts, count, "--bits", "32", "--scores", f"{folder}/")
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
        ratios = cache_ratios(Path(folder))
    for bits, ratio in ratios.items():
        good = MIN_CACHE_RATIO < ratio < MAX_CACHE_RATIO
        ok &= good
        print(f"{'pass' if good else 'FAIL'}  {bits} bits: long prompts in a row use {ratio:.2f}x the memory that the longest one needs")
    results = []
    for bits in MAX_WEIGHTS_MEMORY:
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as folder:
            results += compare_kernels(cases, Path(folder), bits)
    for good, detail in results + compare_text():
        ok &= good
        print(f"{'pass' if good else 'FAIL'}  {detail}")
    print(f"{len(cases)} prompts in {seconds:.0f}s")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
