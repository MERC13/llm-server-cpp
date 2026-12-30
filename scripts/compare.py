#!/usr/bin/env python3
"""Compare this server with llama.cpp's, on the same model, questions, threads and computer. Saves the raw results.

  scripts/compare.py            speed and memory, about 20 minutes; needs a clean git state
  scripts/compare.py --quality  perplexity of both on the same tokens, and what the weights take; also saved
  scripts/compare.py --trial    one round of the speed test without saving

It gets llama.cpp at a fixed commit and builds it with its own default options, which use everything that this
processor has. llama.cpp's own tools make its model files from the same weights that our server reads. Qwen also offers
such files, but in those, about 1% of the weights in some layers were cut off at a limit, which costs accuracy.
The questions are those of scripts/load_test.py. Every round starts each server anew, in turns and in the opposite
order of the round before, so a computer that gets slower over time is the same for both.
"""

import http.client
import json
import math
import os
import re
import socket
import statistics
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from load_test import ANSWER, FACTS, LONGEST_ANSWER, MEASURES, ROOT, USERS, instructions, name_of, output, run

REPOSITORY, COMMIT = "https://github.com/ggml-org/llama.cpp", "627e27c65c9c6aa9f737683cecba7d93dff4b99b"  # Release b13842.
FOLDER = ROOT / "build/compare"
LLAMA, FILES, PACKAGES = FOLDER / "llama.cpp", {bits: FOLDER / f"gguf/Q{bits}_0.gguf" for bits in (8, 4)}, FOLDER / "python"
TOOLS = ["llama-server", "llama-perplexity", "llama-quantize"]
FLAGS = ["-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"]
MODEL, TEXT = "models/qwen2.5-0.5b-instruct", ROOT / "models/text/wikitext-2-raw-v1.zip"
THREADS, ROUNDS = 16, 5
# Like our server's own limits: 16 requests at a time and 33,024 tokens in memory for all of them together.
# --kv-unified lets requests share the start of their prompts, as ours do. --cache-ram 0 leaves out a second copy of
# old prompts, which ours doesn't have either. --temp 0 always takes the most likely token, the only thing ours can do.
SETTINGS = ["--parallel", "16", "--kv-unified", "--ctx-size", "33024", "--cache-ram", "0", "--temp", "0"]
SERVERS = {f"{name}, {bits} bits": command for bits in (8, 4) for name, command in {
    "ours": ["build/release/llm-server", MODEL, "--bits", str(bits), "--threads", str(THREADS)],
    "llama.cpp": [str(LLAMA / "build/bin/llama-server"), "--model", str(FILES[bits]),
                  "--threads", str(THREADS), *SETTINGS]}.items()}  # fmt: skip
BOOST = "SCHEME_CURRENT SUB_PROCESSOR be337238-0d82-4146-a960-4f3749d470c7"  # Windows' "Processor performance boost mode".
PIECE, PIECES = 512, 150  # Tokens in each piece of the text, and how many pieces from its start.


def build():
    """Both programs, from known versions."""
    for command in (["cmake", "--preset", "release"], ["cmake", "--build", "--preset", "release"]):
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    if not LLAMA.exists():
        LLAMA.mkdir(parents=True)
        for command in (["init", "-q"], ["fetch", "-q", "--depth", "1", REPOSITORY, COMMIT], ["checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(["git", *command], cwd=LLAMA, check=True)
    if output("git", "-C", str(LLAMA), "rev-parse", "HEAD") != COMMIT or output("git", "-C", str(LLAMA), "status", "--porcelain"):
        sys.exit(f"{LLAMA} isn't the unchanged commit {COMMIT[:7]}. Delete it and run this again.")
    for command in (["-B", "build", "-G", "Ninja", *FLAGS], ["--build", "build", "--target", *TOOLS, "--parallel", "4"]):
        subprocess.run(["cmake", *command], cwd=LLAMA, check=True, capture_output=True)
    if not all(path.exists() for path in FILES.values()):
        # The converter wants a package that the project itself doesn't need, so it stays in the build folder.
        subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, "--no-deps", "--target", PACKAGES, "sentencepiece==0.2.3"], check=True)
        original = FILES[8].parent / "original.gguf"
        original.parent.mkdir(exist_ok=True)
        subprocess.run([sys.executable, "-B", "convert_hf_to_gguf.py", ROOT / MODEL, "--outtype", "bf16", "--outfile", original], cwd=LLAMA,
                       check=True, capture_output=True, env=os.environ | {"PYTHONPATH": f"gguf-py:{PACKAGES}"})  # fmt: skip
        for bits, path in FILES.items():
            subprocess.run([LLAMA / "build/bin/llama-quantize", original, path, f"Q{bits}_0"], check=True, capture_output=True)


def request(port, method, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    connection.request(method, path, body and json.dumps(body))
    response = connection.getresponse()
    return response.status, response.read()


class Running:
    """One of the servers, ready for requests."""

    def __init__(self, name):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            self.port = free.getsockname()[1]
        self.log = FOLDER / f"{name.replace(', ', '-').replace(' ', '-')}.log"
        with self.log.open("w") as log:
            self.process = subprocess.Popen([*SERVERS[name], "--port", str(self.port)], cwd=ROOT, stdout=log, stderr=log)
        for _ in range(600):
            if self.process.poll() is not None:
                sys.exit(f"{name} ended while starting, see {self.log}")
            try:
                if request(self.port, "GET", "/health")[0] != 503:  # llama.cpp's says 503 while loading.
                    return
            except OSError:
                pass
            time.sleep(0.1)
        self.stop()
        sys.exit(f"{name} doesn't answer")

    def memory(self):
        """The most it ever used, and how much of what it uses now is its own and not a file's."""
        status = Path(f"/proc/{self.process.pid}/status").read_text()
        return {name: int(re.search(rf"{key}:\s+(\d+)", status)[1]) * 1024 for name, key in (("peak", "VmHWM"), ("own", "RssAnon"))}

    def stop(self):
        self.process.terminate()
        self.process.wait(60)


def one_round(name, number):
    server = Running(name)
    try:
        run(server.port, "You are a helpful assistant.", USERS[-1], 8)  # A warm-up, for the program and the processor.
        run(server.port, instructions(0), 1, 8)
        found = {}
        for users in USERS:
            system = instructions(100 * USERS.index(users) + number + 1)
            found[name_of("chat", users)] = run(server.port, "You are a helpful assistant.", users)
            found[name_of("new agents", users)] = run(server.port, system, users)
            found[name_of("known agents", users)] = run(server.port, system, users, question=FACTS)
        memory = server.memory()
    finally:
        server.stop()
    if name.startswith("llama.cpp") and "prompt sharing between slots is enabled" not in server.log.read_text():
        sys.exit("llama.cpp didn't share prompts, so this wouldn't be a fair comparison")
    return found, memory


def most_memory(name):
    """16 agents with long answers fill the cache. Ours only takes memory for it then, llama.cpp when it starts."""
    server = Running(name)
    try:
        users = run(server.port, instructions(0), USERS[-1], LONGEST_ANSWER)
        return server.memory() | {"tokens": sum(user["prompt_tokens"] + user["completion_tokens"] for user in users)}
    finally:
        server.stop()


def speed(trial):
    results, memory = {name: {} for name in SERVERS}, {name: [] for name in SERVERS}
    for number in range(1 if trial else ROUNDS):
        for name in list(SERVERS)[:: -1 if number % 2 else 1]:
            found, used = one_round(name, number)
            memory[name].append(used)
            for workload, users in found.items():
                results[name].setdefault(workload, []).append(users)
            print(f"{time.strftime('%T')} round {number + 1}: {name}", flush=True)
    most = {} if trial else {name: most_memory(name) for name in SERVERS}

    # The same questions have to be the same tokens, and every answer has to be equally long.
    prompts = {name: [user["prompt_tokens"] for runs in found.values() for one in runs for user in one] for name, found in results.items()}
    lengths = {user["completion_tokens"] for found in results.values() for runs in found.values() for one in runs for user in one}
    for workload in results["ours, 8 bits"]:
        print(f"\n{workload:22}" + "".join(f"{column:>30}" for column in [*MEASURES, "between tokens, ms: p50", "p99", "tokens known"]))
        for name, found in results.items():
            runs, columns = found[workload], []
            for function in MEASURES.values():
                values = [function(one) for one in runs]
                columns.append(f"{statistics.median(values):.4g} ({min(values):.4g} to {max(values):.4g})")
            pauses = [1000 * (b - a) for one in runs for user in one for a, b in zip(user["times"], user["times"][1:])]
            known = [user["prompt_tokens_details"]["cached_tokens"] for one in runs for user in one]
            columns += [*(f"{np.percentile(pauses, percent):.1f}" for percent in (50, 99)), f"{min(known)} to {max(known)}"]
            print(f"  {name:20}" + "".join(f"{column:>30}" for column in columns))
    print()
    for name, used in memory.items():
        long = f", {most[name]['peak'] / 1e9:.2f} with {USERS[-1]} long answers" if most else ""
        print(f"{name}: at most {max(m['peak'] for m in used) / 1e9:.2f} GB of memory{long}")
    checks = {"both servers got the same number of tokens for every question": len({tuple(p) for p in prompts.values()}) == 1,
              f"every answer has {ANSWER} tokens": lengths == {ANSWER}}  # fmt: skip
    return {"memory": memory, "memory_long_answers": most, "runs": results}, checks


FORMATS = {0: ("32-bit", 1, 4), 2: ("Q4_0", 32, 18), 8: ("Q8_0", 32, 34)}  # Numbers in a block, and its bytes.
NAMES = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
         "ffn_down": "mlp.down_proj", "ffn_up": "mlp.up_proj", "ffn_gate": "mlp.gate_proj", "attn_norm": "input_layernorm",
         "ffn_norm": "post_attention_layernorm"}  # fmt: skip


def gguf(path):
    """The format and the bytes of everything in one of llama.cpp's files, under the names of the original."""
    simple = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with path.open("rb") as file:

        def read(form):
            return struct.unpack("<" + form, file.read(struct.calcsize("<" + form)))[0]

        def text():
            return file.read(read("Q")).decode()

        def skip(kind):
            if kind == 8:
                text()
            elif kind == 9:
                kind, count = read("I"), read("Q")
                for _ in range(count):
                    skip(kind)
            else:
                read(simple[kind])

        assert file.read(4) == b"GGUF" and read("I") == 3
        count, pairs = read("Q"), read("Q")
        for _ in range(pairs):
            text()
            skip(read("I"))
        entries = [(text(), math.prod([read("Q") for _ in range(read("I"))]), FORMATS[read("I")], read("Q")) for _ in range(count)]
        start = (file.tell() + 31) // 32 * 32
    data, found = np.memmap(path, mode="r"), {}
    for name, size, (kind, block, width), offset in entries:
        _, *layer, part, end = ("", *name.split(".")) if name.startswith("blk") else ("", "", name, "")
        name = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight"}.get(
            name, f"model.layers.{layer[-1]}.{NAMES.get(part)}.{end}")  # fmt: skip
        found[name] = kind, size, data[start + offset :][: size // block * width]
    return found


def same_weights(file):
    """Whether everything in the file is the original, rounded. Also returns the largest difference in steps for each format.

    Rounding is off by half a step at most. The step itself is rounded to 16 bits, and that error counts once for each
    step of the number, so up to 127 times with 8 bits. With 4 bits there is no +8, so what needs it is off by one step.
    """
    path = ROOT / MODEL / "model.safetensors"
    with path.open("rb") as original:
        size = struct.unpack("<Q", original.read(8))[0]
        header = json.loads(original.read(size))
    header.pop("__metadata__", None)
    data, worst, good = np.memmap(path, mode="r")[8 + size :], {}, True
    if file.keys() != header.keys():
        return False, worst
    for name, (kind, _, stored) in file.items():
        begin, end = header[name]["data_offsets"]
        assert header[name]["dtype"] == "BF16"
        weights = (data[begin:end].view("<u2").astype(np.uint32) << 16).view(np.float32)
        if kind == "32-bit":
            values, step, allowed = stored.view("<f4"), 1, 0
        else:
            blocks = stored.reshape(-1, 34 if kind == "Q8_0" else 18)
            step = np.abs(half := blocks[:, :2].copy().view("<f2")).astype(np.float32)
            most, largest = (0.5, 127) if kind == "Q8_0" else (1, 8)
            allowed = most * step + largest * np.abs(np.spacing(half)).astype(np.float32) / 2
            numbers = blocks[:, 2:]
            numbers = numbers.view(np.int8) if kind == "Q8_0" else np.concatenate([numbers & 15, numbers >> 4], 1).astype(np.int8) - 8
            values, weights = numbers * half.astype(np.float32), weights.reshape(-1, 32)
        difference = np.abs(values - weights).max(-1, keepdims=True)
        good &= bool((difference <= allowed * 1.001).all())
        worst[kind] = max(worst.get(kind, 0), round(float((difference / np.maximum(step, 1e-30)).max()), 3))
    return good, worst


def likelihoods(pieces, bits):
    """How likely our program finds each token in the second half of the pieces. llama.cpp counts only those too."""
    lines = subprocess.run(["build/release/llm", MODEL, "likelihood", "--bits", str(bits), "--threads", str(THREADS)], cwd=ROOT, check=True,
                           input="".join(" ".join(map(str, piece)) + "\n" for piece in pieces), capture_output=True, text=True).stdout  # fmt: skip
    values = np.array([[float(value) for value in line.split()] for line in lines.splitlines()])
    assert values.shape[0] == len(pieces) and values.shape[1] >= PIECE - 1
    return values[:, -(PIECE // 2 - 1) :]


def quality():
    with zipfile.ZipFile(TEXT) as archive:
        text = archive.read("wikitext-2-raw/wiki.test.raw").decode()
    raw = FOLDER / "wiki.test.raw"
    raw.write_text(text)
    # Both programs have to score the same tokens.
    from tokenizers import Tokenizer

    tokens = Tokenizer.from_file(str(ROOT / MODEL / "tokenizer.json")).encode(text, add_special_tokens=False).ids
    server = Running("llama.cpp, 4 bits")
    try:
        status, answer = request(server.port, "POST", "/tokenize", {"content": text})
        same = status == 200 and json.loads(answer)["tokens"] == tokens
    finally:
        server.stop()
    pieces = [tokens[start : start + PIECE] for start in range(0, PIECE * PIECES, PIECE)]
    found = {"tokens_scored": PIECES * (PIECE // 2 - 1), "perplexity": {}, "bytes": {}}
    for bits in (32, 8, 4):
        found["perplexity"][f"ours, {bits} bits"] = float(np.exp(-likelihoods(pieces, bits).mean()))
    checks = {f"both programs split the text into the same {len(tokens):,} tokens": same}
    for bits, path in FILES.items():
        said = subprocess.run([LLAMA / "build/bin/llama-perplexity", "--model", path, "--file", raw, "--ctx-size", str(PIECE),
                               "--chunks", str(PIECES), "--threads", str(THREADS)], capture_output=True, text=True, check=True)  # fmt: skip
        found["perplexity"][f"llama.cpp, {bits} bits"] = float(re.search(r"Final estimate: PPL = ([\d.]+)", said.stdout + said.stderr)[1])
        file = gguf(path)
        good, worst = same_weights(file)
        checks[f"{path.name} holds the original weights, only rounded, up to {worst} steps away"] = good
        found["bytes"][f"llama.cpp, {bits} bits"] = sum(stored.size for _, _, stored in file.values())
        # Ours: one 32-bit scale for every 32 numbers. The table of words always has 8 bits, and vectors have 32.
        weights, vectors = (sum(size for kind, size, _ in file.values() if kinds in (None, kind)) for kinds in (None, "32-bit"))
        table = file["model.embed_tokens.weight"][1]
        found["bytes"][f"ours, {bits} bits"] = round(((weights - table - vectors) * (bits + 1) + table * 9) / 8 + vectors * 4)
    found["bytes"]["ours, 32 bits"], found["weights"] = weights * 4, weights
    print(f"perplexity on {found['tokens_scored']:,} tokens, and bits for each of the {weights / 1e6:.0f} million weights")
    for name, value in found["perplexity"].items():
        size = found["bytes"][name]
        print(f"  {name:20} {value:8.3f}  {100 * (value / found['perplexity']['ours, 32 bits'] - 1):+6.2f}%   {8 * size / weights:5.2f} bits, {size / 1e6:.0f} MB")
    return found, checks


def main():
    trial, kind = "--trial" in sys.argv, "quality" if "--quality" in sys.argv else "speed"
    power = output("powershell.exe", "-NoProfile", "-Command",
                   "(Get-CimInstance Win32_Battery).BatteryStatus; powercfg /getactivescheme").splitlines()  # fmt: skip
    # Whether the processor may go above its base clock: 0 means that it may not.
    boost = re.search(r"AC Power Setting Index: 0x(\w+)", output("powershell.exe", "-NoProfile", "-Command", f"powercfg /qh {BOOST}"))
    if not trial and output("git", "status", "--porcelain"):
        sys.exit("commit first, so the results belong to a known version")
    if not trial and power[:1] != ["2"]:
        sys.exit("the laptop is on battery, or Windows didn't say")
    build()
    began = time.time()
    found, checks = quality() if kind == "quality" else speed(trial)
    print()
    for text, good in checks.items():
        print(f"{'pass' if good else 'FAIL'}  {text}")
    print(f"power: {' '.join(power)}, boost mode {boost and int(boost[1], 16)}  ({time.time() - began:.0f}s)")
    if not trial and all(checks.values()):
        commit = output("git", "rev-parse", "HEAD")
        cpu = re.search(r"model name\s+: (.*)", Path("/proc/cpuinfo").read_text())[1]
        path = ROOT / "results" / f"{time.strftime('%Y-%m-%d-%H%M')}-compare-{kind}-{commit[:7]}.json"
        path.write_text(json.dumps({"commit": commit, "llama.cpp": {"commit": COMMIT, "flags": FLAGS}, "commands": SERVERS, "cpu": cpu,
                                    "power": power, "boost_mode": boost and int(boost[1], 16),
                                    **found}) + "\n")  # fmt: skip
        print(f"saved {path.relative_to(ROOT)}")
    sys.exit(not all(checks.values()))


if __name__ == "__main__":
    main()
