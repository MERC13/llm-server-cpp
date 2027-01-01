#!/usr/bin/env python3
"""Compare this server with llama.cpp's, on the same model, questions, threads and computer. Saves the raw results.

  scripts/compare.py              speed and memory, about 30 minutes; needs a clean git state
  scripts/compare.py --quality    perplexity of both on the same tokens, and what the weights take; also saved
  scripts/compare.py --trial      one round of the speed test without saving
  scripts/compare.py --before C   the speed test with our own server at commit C instead of llama.cpp, about 20 minutes
  scripts/compare.py --docker     the speed test with our Docker image next to the same server without Docker
  scripts/compare.py --show FILE  the table of a saved speed test, and every gap over 20%, 3% to an older version, or 5% in Docker

It gets llama.cpp at a fixed commit and builds it with its own default options, which use everything that this
processor has. llama.cpp's own tools make its model files from the same weights that our server reads. Qwen also offers
such files, but in those, about 1% of the weights in some layers were cut off at a limit, which costs accuracy.
The questions are those of scripts/load_test.py. Every round starts each server anew, in turns and in the opposite
order of the round before, so a computer that gets slower over time is the same for both.
"""

import http.client
import io
import json
import math
import os
import re
import socket
import statistics
import struct
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
from container import IMAGE, build_image, start_container
from load_test import ANSWER, FACTS, LONGEST_ANSWER, MEASURES, ROOT, USERS, about, instructions, name_of, output, run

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
# --load-mode none saves it up to 200 MB: otherwise it keeps the file in memory next to a rearranged copy.
SETTINGS = ["--parallel", "16", "--kv-unified", "--ctx-size", "33024", "--cache-ram", "0", "--temp", "0", "--load-mode", "none"]
SERVERS = {f"{name}, {bits} bits": command for bits in (8, 4) for name, command in {
    "ours": ["build/release/llm-server", MODEL, "--bits", str(bits), "--threads", str(THREADS)],
    "llama.cpp": [str(LLAMA / "build/bin/llama-server"), "--model", str(FILES[bits]),
                  "--threads", str(THREADS), *SETTINGS]}.items()}  # fmt: skip
# llama.cpp can use another number of threads for prompts. With two for each core it reads them faster. Ours has one
# setting for both, so this isn't the same number of threads any more, and it's shown on its own.
MORE = ", 32 threads for prompts"
SERVERS |= {name + MORE: [*command, "--threads-batch", "32"] for name, command in SERVERS.items() if name.startswith("llama.cpp")}
AGAIN = "same chats again"
LONG = "Count from 1 to 2000 for a game about {}. Write only the numbers, separated by spaces."  # Nobody ends early.
BOOST = "SCHEME_CURRENT SUB_PROCESSOR be337238-0d82-4146-a960-4f3749d470c7"  # Windows' "Processor performance boost mode".
EARLY = 1000  # One in so many answers may be shorter, because llama.cpp's answers aren't the same in every round.
GAPS = {"llama.cpp": 1.2, "before": 1.03, "without Docker": 1.05}  # Which differences to list, for each server that ours is compared with.
TOO_SHORT = 0.005  # Seconds. First tokens that are this close vary by more than GAPS from run to run, and nobody notices.
PIECE, PIECES = 512, 150  # Tokens in each piece of the text, and how many pieces from its start.


def build_ours(folder):
    for command in (["cmake", "--preset", "release"], ["cmake", "--build", "--preset", "release"]):
        subprocess.run(command, cwd=folder, check=True, capture_output=True)


def find_before(name):
    """The commit with this name, if its server isn't the same as the one here."""
    commit = output("git", "rev-parse", "--verify", "--quiet", f"{name}^{{commit}}")
    if not commit:
        sys.exit(f"there is no commit {name}")
    if not output("git", "diff", "--name-only", commit, "HEAD", "--", "src", "CMakeLists.txt", "CMakePresets.json"):
        sys.exit(f"the server is the same as at {name}")
    return commit


def unpack(commit, folder):
    """Puts the files of a commit there. If they are there already, checks that nobody changed them."""
    archive = subprocess.run(["git", "archive", commit], cwd=ROOT, check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        if not folder.exists():
            folder.mkdir(parents=True)
            files.extractall(folder, filter="data")
        original = {member.name: files.extractfile(member).read() for member in files if member.isfile()}
    found = {str(path.relative_to(folder)) for path in (folder / "src").rglob("*") if path.is_file()}
    if found != {name for name in original if name.startswith("src/")} or any((folder / name).read_bytes() != data for name, data in original.items()):
        sys.exit(f"{folder} isn't the unchanged commit {commit[:7]}. Delete it and run this again.")


def build_before(commit):
    """Our server as it is now and as it was. From here on, the old one takes the place of llama.cpp."""
    folder = FOLDER / f"before-{commit[:7]}"
    unpack(commit, folder)
    build_ours(ROOT)
    build_ours(folder)
    ours = {name: command for name, command in SERVERS.items() if name.startswith("ours")}
    SERVERS.clear()
    for name, command in ours.items():
        SERVERS[name.replace("ours", "before")] = [str(folder / command[0]), *command[1:]]
        SERVERS[name] = command


def build_docker():
    """Our server in its Docker image, and next to it the same server without Docker, in the place of llama.cpp."""
    build_ours(ROOT)
    image = build_image()
    ours = {name: command for name, command in SERVERS.items() if name.startswith("ours")}
    SERVERS.clear()
    for name, command in ours.items():
        SERVERS[name.replace("ours", "without Docker")] = command
        SERVERS[name] = ["docker", IMAGE, *command[2:]]
    return image


def build():
    """Both programs, from known versions."""
    build_ours(ROOT)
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
        if SERVERS[name][0] == "docker":
            self.process, _ = start_container(SERVERS[name][1], SERVERS[name][2:], self.port)
            self.server = self.process.name
            return
        self.log = FOLDER / f"{name.replace(', ', '-').replace(' ', '-')}.log"
        with self.log.open("w") as log:
            self.process = subprocess.Popen([*SERVERS[name], "--port", str(self.port)], cwd=ROOT, stdout=log, stderr=log)
        self.server = self.process.pid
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
        status = about(self.server, "status")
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
            if users == USERS[-1]:
                found[name_of(AGAIN, users)] = run(server.port, "You are a helpful assistant.", users)
            found[name_of("new agents", users)] = run(server.port, system, users)
            found[name_of("known agents", users)] = run(server.port, system, users, question=FACTS)
        memory = server.memory()
    finally:
        server.stop()
    return found, memory


def most_memory(name):
    """16 agents with long answers fill the cache. Ours only takes memory for it then, llama.cpp when it starts."""
    server = Running(name)
    try:
        users = run(server.port, instructions(0), USERS[-1], LONGEST_ANSWER, question=LONG)
        return server.memory() | {"answers": [user["completion_tokens"] for user in users]}
    finally:
        server.stop()


def speed(trial):
    results, memory = {name: {} for name in SERVERS}, {name: [] for name in SERVERS}
    llama = any(name.startswith("llama.cpp") for name in SERVERS)  # Otherwise, both read the same file.
    files = {path.name: same_weights(gguf(path), bits) for bits, path in FILES.items() if llama}
    for number in range(1 if trial else ROUNDS):
        for name in list(SERVERS)[:: -1 if number % 2 else 1]:
            found, used = one_round(name, number)
            memory[name].append(used)
            for workload, users in found.items():
                results[name].setdefault(workload, []).append(users)
            print(f"{time.strftime('%T')} round {number + 1}: {name}", flush=True)
    most = {name: most_memory(name) for name in SERVERS if MORE not in name}
    found = {"files_have_the_original_weights": files, "memory": memory, "memory_long_answers": most, "runs": results}
    show(found)
    return found, check_speed(found)


def check_speed(found):
    """What has to be true for a fair comparison."""
    runs, long = found["runs"], [used["answers"] for used in found["memory_long_answers"].values()]
    users = {name: [user for runs in all_runs.values() for one in runs for user in one] for name, all_runs in runs.items()}

    def known(workload, unknown):
        """Whether all but some of the requests of each run could use the start of a prompt that was already read."""
        return all(sum(user["prompt_tokens_details"]["cached_tokens"] < 1000 for user in one) <= unknown
                   for all_runs in runs.values() for count in USERS[1:] for one in all_runs[name_of(workload, count)])  # fmt: skip

    answers = [(user["completion_tokens"], len(user["times"])) for all_users in users.values() for user in all_users]
    whole = sum(answer == (ANSWER, ANSWER) for answer in answers)
    # The model may end an answer itself. Its last token is the end, which has no text, so one piece can be missing.
    ended = sum(tokens < ANSWER and tokens - pieces in (0, 1) for tokens, pieces in answers)

    files = found["files_have_the_original_weights"]
    llama = any(name.startswith("llama.cpp") for name in runs)  # Versions of our own server all read the same file.
    return {**({"the files hold the original weights, rounded as their formats say": len(files) == len(FILES) and all(files.values())} if llama else {}),
            "all servers got the same number of tokens for every question": len({tuple(user["prompt_tokens"] for user in all_users) for all_users in users.values()}) == 1,
            f"every answer has {ANSWER} tokens in as many pieces, but the model ended {ended} of {len(answers)} itself, at most 1 in {EARLY}":
                whole + ended == len(answers) and ended * EARLY <= len(answers),
            f"every long answer has {LONGEST_ANSWER} tokens": len(long) == 4 and all(answers == [LONGEST_ANSWER] * USERS[-1] for answers in long),
            "every server read the instructions of new agents once, and of known ones not at all": known("new agents", 1) and known("known agents", 0),
            **{f"no answers come over {100 * GAPS[other] - 100:.0f}% slower than {other}": not slower(runs, other)
               for other in ("before", "without Docker") if f"{other}, 8 bits" in runs}}  # fmt: skip


def measures(runs):
    """Each number of the table, as its median over the rounds, its lowest and its highest."""
    values = {name: [function(one) for one in runs] for name, function in MEASURES.items()}
    pauses = [[1000 * (b - a) for user in one for a, b in zip(user["times"], user["times"][1:])] for one in runs]
    for percent in (50, 99):
        values[f"between tokens, ms, p{percent}"] = [float(np.percentile(one, percent)) for one in pauses]
    return {name: (statistics.median(numbers), min(numbers), max(numbers)) for name, numbers in values.items()}


def slower(runs, other):
    """Every workload where our server gives clearly fewer tokens per second, or a clearly later first token, than its old
    version or than without Docker."""
    found = []
    for bits in (8, 4):
        for workload in runs[f"ours, {bits} bits"]:
            ours, theirs = (measures(runs[f"{name}, {bits} bits"][workload]) for name in ("ours", other))
            found += [(workload, bits, name) for name in ours if "tokens/s" in name and ours[name][0] * GAPS[other] < theirs[name][0]]
            first, before = ours["first token, s"][0], theirs["first token, s"][0]
            if first > before * GAPS[other] and first - before > TOO_SHORT:
                found.append((workload, bits, "first token, s"))
    return found


def show(found):
    runs, gaps = found["runs"], []
    for workload in runs["ours, 8 bits"]:
        columns = {name: measures(all_runs[workload]) for name, all_runs in runs.items()}
        print(f"\n{workload:44}" + "".join(f"{name:>30}" for name in columns["ours, 8 bits"]) + f"{'tokens known':>16}")
        for name, numbers in columns.items():
            known = [user["prompt_tokens_details"]["cached_tokens"] for one in runs[name][workload] for user in one]
            print(f"  {name:42}" + "".join(f"{f'{middle:.4g} ({low:.4g} to {high:.4g})':>30}" for middle, low, high in numbers.values())
                  + f"{f'{min(known)} to {max(known)}':>16}")  # fmt: skip
            other, bits = name.split(", ", 1)
            if other in GAPS:
                for measure, (theirs, _, _) in numbers.items():
                    ours = columns[f"ours, {bits.split(', ')[0]}"][measure][0]
                    gaps.append((f"{workload}, {bits}: {measure}", ours, theirs, (ours > theirs) == ("tokens/s" in measure)))
    print()
    for name, used in found["memory"].items():
        long = found["memory_long_answers"].get(name)
        peaks = max(m["peak"] for m in used), long and long["peak"]
        print(f"{name}: at most {peaks[0] / 1e9:.2f} GB of memory" + (f", {peaks[1] / 1e9:.2f} with {USERS[-1]} long answers" if long else ""))
        other, bits = name.split(", ", 1)
        if long and other in GAPS:
            ours = found["memory_long_answers"][f"ours, {bits}"]["peak"]
            gaps.append((f"long answers, {bits}: memory, GB", ours / 1e9, peaks[1] / 1e9, ours < peaks[1]))
    other = next(name.split(", ")[0] for name in runs if not name.startswith("ours"))
    print(f"\nEvery gap over {100 * GAPS[other] - 100:.0f}%, as ours against {other}:")
    for text, ours, theirs, better in gaps:
        if max(ours / theirs, theirs / ours) > GAPS[other]:
            print(f"  {'better' if better else 'WORSE '}  {text}  {ours:.3g} against {theirs:.3g}")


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


def same_weights(file, bits):
    """Whether everything in the file is the original, rounded exactly as the format says.

    32 neighbours share a step. With 8 bits it's the largest of them, without its sign, divided by 127. With 4 bits it's
    the one furthest from zero divided by -8. The file has it as a 16-bit number. Each weight becomes the nearest number
    of steps. With 4 bits there is no +8, so what needs it becomes +7.
    """
    path = ROOT / MODEL / "model.safetensors"
    with path.open("rb") as original:
        size = struct.unpack("<Q", original.read(8))[0]
        header = json.loads(original.read(size))
    header.pop("__metadata__", None)
    data = np.memmap(path, mode="r")[8 + size :]
    if file.keys() != header.keys():
        return False
    for name, (kind, _, stored) in file.items():
        begin, end = header[name]["data_offsets"]
        assert header[name]["dtype"] == "BF16"
        weights = (data[begin:end].view("<u2").astype(np.uint32) << 16).view(np.float32)
        table = name == "model.embed_tokens.weight"
        if kind != ("32-bit" if len(header[name]["shape"]) == 1 else "Q8_0" if table else f"Q{bits}_0"):
            return False
        if kind == "32-bit":
            if not np.array_equal(stored.view("<f4"), weights):
                return False
            continue
        weights = weights.reshape(-1, 32)
        furthest = np.take_along_axis(weights, np.abs(weights).argmax(-1, keepdims=True), -1)
        step = np.abs(furthest) / 127 if kind == "Q8_0" else furthest / -8
        blocks = stored.reshape(-1, 34 if kind == "Q8_0" else 18)
        if not np.array_equal(blocks[:, :2].copy().view("<f2"), step.astype(np.float16)):
            return False
        numbers = blocks[:, 2:]
        numbers = numbers.view(np.int8) if kind == "Q8_0" else np.concatenate([numbers & 15, numbers >> 4], 1).astype(np.int8) - 8
        exact = np.divide(weights, step, out=np.zeros_like(weights), where=step != 0)
        if kind == "Q4_0":
            exact = np.minimum(exact, 7)
        if (np.abs(exact - numbers) > 0.5001).any():  # A little more, because dividing isn't exact either.
            return False
    return True


def pieces_of(tokens):
    return [tokens[start : start + PIECE] for start in range(0, PIECE * PIECES, PIECE)]


def read_text():
    """The text, and its tokens."""
    from tokenizers import Tokenizer

    with zipfile.ZipFile(TEXT) as archive:
        text = archive.read("wikitext-2-raw/wiki.test.raw").decode()
    return text, Tokenizer.from_file(str(ROOT / MODEL / "tokenizer.json")).encode(text, add_special_tokens=False).ids


def likelihoods(pieces, bits, program="build/release/llm"):
    """How likely our program finds each token in the second half of the pieces. llama.cpp counts only those too."""
    lines = subprocess.run([program, MODEL, "likelihood", "--bits", str(bits), "--threads", str(THREADS)], cwd=ROOT, check=True,
                           input="".join(" ".join(map(str, piece)) + "\n" for piece in pieces), capture_output=True, text=True).stdout  # fmt: skip
    values = np.array([[float(value) for value in line.split()] for line in lines.splitlines()])
    assert values.shape[0] == len(pieces) and values.shape[1] >= PIECE - 1
    return values[:, -(PIECE // 2 - 1) :]


def perplexity_change():
    """The perplexity of the old and the new version, and how sure the difference between them is."""
    pieces, found = pieces_of(read_text()[1]), {}
    for bits in (8, 4):
        old, new = (likelihoods(pieces, bits, str(Path(SERVERS[f"{name}, {bits} bits"][0]).with_name("llm"))) for name in ("before", "ours"))
        change = old - new
        found[f"{bits} bits"] = {"tokens": change.size, "before": float(np.exp(-old.mean())), "ours": float(np.exp(-new.mean())),
                                 "change": float(np.expm1(change.mean())), "standard_error": float(change.std() / math.sqrt(change.size))}  # fmt: skip
        one = found[f"{bits} bits"]
        print(f"perplexity with {bits} bits on {change.size:,} tokens: {one['before']:.3f} before, {one['ours']:.3f} now, "
              f"{100 * one['change']:+.3f}% (+- {100 * one['standard_error']:.3f})", flush=True)  # fmt: skip
    return found


def quality():
    text, tokens = read_text()
    raw = FOLDER / "wiki.test.raw"
    raw.write_text(text)
    # Both programs have to score the same tokens.
    server = Running("llama.cpp, 4 bits")
    try:
        status, answer = request(server.port, "POST", "/tokenize", {"content": text})
        same = status == 200 and json.loads(answer)["tokens"] == tokens
    finally:
        server.stop()
    pieces = pieces_of(tokens)
    found = {"tokens_scored": PIECES * (PIECE // 2 - 1), "perplexity": {}, "bytes": {}}
    for bits in (32, 8, 4):
        found["perplexity"][f"ours, {bits} bits"] = float(np.exp(-likelihoods(pieces, bits).mean()))
    checks = {f"both programs split the text into the same {len(tokens):,} tokens": same}
    for bits, path in FILES.items():
        said = subprocess.run([LLAMA / "build/bin/llama-perplexity", "--model", path, "--file", raw, "--ctx-size", str(PIECE),
                               "--chunks", str(PIECES), "--threads", str(THREADS)], capture_output=True, text=True, check=True)  # fmt: skip
        found["perplexity"][f"llama.cpp, {bits} bits"] = float(re.search(r"Final estimate: PPL = ([\d.]+)", said.stdout + said.stderr)[1])
        file = gguf(path)
        checks[f"{path.name} holds the original weights, rounded as its format says"] = same_weights(file, bits)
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


def conditions():
    """The power supply, Windows' power plan, and whether the processor may go above its base clock (0: it may not)."""
    power = output("powershell.exe", "-NoProfile", "-Command",
                   "(Get-CimInstance Win32_Battery).BatteryStatus; powercfg /getactivescheme").splitlines()  # fmt: skip
    boost = re.search(r"AC Power Setting Index: 0x(\w+)", output("powershell.exe", "-NoProfile", "-Command", f"powercfg /qh {BOOST}"))
    return {"power": power, "boost_mode": boost and int(boost[1], 16)}


def main():
    if "--show" in sys.argv:
        found = json.loads(Path(sys.argv[sys.argv.index("--show") + 1]).read_text())
        show(found)
        sys.exit()
    trial, kind = "--trial" in sys.argv, "quality" if "--quality" in sys.argv else "change" if "--before" in sys.argv else "docker" if "--docker" in sys.argv else "speed"
    before = conditions()
    if not trial and output("git", "status", "--porcelain"):
        sys.exit("commit first, so the results belong to a known version")
    if not trial and (before["power"][:1] != ["2"] or before["boost_mode"] is None):
        sys.exit("the laptop is on battery, or Windows didn't say")
    old = kind == "change" and find_before(sys.argv[sys.argv.index("--before") + 1])
    version = output("git", "rev-parse", "HEAD"), output("git", "status", "--porcelain")
    image = build_docker() if kind == "docker" else build_before(old) if old else build()
    began = time.time()
    text = {"perplexity": perplexity_change()} if old else {}
    found, checks = quality() if kind == "quality" else speed(trial)
    found |= text
    checks["our code stayed the same from the start to the end"] = version == (output("git", "rev-parse", "HEAD"), output("git", "status", "--porcelain"))
    checks["power supply, power plan and boost were the same before and after"] = conditions() == before
    print()
    for text, good in checks.items():
        print(f"{'pass' if good else 'FAIL'}  {text}")
    print(f"power: {' '.join(before['power'])}, boost mode {before['boost_mode']}  ({time.time() - began:.0f}s)")
    if not trial:
        commit = version[0]
        cpu = re.search(r"model name\s+: (.*)", Path("/proc/cpuinfo").read_text())[1]
        # Results that aren't a fair comparison only stay in the build folder, to find out why.
        path = (ROOT / "results" if all(checks.values()) else FOLDER) / f"{time.strftime('%Y-%m-%d-%H%M')}-compare-{kind}-{commit[:7]}.json"
        path.write_text(json.dumps({"commit": commit, **({"before": old} if old else {"image": image} if kind == "docker" else {"llama.cpp": {"commit": COMMIT, "flags": FLAGS}}), "commands": SERVERS, "cpu": cpu,
                                    **before, **found}) + "\n")  # fmt: skip
        print(f"saved {path.relative_to(ROOT)}")
    sys.exit(not all(checks.values()))


if __name__ == "__main__":
    main()
