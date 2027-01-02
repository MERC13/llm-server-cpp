#!/usr/bin/env python3
"""Tries to fool the checks of scripts/compare.py, with files that aren't the same model and with unfair runs.

  scripts/test_compare.py   about half a minute; needs the files that compare.py makes, but runs no model
"""

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np

import compare

LAYER = "model.layers.3.mlp.down_proj.weight"
TABLE = "model.embed_tokens.weight"


def bad_files():
    """Yields what is wrong, the file and the bits it claims to have."""
    files = {bits: compare.gguf(path) for bits, path in compare.FILES.items()}
    for bits in files:
        yield None, files[bits], bits
        yield "the file with the other format", files[bits], 12 - bits
        without = dict(files[bits])
        del without[LAYER]
        yield "a missing layer", without, bits
        width = 34 if bits == 8 else 18
        for name in (LAYER, "model.layers.3.input_layernorm.weight", TABLE):
            kind, size, stored = files[bits][name]
            changed = np.array(stored)
            changed[len(changed) // 2] ^= 16
            yield f"one changed byte in {name}", files[bits] | {name: (kind, size, changed)}, bits
        kind, size, stored = files[bits][LAYER]
        blocks = np.array(stored).reshape(-1, width)
        steps = blocks[:, :2].copy().view("<f2")
        coarse = blocks.copy()  # All zeros, with steps so large that zero is the nearest number.
        coarse[:, :2] = (steps * (300 if bits == 8 else 20)).astype("<f2").view(np.uint8)
        coarse[:, 2:] = 0 if bits == 8 else 0x88
        yield "a layer of zeros with large steps", files[bits] | {LAYER: (kind, size, coarse.reshape(-1))}, bits
        nudged = blocks.copy()
        nudged[:, 2] += np.where(nudged[:, 2] & 15 < 7, 1, 255).astype(np.uint8)
        yield "the first number of each block one step off", files[bits] | {LAYER: (kind, size, nudged.reshape(-1))}, bits


def fair():
    """Results as a correct run has them."""

    def user(prompt, known, tokens=compare.ANSWER):
        return {"prompt_tokens": prompt, "completion_tokens": tokens, "times": [0.01 * n for n in range(1, tokens + 1)],
                "prompt_tokens_details": {"cached_tokens": known}}  # fmt: skip

    runs = {}
    for count in compare.USERS:
        runs[compare.name_of("chat", count)] = [[user(36, 32) for _ in range(count)] for _ in range(3)]
        runs[compare.name_of("new agents", count)] = [[user(1039, 1008 if n else 0) for n in range(count)] for _ in range(3)]
        runs[compare.name_of("known agents", count)] = [[user(1042, 1008) for _ in range(count)] for _ in range(3)]
    names = [name for name in compare.SERVERS if compare.MORE not in name]
    return {"files_have_the_original_weights": {"Q8_0.gguf": True, "Q4_0.gguf": True},
            "memory_long_answers": {name: {"peak": 10**9, "answers": [compare.LONGEST_ANSWER] * 16} for name in names},
            "memory": {name: [{"peak": 10**9}] for name in compare.SERVERS},
            "runs": {name: copy.deepcopy(runs) for name in compare.SERVERS}}  # fmt: skip


def end_early(count, tokens=100, pieces=99):
    """Correct results, but the model ended some answers itself."""
    found = fair()
    for user in found["runs"]["llama.cpp, 8 bits"]["chat, 16 users"][0][:count]:
        user["completion_tokens"] = tokens
        user["times"] = user["times"][:pieces]
    return found


def bad_results():
    yield None, fair()
    yield None, end_early(1)  # Of about 1,100.
    yield "two answers ended early", end_early(2)
    yield "an answer ended early, and some of it didn't arrive", end_early(1, pieces=90)
    yield "a whole answer, but one piece didn't arrive", end_early(1, compare.ANSWER, compare.ANSWER - 1)
    yield "an answer longer than asked for", end_early(1, compare.ANSWER + 1, compare.ANSWER)
    for name in ("ours, 4 bits", "llama.cpp, 8 bits"):
        for workload in ("new agents, 16 users", "known agents, 4 users"):
            found = fair()
            for one in found["runs"][name][workload]:
                for user in one:
                    user["prompt_tokens_details"]["cached_tokens"] = 3
            yield f"{name} doesn't share prompts with {workload}", found
        for key, value in (("completion_tokens", 90), ("prompt_tokens", 1038)):
            found = fair()
            found["runs"][name]["new agents, 1 user"][1][0][key] = value
            yield f"{name}: one answer with other {key}", found
        found = fair()
        del found["runs"][name]["chat, 4 users"][0][2]["times"][-1]
        yield f"{name}: two tokens came in one piece", found
        found = fair()
        found["memory_long_answers"][name]["answers"][5] = 700
        yield f"{name}: a long answer ended early", found
        found = fair()
        del found["memory_long_answers"][name]
        yield f"{name}: no long answers", found
    found = fair()
    found["files_have_the_original_weights"]["Q4_0.gguf"] = False
    yield "a file with other weights", found
    found = fair()
    found["files_have_the_original_weights"] = {}
    yield "files that nobody checked", found


def slower_versions():
    """Results of our server next to its old version or outside of Docker. It takes a bit longer or shorter for some answers."""
    # Each answer takes `factor` times as long. Both servers start it `start` seconds later, and ours another `later`.
    for other, what, bits, workload, factor, start, later in (
            ("before", None, 8, "chat, 1 user", 1.0, 0, 0), ("before", None, 4, "known agents, 16 users", 1.02, 0, 0),
            ("before", None, 4, "new agents, 4 users", 0.8, 0, 0), ("before", "slower chats", 8, "chat, 1 user", 1.05, 0, 0),
            ("before", "slower agents", 4, "known agents, 16 users", 1.05, 0, 0), ("before", None, 8, "chat, 1 user", 1.0, 0, 0.004),
            ("before", "a later first token", 8, "chat, 1 user", 1.0, 0, 0.02), ("without Docker", None, 8, "chat, 1 user", 1.04, 0, 0),
            ("without Docker", None, 4, "new agents, 16 users", 1.0, 1.2, 0.05), ("without Docker", "slower chats in Docker", 8, "chat, 1 user", 1.07, 0, 0),
            ("without Docker", "a later first token in Docker", 4, "chat, 16 users", 1.0, 0, 0.04),
            ("without Docker", "a first token that is late anyway, and later in Docker", 4, "new agents, 16 users", 1.0, 1.2, 0.08)):  # fmt: skip
        found = fair()
        for part in ("memory_long_answers", "memory", "runs"):
            found[part] = {name.replace("llama.cpp", other): value for name, value in found[part].items() if compare.MORE not in name}
        for name, slower, wait in ((f"ours, {bits} bits", factor, start + later), (f"{other}, {bits} bits", 1, start)):
            for one in found["runs"][name][workload]:
                for user in one:
                    user["times"] = [slower * time + wait for time in user["times"]]
        yield what, found


def is_accepted(function, *arguments):
    try:
        function(*arguments)
    except SystemExit:
        return False
    return True


def versions():
    """Old versions of our server to compare with. The one here is the commit that is checked out."""
    first = compare.output("git", "rev-list", "--max-parents=0", "HEAD")
    yield None, is_accepted(compare.find_before, first)
    for what, name in (("a commit that doesn't exist", first[:-1] + "X"), ("no name", ""), ("the version itself", "HEAD")):
        yield what, is_accepted(compare.find_before, name)
    for what, change in ((None, lambda folder: None), ("an edited file", lambda folder: (folder / "src/main.cpp").write_text("int main() {}\n")),
                         ("a new file", lambda folder: (folder / "src/new.cpp").write_text("\n")),
                         ("a missing file", lambda folder: (folder / "src/main.cpp").unlink())):  # fmt: skip
        with tempfile.TemporaryDirectory() as parent:
            folder = Path(parent) / "before"
            compare.unpack("HEAD", folder)
            change(folder)
            yield what and f"{what} in the folder of the old version", is_accepted(compare.unpack, "HEAD", folder)


def main():
    wrong = count = 0
    cases = [(what, compare.same_weights(file, bits), f"{bits} bits") for what, file, bits in bad_files()]
    cases += [(what, all(compare.check_speed(found).values()), "results") for what, found in bad_results()]
    cases += [(what, all(compare.check_speed(found).values()), "our own versions") for what, found in slower_versions()]
    cases += [(what, accepted, "versions") for what, accepted in versions()]
    for what, accepted, where in cases:
        good = accepted == (what is None)
        count += 1
        wrong += not good
        print(f"{'pass' if good else 'FAIL'}  {where}: {what or 'nothing wrong'}, {'accepted' if accepted else 'rejected'}")
    print(f"{count - wrong} of {count} cases")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
