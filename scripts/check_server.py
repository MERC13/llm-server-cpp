#!/usr/bin/env python3
"""Compare the server with Hugging Face and the command line on the real model. Exits 1 if they differ.

  .venv/bin/python scripts/check_server.py
"""

import http.client
import json
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/qwen2.5-0.5b-instruct"
COUNT = 32  # Tokens for each answer.
MAX_MEMORY = 3e9
MIN_CHARACTERS = 5_000_000  # Less text than this means that some of it wasn't found.
PIECE = 200_000  # Characters in one request. Each uses a new connection, so memory that stays behind adds up.
REPEATS = 3  # The fastest of these counts, because other programs can only slow one down.
MAX_SLOWDOWN = 1.3  # For reading a prompt. With the plain kernel instead of the AVX-512 one it would be about 2.
STDLIB = Path(json.__file__).parent.parent
LICENSE = Path("/usr/share/common-licenses/Apache-2.0")

AGENT = "You are a coding agent. Use the tools you are given, one call at a time. Never guess file contents."
CHATS = {
    "question": [("user", "Which is heavier, a kilogram of steel or a kilogram of feathers?")],
    "agent": [("system", AGENT), ("user", "Find where the port is set.")],
    "several turns": [("user", "My name is Ada."), ("assistant", "Hello Ada!"), ("user", "What is my name?")],
    "short answer": [("system", "Answer with one word."), ("user", "What is the capital of France?")],
    "chinese": [("user", "请用一句话解释什么是操作系统。")],
    "emoji": [("user", "Reply with exactly these: 😀🚀🇫🇷👩‍💻 é ñ ü")],
    "empty": [("system", ""), ("user", "")],
    "spaces": [("system", " \n"), ("user", "\n\n  what is 2 + 2?  \n\n")],
    "code": [("user", "Fix this:\n```python\ndef f(x):\n\treturn x+\n```")],
    "long": [("system", LICENSE.read_text()[:4500]), ("user", "What is this text?")],
}


def mixed_text():
    """Every character there is, random mixtures that are hard to split, and real files."""
    rng = random.Random(0)
    everything = [chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000]
    rng.shuffle(everything)
    yield "".join(everything)
    alphabets = [" ", "\n", "\r\n", "\t", "\u00a0", "\u3000", "'s", "'LL", "'", "0123456789", "٠١٢३४", "½²Ⅷ",
                 "abcxyz", "ABCXYZ", "éñüß", "e\u0301\u0327", "\u1e9b\u0323", "你好世界", "한국어", "각",
                 "नमस्ते", "שלום", "مرحبا", "😀👩‍💻🇫🇷", "!?.,;:", "()[]{}<>|", "+-*/=_#@$%^&~`\\\"",
                 "\u200b\u200d\ufeff", "\x00\x01\x7f", "<|im_end|>", "<|endoftext|>", "<tool_call>", "\ufffd"]  # fmt: skip
    pieces = []
    for _ in range(300_000):
        alphabet = rng.choice(alphabets)
        whole = alphabet[0] == "<" or rng.random() < 0.3
        pieces.append(alphabet if whole else "".join(rng.choices(alphabet, k=rng.randint(1, 4))))
    yield "".join(pieces)
    files = [*sorted(STDLIB.glob("*.py")), *sorted((STDLIB / "encodings").glob("*.py")),
             *sorted(Path("/usr/share/common-licenses").iterdir()), *sorted(ROOT.glob("src/**/*.*"))]  # fmt: skip
    yield "\n".join(path.read_bytes().decode(errors="replace") for path in files if path.is_file())


class Client:
    def __init__(self, port):
        self.connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)

    def post(self, path, body):
        self.connection.request("POST", path, json.dumps(body, ensure_ascii=False).encode())
        response = self.connection.getresponse()
        text = response.read().decode()
        if response.status != 200:
            raise RuntimeError(f"{path} says {response.status}: {text[:300]}")
        return text


def compare_tokens(port):
    reference = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    reference.encode_special_tokens = True  # Text that looks like a special token stays text.

    def compare(piece):
        ours = json.loads(Client(port).post("/tokenize", {"content": piece}))["tokens"]
        theirs = reference.encode(piece, add_special_tokens=False).ids
        if ours != theirs:
            at = next((n for n, pair in enumerate(zip(ours, theirs)) if pair[0] != pair[1]), len(ours))
            raise ValueError(f"token {at} differs: {reference.decode(theirs[at : at + 5])!r}")
        return len(ours)

    pieces = [text[start : start + PIECE] for text in mixed_text() for start in range(0, len(text), PIECE)]
    try:
        with ThreadPoolExecutor(8) as pool:
            count = sum(pool.map(compare, pieces))
    except ValueError as difference:
        return False, str(difference)
    characters = sum(map(len, pieces))
    return characters >= MIN_CHARACTERS, f"the same {count:,} tokens for {characters:,} characters"


def expected_answers():
    """Uses Hugging Face for the text and our command line for the tokens. That one is compared with
    Hugging Face's own answers by check_model.py. Also returns how long that takes to read the last prompt."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    prompts = []
    for chat in CHATS.values():
        messages = [{"role": role, "content": content} for role, content in chat]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(tokenizer.encode(text, add_special_tokens=False))
    lines = "".join(" ".join(map(str, prompt)) + "\n" for prompt in prompts + prompts[-1:] * REPEATS)
    result = subprocess.run([ROOT / "build/release/llm", MODEL, str(COUNT), "--stats"], input=lines,
                            capture_output=True, text=True, check=True)  # fmt: skip
    seconds = [float(value) for value in re.findall(r"first_token_seconds=(\S+)", result.stderr)]
    assert len(seconds) == len(prompts) + REPEATS
    ends = tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    answers = []
    for prompt, line in zip(prompts, result.stdout.splitlines()[: len(prompts)], strict=True):
        tokens = [int(token) for token in line.split()]
        end = next((n for n, token in enumerate(tokens) if token in ends), None)
        text = tokenizer.decode(tokens[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        usage = {"prompt_tokens": len(prompt), "completion_tokens": COUNT if end is None else end + 1}
        usage["total_tokens"] = sum(usage.values())
        answers.append((text, "length" if end is None else "stop", usage))
    return answers, min(seconds[-REPEATS:])


def messages(chat):
    return [{"role": role, "content": content} for role, content in chat]


def refuse_large_chats(port):
    """Sends many requests that take a lot of memory to read, each on a new connection."""
    text = "".join(random.Random(1).choices("abc ABC 123 é你😀.\n", k=400_000))
    bodies = [json.dumps({"messages": [{}] * 260_000}), json.dumps({"messages": messages([("user", text)])}, ensure_ascii=False)]

    def refused(body):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        connection.request("POST", "/v1/chat/completions", body.encode())
        return connection.getresponse().status == 400

    with ThreadPoolExecutor(12) as pool:
        good = list(pool.map(refused, bodies * 30))
    return all(good), f"{sum(good)} of {len(good)}"


def seconds_for(client, chat):
    began = time.time()
    client.post("/v1/chat/completions", {"messages": messages(chat), "max_tokens": 1})
    return time.time() - began


def compare_speed(client, command_line):
    server = min(seconds_for(client, CHATS["long"]) for _ in range(REPEATS))
    return server < MAX_SLOWDOWN * command_line, f"reads a prompt in {server:.2f} s, the command line in {command_line:.2f} s"


def leave_early(port, prompt_seconds):
    """Three clients ask for a long answer and leave, and the next one shouldn't have to wait for them."""
    for _ in range(3):
        gone = http.client.HTTPConnection("127.0.0.1", port)
        gone.request("POST", "/v1/chat/completions", json.dumps({"messages": messages(CHATS["long"])}).encode())
        time.sleep(0.1)
        gone.close()
    waited = seconds_for(Client(port), CHATS["question"])
    return waited < prompt_seconds, f"the next client waited {waited:.2f} s"


def streamed(client, request):
    text = client.post("/v1/chat/completions", request | {"stream": True, "stream_options": {"include_usage": True}})
    events = [event.removeprefix("data: ") for event in text.split("\n\n")]
    assert events[-2:] == ["[DONE]", ""], events[-2:]
    *chunks, last, counts = [json.loads(event) for event in events[:-2]]
    content = "".join(chunk["choices"][0]["delta"]["content"] for chunk in chunks)
    return content, last["choices"][0]["finish_reason"], counts["usage"]


def whole(client, request):
    answer = json.loads(client.post("/v1/chat/completions", request))
    choice = answer["choices"][0]
    return choice["message"]["content"], choice["finish_reason"], answer["usage"]


def main():
    start = time.time()
    expected, command_line = expected_answers()  # Before the server starts, because both need 2 GB of memory.
    server = subprocess.Popen([ROOT / "build/release/llm-server", MODEL, "--port", "0"], stdout=subprocess.PIPE, text=True)
    results = []
    try:
        address = re.fullmatch(r"listening on http://127\.0\.0\.1:(\d+)\n", server.stdout.readline())
        if not address:
            sys.exit("the server did not start")
        port = int(address[1])
        client = Client(port)
        results.append(("tokens", *compare_tokens(port)))
        for (name, chat), wanted in zip(CHATS.items(), expected, strict=True):
            request = {"messages": messages(chat), "max_tokens": COUNT, "temperature": 0}
            for way, ask in {"whole": whole, "streamed": streamed}.items():
                found = ask(client, request)
                detail = f"{wanted[2]['prompt_tokens']:4} tokens in, {wanted[2]['completion_tokens']:2} out, {wanted[1]}"
                results.append((f"{name}, {way}", found == wanted, detail if found == wanted else f"{found} is not {wanted}"))
        results.append(("speed", *compare_speed(client, command_line)))
        results.append(("clients that leave", *leave_early(port, command_line)))
        results.append(("large chats refused", *refuse_large_chats(port)))
        peak = int(re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{server.pid}/status").read_text())[1]) * 1024
        results.append(("peak memory", peak < MAX_MEMORY, f"{peak / 1e9:.2f} GB"))
    finally:
        server.terminate()
        code = server.wait(30)
    results.append(("stops when asked to", code == 0, f"exit code {code}"))
    for name, good, detail in results:
        print(f"{'pass' if good else 'FAIL'}  {name:24} {detail}")
    print(f"{len(results)} checks in {time.time() - start:.0f}s")
    sys.exit(not all(good for _, good, _ in results))


if __name__ == "__main__":
    main()
