#!/usr/bin/env python3
"""Measure the server with 1, 4 and 16 users at the same time, and save the raw results.

  scripts/load_test.py          about 12 minutes; needs a clean git state
  scripts/load_test.py --trial  one run of each without saving, for uncommitted code or a busy machine

Every user sends one chat at the same moment and reads the answer as a stream. "chat" is a short question.
"agent" is a question after the same long instructions for everyone, about 1,030 tokens in total.
The last run gives 16 agents answers of up to 1,024 tokens, because that takes the most memory.
Before a real run, plug the laptop in, choose a performance power mode and close other programs.
"""

import http.client
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ["build/release/llm-server", "models/qwen2.5-0.5b-instruct", "--port", "0"]
RUNS, USERS, ANSWER = 5, [1, 4, 16], 128  # Measured runs after one warm-up, and the most tokens per answer.
LONGEST_ANSWER = 1024
MIN_TOTAL, MAX_MEMORY = 150, 3e9  # Tokens/s with the most users on short chats, and bytes at any time.
TOPICS = ["the sea", "a bakery", "trains", "the moon", "a lighthouse", "chess", "a garden", "winter",
          "a violin", "volcanoes", "a library", "bees", "a desert", "robots", "an old clock", "rivers"]  # fmt: skip
INSTRUCTIONS = "You are a careful writing agent. " + " ".join(
    f"Rule {n}: when a request mentions item {n * 37 % 101}, answer in full sentences and keep to the topic." for n in range(1, 43))
WORKLOADS = {"chat": "You are a helpful assistant.", "agent": INSTRUCTIONS}


def output(*command):
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return ""


def ask(port, instructions, topic, most_tokens, start, result):
    """Notes how many seconds after the start each piece of text arrived."""
    body = {"messages": [{"role": "system", "content": instructions},
                         {"role": "user", "content": f"Write a long story about {topic}. Use at least 500 words."}],
            "max_tokens": most_tokens, "stream": True, "stream_options": {"include_usage": True}}  # fmt: skip
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    start.wait()
    began = time.perf_counter()
    connection.request("POST", "/v1/chat/completions", json.dumps(body))
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"the server says {response.status}: {response.read()[:300]}")
    times = result["times"] = []
    for line in response:
        if not line.startswith(b"data: {"):
            continue
        event = json.loads(line[6:])
        if "error" in event:
            raise RuntimeError(event["error"])
        if event["choices"] and event["choices"][0]["delta"].get("content"):
            times.append(round(time.perf_counter() - began, 4))
        result.update(event.get("usage") or {})


def run(port, instructions, users, most_tokens=ANSWER):
    start, results = threading.Barrier(users), [{} for _ in range(users)]
    threads = [threading.Thread(target=ask, args=(port, instructions, TOPICS[n], most_tokens, start, results[n])) for n in range(users)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if not all(result.get("completion_tokens") for result in results):
        sys.exit("an answer was not finished")
    return results


MEASURES = {
    # All of the tokens, over all of the time, so reading the prompts counts too.
    "total tokens/s": lambda run: sum(user["completion_tokens"] for user in run) / max(user["times"][-1] for user in run),
    "tokens/s each": lambda run: statistics.median(
        (len(user["times"]) - 1) / (user["times"][-1] - user["times"][0]) for user in run),
    "first token, s": lambda run: statistics.median(user["times"][0] for user in run),
    "last user's, s": lambda run: max(user["times"][0] for user in run),
    "longest pause, s": lambda run: max(b - a for user in run for a, b in zip(user["times"], user["times"][1:])),
}  # fmt: skip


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

    began = time.time()
    server = subprocess.Popen(SERVER, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        port = int(re.search(r":(\d+)\n", server.stdout.readline())[1])
        results = {f"{name}, {users} user{'s' * (users > 1)}": [] for name in WORKLOADS for users in USERS}
        for number in range(1 if trial else RUNS + 1):
            for name, instructions in WORKLOADS.items():
                for users in USERS:
                    measured = run(port, instructions, users)
                    if number > 0 or trial:  # The first round is a warm-up.
                        results[f"{name}, {users} user{'s' * (users > 1)}"].append(measured)
        if not trial:
            results[f"agent, {USERS[-1]}, long answers"] = [run(port, INSTRUCTIONS, USERS[-1], LONGEST_ANSWER)]
        peak = int(re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{server.pid}/status").read_text())[1]) * 1024
    finally:
        server.terminate()
        server.wait(30)

    print(f"{'median (lowest to highest)':28}" + "".join(f"{name:>24}" for name in ["prompt tokens", *MEASURES]))
    medians = {}
    for name, runs in results.items():
        columns = [f"{statistics.median(user['prompt_tokens'] for user in runs[0]):g}"]
        for measure, function in MEASURES.items():
            values = [function(one) for one in runs]
            medians[name, measure] = statistics.median(values)
            columns.append(f"{medians[name, measure]:.4g} ({min(values):.4g} to {max(values):.4g})")
        print(f"{name:28}" + "".join(f"{column:>24}" for column in columns))
    total = medians[f"chat, {USERS[-1]} users", "total tokens/s"]
    met = {f"{total:.0f} tokens/s in total for {USERS[-1]} users on short chats, target {MIN_TOTAL}": total >= MIN_TOTAL,
           f"never more than {peak / 1e9:.2f} GB of memory, target {MAX_MEMORY / 1e9:g}": peak < MAX_MEMORY}  # fmt: skip
    print()
    for text, good in met.items():
        print(f"{'pass' if good else 'FAIL'}  {text}")
    print(f"power: {' '.join(power)}  ({time.time() - began:.0f}s)")
    if not trial:
        commit = output("git", "rev-parse", "HEAD")
        cpu = re.search(r"model name\s+: (.*)", Path("/proc/cpuinfo").read_text())[1]
        path = ROOT / "results" / f"{time.strftime('%Y-%m-%d-%H%M')}-load-{commit[:7]}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"commit": commit, "command": " ".join(SERVER), "cpu": cpu, "power": power,
                                    "peak_memory": peak, "runs": results}) + "\n")  # fmt: skip
        print(f"saved {path.relative_to(ROOT)}")
    sys.exit(not all(met.values()))


if __name__ == "__main__":
    main()
