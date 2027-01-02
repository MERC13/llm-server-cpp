#!/usr/bin/env python3
"""Measure the server with 1, 4 and 16 users at the same time, and save the raw results.

  scripts/load_test.py          about 18 minutes; needs a clean git state
  scripts/load_test.py --trial  one run of each without saving, for uncommitted code or a busy machine

Every user sends one chat at the same moment and reads the answer as a stream. "chat" is a short question.
"new agents" ask a question after the same long instructions, which the server hasn't seen before, about 1,040
tokens in total. "known agents" ask something else after the same instructions. "not shared" is the same as "new
agents" on a server that doesn't share memory. Its answers have to be the same.
The last run of each server gives 16 agents answers of up to 1,024 tokens, because that takes the most memory.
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
SERVER = ["build/release/llm-server", "models/qwen2.5-0.5b-instruct", "--port", "0", "--sharing"]
RUNS, USERS, ANSWER = 5, [1, 4, 16], 128  # Measured runs after one warm-up, and the most tokens per answer.
LONGEST_ANSWER = 1024
MIN_TOTAL, MAX_MEMORY = 150, 1.7e9  # Tokens/s with the most users on short chats, and bytes at any time.
MAX_LAST, MAX_KNOWN = 5.0, 0.5  # Seconds until the last of 16 new agents has a token, and until one known agent has.
TOPICS = ["the sea", "a bakery", "trains", "the moon", "a lighthouse", "chess", "a garden", "winter",
          "a violin", "volcanoes", "a library", "bees", "a desert", "robots", "an old clock", "rivers"]  # fmt: skip
INSTRUCTIONS = "You are a careful writing agent. " + " ".join(
    f"Rule {n}: when a request mentions item {n * 37 % 101}, answer in full sentences and keep to the topic." for n in range(1, 43))
STORY, FACTS = "Write a long story about {}. Use at least 500 words.", "Tell me all there is to know about {}. Use at least 500 words."


def instructions(number):
    """Different from the first words on, so that nothing is known from other numbers."""
    return f"Team {number:03}. {INSTRUCTIONS}"


def about(server, file):
    """What Linux says about a server, given by its process id or by the name of the container it runs in."""
    if isinstance(server, int):
        return Path(f"/proc/{server}/{file}").read_text()
    return subprocess.run(["docker", "exec", server, "cat", f"/proc/1/{file}"], check=True, capture_output=True, text=True).stdout


def memory(server):
    """What the server uses right now. The number in /proc/<pid>/status can be off by some megabytes."""
    return int(re.search(r"Rss:\s+(\d+)", about(server, "smaps_rollup"))[1]) * 1024


def output(*command):
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return ""


def ask(port, system, question, most_tokens, start, result, pid, host):
    """Notes how many seconds after the start each piece of text arrived."""
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
            "max_tokens": most_tokens, "stream": True, "stream_options": {"include_usage": True}}  # fmt: skip
    connection = http.client.HTTPConnection(host, port, timeout=300)
    start.wait()
    began = time.perf_counter()
    connection.request("POST", "/v1/chat/completions", json.dumps(body))
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"the server says {response.status}: {response.read()[:300]}")
    times, text = result["times"], result["text"] = [], []
    for line in response:
        if not line.startswith(b"data: {"):
            continue
        event = json.loads(line[6:])
        if "error" in event:
            raise RuntimeError(event["error"])
        if event["choices"] and event["choices"][0]["delta"].get("content"):
            times.append(round(time.perf_counter() - began, 4))
            text.append(event["choices"][0]["delta"]["content"])
            if len(times) == 1 and pid:
                result["memory"] = memory(pid)  # The last user's shows what it takes to answer all of them.
        result.update(event.get("usage") or {})
    result["text"] = "".join(text)


def run(port, system, users, most_tokens=ANSWER, question=STORY, pid=None, host="127.0.0.1"):
    start, results = threading.Barrier(users), [{} for _ in range(users)]
    threads = [threading.Thread(target=ask, args=(port, system, question.format(TOPICS[n]), most_tokens, start, results[n], pid, host))
               for n in range(users)]  # fmt: skip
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


def name_of(workload, users):
    return f"{workload}, {users} user{'s' * (users > 1)}"


def measure(sharing, rounds, long_answers):
    """Runs one server and returns its results, and the most memory it ever used."""
    results = {}
    server = subprocess.Popen([*SERVER, sharing], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        port = int(re.search(r":(\d+)\n", server.stdout.readline())[1])
        if long_answers:
            # First, while nothing else is in memory. The short chat gets the server to its usual size.
            run(port, "You are a helpful assistant.", USERS[-1], 8)
            before = memory(server.pid)
            measured = run(port, instructions(0), USERS[-1], LONGEST_ANSWER, pid=server.pid)
            for user in measured:
                user["memory"] -= before
            results[f"{'new agents' if sharing == 'on' else 'not shared'}, {USERS[-1]}, long answers"] = [measured]
        for number in range(rounds):
            for users in USERS:
                system = instructions(100 * USERS.index(users) + number + 1)
                if sharing == "on":
                    chat = run(port, "You are a helpful assistant.", users)
                    results.setdefault(name_of("chat", users), []).append(chat)
                    results.setdefault(name_of("new agents", users), []).append(run(port, system, users))
                    results.setdefault(name_of("known agents", users), []).append(run(port, system, users, question=FACTS))
                else:
                    results.setdefault(name_of("not shared", users), []).append(run(port, system, users))
        peak = int(re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{server.pid}/status").read_text())[1]) * 1024
    finally:
        server.terminate()
        server.wait(30)
    return results, peak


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

    began, results, peaks = time.time(), {}, {}
    for sharing in ("on", "off"):
        found, peaks[sharing] = measure(sharing, 1 if trial else RUNS + 1, not trial)
        results |= found
    same, compared = 0, 0
    for workload, runs in results.items():
        if workload.startswith("not shared"):
            for shared, alone in zip(results[workload.replace("not shared", "new agents")], runs, strict=True):
                same += sum(a["text"] == b["text"] for a, b in zip(shared, alone, strict=True))
                compared += len(alone)
    if not trial:  # The first round was a warm-up.
        results = {name: runs[1:] or runs for name, runs in results.items()}

    print(f"{'median (lowest to highest)':28}" + "".join(f"{name:>27}" for name in ["prompt tokens", "of them known", *MEASURES]))
    medians = {}
    for name, runs in results.items():
        users = [user for one in runs for user in one]
        known = [user["prompt_tokens_details"]["cached_tokens"] for user in users]
        columns = [f"{statistics.median(user['prompt_tokens'] for user in users):g}", f"{min(known)} to {max(known)}"]
        for measure_name, function in MEASURES.items():
            values = [function(one) for one in runs]
            medians[name, measure_name] = statistics.median(values)
            columns.append(f"{medians[name, measure_name]:.4g} ({min(values):.4g} to {max(values):.4g})")
        print(f"{name:28}" + "".join(f"{column:>27}" for column in columns))
    for name, runs in results.items():
        if "memory" in runs[0][0]:
            print(f"{name}: {max(user['memory'] for user in runs[0]) / 1e6:.0f} MB more when the last one gets its first token")
    total = medians[f"chat, {USERS[-1]} users", "total tokens/s"]
    last, known = medians[f"new agents, {USERS[-1]} users", "last user's, s"], medians["known agents, 1 user", "first token, s"]
    met = {f"{total:.0f} tokens/s in total for {USERS[-1]} users on short chats, target {MIN_TOTAL}": total >= MIN_TOTAL,
           f"the last of {USERS[-1]} new agents gets a token after {last:.2f} s, target {MAX_LAST:g}": last <= MAX_LAST,
           f"a known agent gets a token after {known:.2f} s, target {MAX_KNOWN:g}": known <= MAX_KNOWN,
           f"{same} of {compared} answers are the same with sharing off": same == compared > 0,
           f"never more than {peaks['on'] / 1e9:.2f} GB of memory ({peaks['off'] / 1e9:.2f} with sharing off), "
           f"target {MAX_MEMORY / 1e9:g}": max(peaks.values()) < MAX_MEMORY}  # fmt: skip
    print()
    for text, good in met.items():
        print(f"{'pass' if good else 'FAIL'}  {text}")
    print(f"power: {' '.join(power)}  ({time.time() - began:.0f}s)")
    if not trial:
        for runs in results.values():
            for user in (user for one in runs for user in one):
                del user["text"]
        commit = output("git", "rev-parse", "HEAD")
        cpu = re.search(r"model name\s+: (.*)", Path("/proc/cpuinfo").read_text())[1]
        path = ROOT / "results" / f"{time.strftime('%Y-%m-%d-%H%M')}-load-{commit[:7]}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"commit": commit, "command": " ".join(SERVER) + " on, then off", "cpu": cpu, "power": power,
                                    "peak_memory": peaks, "same_answers": [same, compared], "runs": results}) + "\n")  # fmt: skip
        print(f"saved {path.relative_to(ROOT)}")
    sys.exit(not all(met.values()))


if __name__ == "__main__":
    main()
