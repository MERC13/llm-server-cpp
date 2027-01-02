#!/usr/bin/env python3
"""Checks the server that `scripts/aws.py up` started on AWS, from this computer and over the internet.

  .venv/bin/python scripts/check_aws.py            the answers, and who can do what; about a minute
  .venv/bin/python scripts/check_aws.py --speed    the speed over the internet with 1, 4 and 16 users
  .venv/bin/python scripts/check_aws.py --docker   the speed on the machine itself, in Docker and without; the longest

The last two save their results and need a commit that is on GitHub, because the machine gets the scripts from there.
"""

import hashlib
import json
import socket
import subprocess
import sys
import time
import urllib.request

import compare
from aws import NAME, aws, on_machine, output
from check_docker import CHATS, FAST, MODEL, ask
from check_docker import compare as same_answers
from load_test import ROOT, USERS, name_of, run

ROUNDS = 5
REPOSITORY = "https://github.com/MERC13/llm-server-cpp"
SYSTEM = "You are a helpful assistant."
# The container asks for the machine's own credentials the way a break-in would. Only the machine itself may get an answer.
CREDENTIALS = r"""exec 3<>/dev/tcp/169.254.169.254/80; printf 'PUT /latest/api/token HTTP/1.0\r\nX-aws-ec2-metadata-token-ttl-seconds: 60\r\n\r\n' >&3; head -1 <&3"""


def opens(address, port):
    try:
        with socket.create_connection((address, port), timeout=5):
            return True
    except OSError:
        return False


def local_answers():
    for command in (["cmake", "--preset", "release"], ["cmake", "--build", "--preset", "release"]):
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    server = subprocess.Popen([ROOT / "build/release/llm-server", MODEL, "--port", "0"], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        return ask(int(server.stdout.readline().rsplit(":", 1)[1]))
    finally:
        server.terminate()
        server.wait(30)


def checks(machine, address):
    same, detail = same_answers(ask(8080, CHATS, address), local_answers())
    yield "same answers", same, detail.replace("without Docker", "on this computer")

    with urllib.request.urlopen("https://checkip.amazonaws.com", timeout=20) as answer:
        mine = f"{answer.read().decode().strip()}/32"
    groups = aws("ec2", "describe-instances", "--instance-ids", machine)["Reservations"][0]["Instances"][0]["SecurityGroups"]
    rules = aws("ec2", "describe-security-group-rules", "--filters", f"Name=group-id,Values={','.join(group['GroupId'] for group in groups)}")
    inside = [(rule.get("CidrIpv4"), rule["FromPort"], rule["ToPort"]) for rule in rules["SecurityGroupRules"] if not rule["IsEgress"]]
    yield "only this computer", inside == [(mine, 8080, 8080)], f"AWS lets {len(inside)} address reach one port, and it's ours: {inside == [(mine, 8080, 8080)]}"
    others = [port for port in (22, 80, 443, 2375, 8081) if opens(address, port)]
    yield "nothing else open", not others, f"other ports that answer: {others or 'none'}"

    facts = json.loads(on_machine(machine, f"docker inspect {NAME}"))[0]
    limits = facts["HostConfig"]
    yield "few rights", (limits["ReadonlyRootfs"] and limits["CapDrop"] == ["ALL"] and facts["Config"]["User"] == "10001:10001"
                         and not limits["Privileged"] and "no-new-privileges" in limits["SecurityOpt"]), "read-only, no admin rights, and it can't get any"  # fmt: skip
    script = f"bash -c {json.dumps(CREDENTIALS.replace('$', chr(92) + '$'))}"
    outside = on_machine(machine, f"timeout 10 {script} || true")
    inside = on_machine(machine, f"timeout 10 docker exec {NAME} timeout 5 {script} || true")
    yield "no credentials", "200 OK" in outside and "200" not in inside, f"the machine gets {outside.strip()!r}, the container {inside.strip()!r}"
    used = on_machine(machine, f"cat /proc/$(docker inspect -f '{{{{.State.Pid}}}}' {NAME})/maps | grep -o '/usr/local.*libllm_server.so' | sort -u; grep -c avx512_vnni /proc/cpuinfo || true").split()
    yield "fast code", used == [FAST, "2"], f"{used[0]}, on a processor with AVX-512 VNNI: {used[1:] == ['2']}"
    end = on_machine(machine, "date -d @$(($(sed -n 's/^USEC=//p' /run/systemd/shutdown/scheduled) / 1000000)) +%s; date +%s").split()
    left = (int(end[0]) - int(end[1])) / 3600
    yield "removes itself", 0 < left <= 12, f"in {left:.1f} hours"


def commit_on_github():
    commit = compare.output("git", "rev-parse", "HEAD")
    if compare.output("git", "status", "--porcelain") or not compare.output("git", "branch", "-r", "--contains", commit):
        sys.exit("commit and push first, so the results belong to a version that the machine can get")
    return commit


def save(kind, commit, found):
    path = ROOT / "results" / f"{time.strftime('%Y-%m-%d-%H%M')}-aws-{kind}-{commit[:7]}.json"
    path.write_text(json.dumps({"commit": commit, "command": " ".join(sys.argv), "machine": "c7i-flex.large", **found}) + "\n")
    print(f"saved {path.relative_to(ROOT)}")


def speed(address, commit):
    """Short chats, asked from here. The way through the internet and back is part of every first token."""
    runs, trips = {name_of("chat", users): [] for users in USERS}, []
    for number in range(ROUNDS + 1):
        for users in USERS:
            began = time.perf_counter()
            socket.create_connection((address, 8080), timeout=10).close()
            trips.append(time.perf_counter() - began)
            found = run(8080, SYSTEM, users, host=address)
            if number:  # The first round is the warm-up.
                runs[name_of("chat", users)].append(found)
    print(f"there and back through the internet: {1000 * compare.statistics.median(trips):.0f} ms")
    for workload, found in runs.items():
        numbers = compare.measures(found)
        print(f"{workload:16}" + "".join(f"  {name} {middle:.3g} ({low:.3g} to {high:.3g})" for name, (middle, low, high) in numbers.items()))
    for user in (user for found in runs.values() for one in found for user in one):
        del user["text"]
    save("internet", commit, {"trips": trips, "runs": runs})


def docker(machine, address, commit):
    """On the machine itself, where nothing but Docker is different. Our server there stops in the meantime."""
    image = f"{output('repository')}:latest"
    summary = on_machine(machine, f"""
docker stop {NAME} >/dev/null
trap 'docker start {NAME} >/dev/null' EXIT
rm -rf /root/repo && git clone -q {REPOSITORY} /root/repo && cd /root/repo && git checkout -q {commit}
mkdir -p /root/out && python3 -B scripts/aws_speed.py {image} {ROUNDS} /root/out/speed.json
sha256sum /root/out/speed.json | cut -d' ' -f1""", 3 * 3600)  # fmt: skip
    # Too large for the management service, so the machine offers the file on the one port that only we can reach.
    on_machine(machine, f"docker stop {NAME} >/dev/null; cd /root/out; (timeout 120 python3 -m http.server 8080 >/dev/null 2>&1; docker start {NAME}) >/dev/null 2>&1 & sleep 2")
    with urllib.request.urlopen(f"http://{address}:8080/speed.json", timeout=100) as answer:
        data = answer.read()
    if hashlib.sha256(data).hexdigest() != summary.split()[-1]:
        sys.exit("the results changed on their way here")
    found = json.loads(data)
    compare.show(found)
    # No run with long answers here, because memory isn't the question.
    good = {text: passed for text, passed in compare.check_speed(found).items() if "long answer" not in text}
    for user in (user for runs in found["runs"].values() for all_runs in runs.values() for one in all_runs for user in one):
        user.pop("text", None)
    print(f"\nAWS gave {found['processor_seconds_taken_away']:.0f} s of processor time to others, in {found['seconds']} s")
    save("docker", commit, found | {"checks": good})
    return good


def main():
    machine, address, good = output("machine"), output("address"), {}
    if "--speed" in sys.argv:
        speed(address, commit_on_github())
    elif "--docker" in sys.argv:
        good = docker(machine, address, commit_on_github())
        for text, passed in good.items():
            print(f"{'pass' if passed else 'FAIL'}  {text}")
    else:
        for name, passed, detail in checks(machine, address):
            good[name] = passed
            print(f"{'pass' if passed else 'FAIL'}  {name:20} {detail}", flush=True)
    sys.exit(not all(good.values()))


if __name__ == "__main__":
    main()
