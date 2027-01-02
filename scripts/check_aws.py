#!/usr/bin/env python3
"""Checks the server that `scripts/aws.py up` started on AWS, from this computer and over the internet.

  .venv/bin/python scripts/check_aws.py            the answers, and who can do what; about a minute
  .venv/bin/python scripts/check_aws.py --speed    the speed over the internet with 1, 4 and 16 users
  .venv/bin/python scripts/check_aws.py --docker   the speed on the machine itself, in Docker and without; the longest

The last two save their results and need a commit that is on GitHub, because the machine gets the scripts from there.
"""

import base64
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
from container import IMAGE, build_image
from load_test import ROOT, USERS, name_of, run

ROUNDS = 5
REPOSITORY = "https://github.com/MERC13/llm-server-cpp"
SYSTEM = "You are a helpful assistant."
# Asks AWS's service inside the machine for its credentials, the way a break-in would. The first question has no token, so
# the service refuses it. That shows that it can be reached from there. The second one asks for a token.
CREDENTIALS = r"""for request in 'GET /latest/meta-data/' 'PUT /latest/api/token'; do
exec 3<>/dev/tcp/169.254.169.254/80
printf '%s HTTP/1.1\r\nHost: 169.254.169.254\r\nX-aws-ec2-metadata-token-ttl-seconds: 60\r\nConnection: close\r\n\r\n' "$request" >&3
IFS= read -r -t 4 line <&3 && echo "$line"
done; true"""
# Results are too large for the management service. So the machine offers the file on the one port that only we can reach,
# instead of our server, and then our server gets the port back. These scripts stop at the first error.
HAND_OVER = "docker stop {name} >/dev/null; cd {folder}; (timeout 120 python3 -m http.server {port} || true; docker start {name}) >/dev/null 2>&1 & sleep 2"
TAKE_BACK = "pkill -f '[h]ttp.server {port}' || true; sleep 3; docker inspect -f '{{{{.State.Running}}}}' {name} | grep true"
MAX_TAKEN_AWAY = 0.02  # Of the time of a round. AWS may slow this kind of machine down, and we look for differences of 5%.


def opens(address, port):
    try:
        with socket.create_connection((address, port), timeout=5):
            return True
    except OSError:
        return False


def few_rights(facts, status):
    """From what Docker says about the container, and what Linux says about the server's process."""
    host, process = facts["HostConfig"], dict(line.split(":\t", 1) for line in status.splitlines() if ":\t" in line)
    return (host["ReadonlyRootfs"] and not host["Privileged"] and not facts["Mounts"] and host["NetworkMode"] in ("bridge", "default") and host["PidMode"] == ""
            and host["IpcMode"] != "host" and set(process["Uid"].split()) == {"10001"} and int(process["CapEff"], 16) == 0 and process["NoNewPrivs"].strip() == "1")  # fmt: skip


def no_credentials(machine, container):
    """Both reach the service, and only the machine itself gets a token."""
    return " 401" in machine and " 200" in machine and " 401" in container and " 200" not in container


def hours_left(timer, behavior):
    """From the timer's state, the time now and its time, or None if the machine wouldn't remove itself."""
    lines = timer.split()
    if len(lines) != 3 or lines[0] != "enabled" or behavior != "terminate" or int(lines[2]) <= int(lines[1]):
        return None
    return (int(lines[2]) - int(lines[1])) / 3600


def undisturbed(rounds):
    """Whether AWS left the processor to us in every round."""
    return bool(rounds) and all(one["taken_away"] <= MAX_TAKEN_AWAY * one["seconds"] for one in rounds)


def without_private(text, private):
    """The repository is public, so what we save there must not hold the account's number or any of our addresses."""
    if any(secret in text for secret in private):
        sys.exit("these results hold the account's number or an internet address, so they weren't saved")
    return text


def own_address():
    with urllib.request.urlopen("https://checkip.amazonaws.com", timeout=20) as answer:
        return answer.read().decode().strip()


def local_answers():
    for command in (["cmake", "--preset", "release"], ["cmake", "--build", "--preset", "release"]):
        subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    server = subprocess.Popen([ROOT / "build/release/llm-server", MODEL, "--port", "0"], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        return ask(int(server.stdout.readline().rsplit(":", 1)[1]))
    finally:
        server.terminate()
        server.wait(30)


def same_image(machine):
    """Whether the machine runs the image that this version of the code gives, and its id."""
    build_image()
    here = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], check=True, capture_output=True, text=True).stdout.strip()
    return on_machine(machine, f"docker inspect -f '{{{{.Image}}}}' {NAME}").strip() == here, here


def checks(machine, address):
    same, image = same_image(machine)
    yield "same image", same, f"the machine runs {image[:19]}, built from the code here: {same}"
    same, detail = same_answers(ask(8080, CHATS, address), local_answers())
    yield "same answers", same, detail.replace("without Docker", "on this computer")

    facts = aws("ec2", "describe-instances", "--instance-ids", machine)["Reservations"][0]["Instances"][0]
    rules = aws("ec2", "describe-security-group-rules", "--filters", f"Name=group-id,Values={','.join(group['GroupId'] for group in facts['SecurityGroups'])}")
    wanted = {"IpProtocol": "tcp", "FromPort": 8080, "ToPort": 8080, "CidrIpv4": f"{own_address()}/32"}
    inside = [rule for rule in rules["SecurityGroupRules"] if not rule["IsEgress"]]
    only = len(inside) == 1 and wanted.items() <= inside[0].items()
    yield "only this address", only, f"AWS has {len(inside)} rule for the way in, and it's one port for one address, ours: {only}"
    others = [port for port in (22, 80, 443, 2375, 8081) if opens(address, port)]
    yield "nothing else open", not others, f"other ports that answer: {others or 'none'}"

    process = f"/proc/$(docker inspect -f '{{{{.State.Pid}}}}' {NAME})"
    container, status = json.loads(on_machine(machine, f"docker inspect {NAME}"))[0], on_machine(machine, f"cat {process}/status")
    yield "few rights", few_rights(container, status), "read-only, no admin rights and no way to get any, and it sees nothing of the machine"
    script = base64.b64encode(CREDENTIALS.encode()).decode()
    answers = on_machine(machine, f"echo {script} | base64 -d | bash"), on_machine(machine, f"echo {script} | base64 -d | docker exec -i {NAME} bash")
    yield "no credentials", no_credentials(*answers), "machine: {}; container: {}".format(*(" and ".join(answer.split("\n")[:-1]).replace("\r", "") for answer in answers))
    used = on_machine(machine, f"grep -o '/usr/local.*libllm_server.so' {process}/maps | sort -u; grep -c avx512_vnni /proc/cpuinfo || true").split()
    yield "fast code", used == [FAST, "2"], f"{used[0]}, on a processor with AVX-512 VNNI: {used[1:] == ['2']}"
    timer = on_machine(machine, "systemctl is-enabled remove-itself.timer; date +%s; date -d \"$(systemctl show -P NextElapseUSecRealtime remove-itself.timer)\" +%s")
    behavior = aws("ec2", "describe-instance-attribute", "--instance-id", machine, "--attribute", "instanceInitiatedShutdownBehavior")
    left = hours_left(timer, behavior["InstanceInitiatedShutdownBehavior"]["Value"])
    yield "removes itself", left is not None and left <= 12, f"in {left:.1f} hours, with its disk" if left else "NO"


def commit_on_github():
    commit = compare.output("git", "rev-parse", "HEAD")
    if compare.output("git", "status", "--porcelain") or not compare.output("git", "branch", "-r", "--contains", commit):
        sys.exit("commit and push first, so the results belong to a version that the machine can get")
    return commit


def save(kind, commit, image, found):
    path = ROOT / "results" / f"{time.strftime('%Y-%m-%d-%H%M')}-aws-{kind}-{commit[:7]}.json"
    private = [aws("sts", "get-caller-identity")["Account"], output("address"), own_address()]
    path.write_text(without_private(json.dumps({"commit": commit, "image": image, "command": " ".join(sys.argv), "machine": "c7i-flex.large", **found}) + "\n", private))
    print(f"saved {path.relative_to(ROOT)}")


def speed(address, commit, image):
    """Short chats, asked from here. The way through the internet and back is part of every first token. Most of each
    question was asked before, so the server knows its start, and the first token is faster than for a new text."""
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
    users = [user for found in runs.values() for one in found for user in one]
    known = [user["prompt_tokens_details"]["cached_tokens"] for user in users]
    print(f"tokens in a question: {min(user['prompt_tokens'] for user in users)} to {max(user['prompt_tokens'] for user in users)}, of them known: {min(known)} to {max(known)}")
    for workload, found in runs.items():
        numbers = compare.measures(found)
        print(f"{workload:16}" + "".join(f"  {name} {middle:.3g} ({low:.3g} to {high:.3g})" for name, (middle, low, high) in numbers.items()))
    for user in users:
        del user["text"]
    save("internet", commit, image, {"trips": trips, "runs": runs})


def fetch(machine, address, folder, file):
    on_machine(machine, HAND_OVER.format(name=NAME, folder=folder, port=8080))
    with urllib.request.urlopen(f"http://{address}:8080/{file}", timeout=100) as answer:
        data = answer.read()
    on_machine(machine, TAKE_BACK.format(name=NAME, port=8080))
    return data


def docker(machine, address, commit, image):
    """On the machine itself, where nothing but Docker is different. Our server there stops in the meantime."""
    summary = on_machine(machine, f"""
exec 9>/root/speed.lock
flock -n 9 || {{ echo "another measurement is still running on the machine" >&2; exit 1; }}
name=$(docker inspect -f '{{{{.Config.Image}}}}' {NAME})
docker stop {NAME} >/dev/null
trap 'docker start {NAME} >/dev/null' EXIT
rm -rf /root/repo && git clone -q {REPOSITORY} /root/repo && cd /root/repo && git checkout -q {commit}
mkdir -p /root/out && python3 -B scripts/aws_speed.py $name {ROUNDS} /root/out/speed.json
sha256sum /root/out/speed.json | cut -d' ' -f1""", 3 * 3600)  # fmt: skip
    data = fetch(machine, address, "/root/out", "speed.json")
    if hashlib.sha256(data).hexdigest() != summary.split()[-1]:
        sys.exit("the results changed on their way here")
    found = json.loads(data)
    compare.show(found)
    # No run with long answers here, because memory isn't the question.
    good = {text: passed for text, passed in compare.check_speed(found).items() if "long answer" not in text}
    good[f"AWS took at most {100 * MAX_TAKEN_AWAY:.0f}% of the processor time in every round"] = undisturbed(found["processor"])
    for user in (user for runs in found["runs"].values() for all_runs in runs.values() for one in all_runs for user in one):
        user.pop("text", None)
    print(f"\nAWS gave {sum(one['taken_away'] for one in found['processor']):.1f} s of processor time to others, in {sum(one['seconds'] for one in found['processor']):.0f} s")
    save("docker", commit, image, found | {"checks": good})
    return good


def main():
    machine, address, good = output("machine"), output("address"), {}
    if "--speed" in sys.argv or "--docker" in sys.argv:
        commit, (same, image) = commit_on_github(), same_image(machine)
        if not same:
            sys.exit("the machine doesn't run this version of the code. Run scripts/aws.py up")
        if "--speed" in sys.argv:
            speed(address, commit, image)
        else:
            good = docker(machine, address, commit, image)
        for text, passed in good.items():
            print(f"{'pass' if passed else 'FAIL'}  {text}")
    else:
        for name, passed, detail in checks(machine, address):
            good[name] = passed
            print(f"{'pass' if passed else 'FAIL'}  {name:20} {detail}", flush=True)
    sys.exit(not all(good.values()))


if __name__ == "__main__":
    main()
