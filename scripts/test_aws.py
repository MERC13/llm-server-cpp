#!/usr/bin/env python3
"""Tries to fool scripts/aws.py and scripts/check_aws.py. Needs no AWS account, and creates nothing.

Most cases are mistakes that a review found. Programs named `aws` and `terraform` that only pretend take the place of
the real ones.
"""

import copy
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import check_aws
from container import free_port

SCRIPTS = Path(__file__).resolve().parent
ACCOUNT, ADDRESS = "123456789012", "203.0.113.7"
STATUS = "Name:\tllm-server\nUid:\t10001\t10001\t10001\t10001\nCapEff:\t0000000000000000\nNoNewPrivs:\t1\n"
CONTAINER = {"Mounts": [], "HostConfig": {"Privileged": False, "ReadonlyRootfs": True, "PidMode": "", "IpcMode": "private", "NetworkMode": "bridge"}}
# Writes down what it is asked to do. It knows one machine that isn't in Terraform's list.
AWS = """#!/bin/bash
echo "aws $*" >> "$LOG"
case "$*" in
  *get-caller-identity*) echo '{"Account": "123456789012"}';;
  *describe-instances*) grep -q terminate-instances "$LOG" && state=terminated || state=running
    echo '{"Reservations": [{"Instances": [{"InstanceId": "i-unknown", "State": {"Name": "'$state'"}}]}]}';;
  *describe-volumes*) echo '{"Volumes": []}';;
  *describe-addresses*) echo '{"Addresses": []}';;
  *describe-security-groups*) echo "{\\"SecurityGroups\\": [$FIREWALL]}";;
  *describe-repositories*) echo "RepositoryNotFoundException" >&2; exit 254;;
  *get-role*|*get-instance-profile*) echo "NoSuchEntity" >&2; exit 254;;
esac
"""
# Like the real one, it finishes what it's doing after Ctrl-C, and only then writes down what exists.
TERRAFORM = """#!/usr/bin/env python3
import os, signal, sys, time
with open(os.environ["LOG"], "a") as log:
    log.write("terraform " + " ".join(sys.argv[1:]) + "\\n")
if "apply" in sys.argv:
    signal.signal(signal.SIGINT, lambda *_: None)
    time.sleep(2)
    open(os.environ["LOG"], "a").write("wrote down what exists\\n")
    sys.exit(1)
sys.exit("destroy" in sys.argv and bool(os.environ.get("DESTROY_FAILS")))
"""


def run(action, interrupt=False, **environment):
    """Returns the exit code, what was printed, and what the pretending programs were asked to do."""
    with tempfile.TemporaryDirectory() as folder:
        for name, text in {"aws": AWS, "terraform": TERRAFORM, "docker": "#!/bin/bash\necho sha256:0123456789abcdef\n"}.items():
            (Path(folder) / name).write_text(text)
            (Path(folder) / name).chmod(0o755)
        log = Path(folder) / "log"
        log.touch()
        # In its own group, so that it gets the signal like a program in a terminal: together with what it started.
        process = subprocess.Popen([sys.executable, "-B", SCRIPTS / "aws.py", action], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                                   env=os.environ | {"PATH": f"{folder}:{os.environ['PATH']}", "LOG": str(log), "FIREWALL": "", **environment})  # fmt: skip
        if interrupt:
            while " apply" not in log.read_text():
                time.sleep(0.05)
            time.sleep(0.5)
            os.killpg(process.pid, signal.SIGINT)
        out, _ = process.communicate(timeout=60)
        return process.returncode, out, log.read_text()


def hand_over():
    """Runs both scripts for fetching a file the way the machine does. Returns whether the file came, and whether our server
    was started again after that and not before."""
    with tempfile.TemporaryDirectory() as folder:
        log, port = Path(folder) / "log", free_port()
        (Path(folder) / "docker").write_text('#!/bin/sh\necho "$1" >> "$LOG"\n[ "$1" != inspect ] || echo true\n')
        (Path(folder) / "docker").chmod(0o755)
        environment = os.environ | {"PATH": f"{folder}:{os.environ['PATH']}", "LOG": str(log)}

        def machine(script):
            (Path(folder) / "script.sh").write_text("set -e\n" + script.format(name="llm-server", folder=folder, port=port))
            return subprocess.run(["sh", Path(folder) / "script.sh"], env=environment, stdout=subprocess.DEVNULL, timeout=30).returncode

        machine(check_aws.HAND_OVER)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/docker", timeout=10) as answer:
            came = answer.read().startswith(b"#!/bin/sh")
        before = log.read_text()
        good = machine(check_aws.TAKE_BACK) == 0
        return came, good and "start" not in before.split() and log.read_text().split() == ["stop", "start", "inspect"]


def changed(**settings):
    other = copy.deepcopy(CONTAINER)
    other["HostConfig"].update(settings)
    return other


def refuses(data):
    try:
        check_aws.without_private(json.dumps(data), [ACCOUNT, ADDRESS])
    except SystemExit:
        return True
    return False


def cases():
    code, _, log = run("up", interrupt=True)
    yield "up: after Ctrl-C, Terraform still writes down what exists", code != 0 and "wrote down what exists" in log
    yield "up: the machine gets exactly the image that was built, and no other", "-var=image=0123456789ab" in log
    yield "up: first tests what it is about to create", 0 <= log.find(" test") < log.find(" apply")
    code, out, log = run("down", https_proxy="http://127.0.0.1:1")
    yield "down: also removes a machine that Terraform doesn't know", code == 0 and "terminate-instances --instance-ids i-unknown" in log and "nothing is left" in out
    yield "down: removes the machine first, because the firewall can't go while it's used", 0 <= log.find("terminate-instances") < log.find(" destroy")
    yield "down: works when nobody can say what the own internet address is", code == 0
    code, out, _ = run("down", DESTROY_FAILS="1", FIREWALL='{"GroupId": "sg-left"}')
    yield "down: still lists what is left when Terraform fails", code != 0 and "firewall sg-left" in out
    code, out, _ = run("down", DESTROY_FAILS="1")
    yield "down: fails when Terraform fails, even if nothing was found", code != 0

    rights = check_aws.few_rights
    yield "few rights: the real container", rights(CONTAINER, STATUS)
    yield "few rights: one more right", not rights(CONTAINER, STATUS.replace("CapEff:\t0000000000000000", "CapEff:\t0000000000200000"))
    yield "few rights: can get more", not rights(CONTAINER, STATUS.replace("NoNewPrivs:\t1", "NoNewPrivs:\t0"))
    yield "few rights: an administrator", not rights(CONTAINER, STATUS.replace("10001", "0"))
    yield "few rights: a folder of the machine", not rights(CONTAINER | {"Mounts": [{"Source": "/var/run/docker.sock"}]}, STATUS)
    yield "few rights: can change its files", not rights(changed(ReadonlyRootfs=False), STATUS)
    yield "few rights: the machine's network", not rights(changed(NetworkMode="host"), STATUS)
    yield "few rights: the machine's processes", not rights(changed(PidMode="host"), STATUS)

    no_credentials = check_aws.no_credentials
    refused, given = "HTTP/1.1 401 Unauthorized\r\n", "HTTP/1.1 200 OK\r\n"
    yield "no credentials: the real answers", no_credentials(f"{refused}{given}", refused)
    yield "no credentials: the container gets them too", not no_credentials(f"{refused}{given}", f"{refused}{given}")
    yield "no credentials: nothing could be asked from the container", not no_credentials(f"{refused}{given}", "")
    yield "no credentials: not even the machine gets them, so the question is wrong", not no_credentials(refused, refused)

    removes = check_aws.hours_left
    yield "removes itself: after the time that was set", removes("enabled\n1000\n4600", "terminate") == 1
    yield "removes itself: no timer", removes("disabled\n1000\n4600", "terminate") is None
    yield "removes itself: no time", removes("enabled\n1000\n", "terminate") is None
    yield "removes itself: only stops, and the disk still costs money", removes("enabled\n1000\n4600", "stop") is None
    yield "removes itself: the time is over", removes("enabled\n4600\n1000", "terminate") is None

    yield "results: nothing private", not refuses({"cpu": "Intel", "runs": [0.1234]})
    yield "results: the account number", refuses({"commands": [f"{ACCOUNT}.dkr.ecr.us-east-2.amazonaws.com/llm-server"]})
    yield "results: an internet address", refuses({"server": f"http://{ADDRESS}:8080"})

    came, back = hand_over()
    yield "results: the file comes over the server's port", came
    yield "results: the server gets its port back after that", back

    quiet = {"seconds": 100, "taken_away": 0.5}
    yield "processor time: nearly all of it", check_aws.undisturbed([quiet, quiet])
    yield "processor time: one round without", not check_aws.undisturbed([quiet, {"seconds": 100, "taken_away": 20}])
    yield "processor time: not measured", not check_aws.undisturbed([])


def main():
    good = 0
    found = list(cases())
    for name, passed in found:
        good += passed
        print(f"{'pass' if passed else 'FAIL'}  {name}")
    print(f"{good} of {len(found)} cases")
    sys.exit(good != len(found))


if __name__ == "__main__":
    main()
