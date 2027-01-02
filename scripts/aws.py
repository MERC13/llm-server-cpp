#!/usr/bin/env python3
"""Runs the server on a machine on AWS that only this computer can reach, and removes it again.

  scripts/aws.py plan    shows what would be created, and creates nothing
  scripts/aws.py up      creates the machine, sends it the Docker image and waits until the server answers
  scripts/aws.py left    lists everything of this project that exists on AWS
  scripts/aws.py down    removes everything, and fails if something is left

Needs Terraform, Docker and `aws login`. The machine costs about $0.09 per hour and removes itself after 4 hours, but
the rest stays until `down`. infra/aws/main.tf describes all of it.
"""

import ipaddress
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from container import IMAGE, build_image

FOLDER = Path(__file__).resolve().parent.parent / "infra/aws"
REGION, NAME = "us-east-2", "llm-server"
PATIENCE = 20 * 60  # Seconds until the server has to answer. The machine first installs Docker and fetches 1 GB.


def aws(*arguments, missing=None):
    """The answer of AWS's own program. With `missing`, an error of that name means that there is nothing."""
    result = subprocess.run(["aws", *arguments, "--region", REGION, "--output", "json"], capture_output=True, text=True)
    if result.returncode != 0:
        if missing and missing in result.stderr:
            return None
        sys.exit(f"aws {' '.join(arguments[:2])} failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def terraform(*arguments, **options):
    return subprocess.run(["terraform", f"-chdir={FOLDER}", *arguments], check=True, text=True, **options)


def settings():
    """Opens the server only to the address from which this computer reaches the internet right now."""
    with urllib.request.urlopen("https://checkip.amazonaws.com", timeout=20) as answer:
        address = ipaddress.IPv4Address(answer.read().decode().strip())
    return ["-input=false", f"-var=region={REGION}", f"-var=my_address={address}"]


def on_machine(machine, script, seconds=600):
    """Runs a script as the machine's administrator, through AWS's management service, and returns what it printed."""
    parameters = json.dumps({"commands": ["set -e", script], "executionTimeout": [str(seconds)]})
    command = aws("ssm", "send-command", "--instance-ids", machine, "--document-name", "AWS-RunShellScript", "--parameters", parameters)["Command"]
    while True:
        time.sleep(2)
        result = aws("ssm", "get-command-invocation", "--command-id", command["CommandId"], "--instance-id", machine, missing="InvocationDoesNotExist")
        if result and result["Status"] not in ("Pending", "InProgress", "Delayed"):
            if result["Status"] != "Success":
                sys.exit(f"on the machine: {result['Status']}\n{result['StandardOutputContent'][-1500:]}\n{result['StandardErrorContent'][-1500:]}")
            return result["StandardOutputContent"]


def output(name):
    return terraform("output", "-raw", name, capture_output=True).stdout


def send_image(repository):
    password = subprocess.run(["aws", "ecr", "get-login-password", "--region", REGION], check=True, capture_output=True, text=True).stdout
    # Docker Desktop keeps passwords in Windows, which refuses one as long as this. So it goes into a folder that is deleted
    # right after. It's only valid for 12 hours anyway.
    with tempfile.TemporaryDirectory() as folder:
        docker = ["docker", "--config", folder]
        subprocess.run([*docker, "login", "--username", "AWS", "--password-stdin", repository.split("/")[0]], input=password, check=True, text=True, capture_output=True)
        build_image()
        subprocess.run(["docker", "tag", IMAGE, f"{repository}:latest"], check=True)
        subprocess.run([*docker, "push", "-q", f"{repository}:latest"], check=True)


def up():
    terraform("apply", "-auto-approve", *settings())
    send_image(output("repository"))
    url, start = f"http://{output('address')}:8080", time.time()
    while time.time() - start < PATIENCE:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5):
                print(f"the server answers at {url}, {time.time() - start:.0f} s after it got the image")
                return
        except OSError:
            time.sleep(5)
    sys.exit(f"the server doesn't answer after {PATIENCE} s. Everything is still there and costs money: run `down`")


def left():
    """Everything of this project that exists on AWS, asked from AWS itself and not from Terraform's own list."""
    machines = [machine for group in aws("ec2", "describe-instances", "--filters", f"Name=tag:project,Values={NAME}")["Reservations"]
                for machine in group["Instances"] if machine["State"]["Name"] != "terminated"]  # fmt: skip
    found = [f"machine {machine['InstanceId']} ({machine['State']['Name']})" for machine in machines]
    # All disks and addresses, because one without our mark would cost money unnoticed.
    found += [f"disk {disk['VolumeId']}" for disk in aws("ec2", "describe-volumes")["Volumes"]]
    found += [f"reserved address {address['PublicIp']}" for address in aws("ec2", "describe-addresses")["Addresses"]]
    groups = aws("ec2", "describe-security-groups", "--filters", f"Name=group-name,Values={NAME}")["SecurityGroups"]
    found += [f"firewall {group['GroupId']}" for group in groups]
    if aws("ecr", "describe-repositories", "--repository-names", NAME, missing="RepositoryNotFoundException"):
        found.append(f"image store {NAME}")
    if aws("iam", "get-role", "--role-name", NAME, missing="NoSuchEntity"):
        found.append(f"role {NAME}")
    if aws("iam", "get-instance-profile", "--instance-profile-name", NAME, missing="NoSuchEntity"):
        found.append(f"instance profile {NAME}")
    return found


def down():
    terraform("destroy", "-auto-approve", *settings())
    if found := left():
        sys.exit("STILL ON AWS:\n  " + "\n  ".join(found))
    print("nothing is left on AWS")


def main():
    actions = {"plan": lambda: terraform("plan", *settings()), "up": up, "left": lambda: print("\n".join(left()) or "nothing"), "down": down}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        sys.exit(__doc__)
    who = aws("sts", "get-caller-identity")  # Stops here if nobody is signed in.
    print(f"signed in to the AWS account that ends in {who['Account'][-4:]}")
    terraform("init", "-input=false", stdout=subprocess.DEVNULL)
    actions[sys.argv[1]]()


if __name__ == "__main__":
    main()
